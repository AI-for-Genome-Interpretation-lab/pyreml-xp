# python -u extreme_GBLUP.py > extreme_GBLUP.log 2>&1
# %% set thread limits (before any numpy/torch/MKL import)
import os
N_THREADS = 64
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = str(N_THREADS)

# the allocator fragments badly at this occupancy; expandable segments let
# freed blocks be reused across differing sizes
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# %% load packages
import pickle
import time
import csv
import gc
from copy import deepcopy

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(N_THREADS)
torch.set_num_interop_threads(N_THREADS)

from pyreml import Random, Residual, MixedModel, A_genomic

# %% config
MOTHER_SEED = 42

N_IND = 25_000              # genotypes carrying the random effect
N_ENV = 40                  # environments, each genotype recorded once per env
N_OBS = N_IND * N_ENV       # phenotypic records

SIGMA_G = 1                 # additive genetic variance
SIGMA_R = 99                # residual variance IN THE REFERENCE ENVIRONMENT
BETA = 100.0                # grand mean

ENV_MEAN_SD = 15.0          # sd of the environment means, drawn N(0, ENV_MEAN_SD^2)
ENV_LOGRATIO_SD = 0.5       # sd of the residual log-variance ratios, N(0, .^2)

DEVICE = "cuda"
DTYPE = "double"        # single precision throughout would halve the peak but
                        # "mixed" holds a float32 and a float64 copy of the
                        # kinship caches at the migration point, and a float32
                        # Cholesky of the capacitance is fragile at this
                        # conditioning

# %% import data
with open("geno.pkl", "rb") as f:
    SNP, QTL = pickle.load(f)

SNP = SNP.subset({"stage": ["line"]})
QTL = QTL.subset({"stage": ["line"]})

N_PANEL = SNP.genotypes.shape[0]


# %% data builder
def build_data(n_ind, n_env):
    """Draw n_ind lines, build their kinships, simulate one record per environment.

    The sample is drawn BEFORE any kinship is computed: the marker filters, the
    centering and the shrinkage of the relationship matrix all apply to the
    selected lines only, so K is a self-contained experiment rather than a slice
    of a panel-wide matrix. True breeding values come from the QTL kinship of
    those same lines; the solver only ever sees the marker kinship.

    The design is balanced and crossed: every genotype is recorded once in each
    of the n_env environments. Each environment carries its own mean and its own
    residual variance, so the record of genotype i in environment e is

        y = BETA + env_mean[e] + u[i] + eps,   eps ~ N(0, SIGMA_R * exp(delta[e]))

    delta[0] is pinned to 0, which makes environment 0 the reference: SIGMA_R is
    then exactly the left-hand scalar the het residual estimates, and exp(delta)
    the multipliers it reports. Row order is shuffled so that no structure
    survives in the stacking.

    Seeds derive from the mother seed through a SeedSequence keyed on the two
    sizes, so the experiment replays identically on its own.
    """
    rng = np.random.default_rng(np.random.SeedSequence([MOTHER_SEED, n_ind, n_env]))

    sel = [int(i) for i in rng.choice(N_PANEL, size=n_ind, replace=False)]

    # both marker sets subset to the very same lines, in the same order
    snp = deepcopy(SNP).subset(sel)
    qtl = deepcopy(QTL).subset(sel)

    # simulated genetic values, from the QTL kinship of the selected lines
    K_qtl = A_genomic(qtl.genotypes - 1, min_MAF=0.0, max_missing=0.0, shrink=True, device=DEVICE).cpu().numpy()
    Lk = np.linalg.cholesky(K_qtl)
    u = (rng.normal(size=n_ind) @ Lk.T) * np.sqrt(SIGMA_G)
    del K_qtl, Lk

    # marker kinship of the same lines: what the solver actually gets.
    # Inverted here, outside the fit, and passed as a precision.
    K_snp = A_genomic(snp.genotypes - 1, min_MAF=0.05, max_missing=0.1, shrink=True, device=DEVICE).cpu().numpy()
    Kinv = np.linalg.inv(K_snp)
    Klogdet = np.linalg.slogdet(K_snp)[1]
    del K_snp
    gc.collect()

    # environment effects: means anywhere, log-variance ratios pinned at env 0
    env_mean = rng.normal(scale=ENV_MEAN_SD, size=n_env)
    env_logratio = rng.normal(scale=ENV_LOGRATIO_SD, size=n_env)
    env_logratio[0] = 0.0
    env_sd = np.sqrt(SIGMA_R * np.exp(env_logratio))

    # crossed design, then shuffled
    meta = qtl.metadata
    ind_index = np.repeat(np.arange(n_ind), n_env)
    env_index = np.tile(np.arange(n_env), n_ind)
    order = rng.permutation(len(ind_index))
    ind_index, env_index = ind_index[order], env_index[order]

    # zero-padded labels: patsy sorts the categories, so the lexicographic order
    # is the numeric one and env_00 is the treatment-coding reference
    env_labels = np.array([f"env_{e:02d}" for e in range(n_env)])

    df = meta.iloc[ind_index].reset_index(drop=True)
    df["envt"] = pd.Categorical(env_labels[env_index], categories=env_labels)
    df["y"] = (
        BETA
        + env_mean[env_index]
        + u[ind_index]
        + rng.normal(size=len(ind_index)) * env_sd[env_index]
    )

    # level order the solver will use for K, and the matching true values
    level_ids = meta["individual"].to_numpy()

    truth = {
        "env_mean": env_mean,
        "env_logratio": env_logratio,
        "env_labels": env_labels,
    }
    return df, Kinv, Klogdet, u, level_ids, truth


# %% run
df_sel, Kinv, Klogdet, u_sel, level_ids, truth = build_data(N_IND, N_ENV)
gc.collect()

torch.cuda.reset_peak_memory_stats()
t0 = time.time()

model = MixedModel.from_dataframe(
    response = "y",
    fixed    = "1 + C(envt)",
    random   = Random(
        formula      = "1",
        unit         = "individual",
        right_hand   = "str",
        precision    = Kinv,
        logdet_K     = Klogdet,
        matrix_index = level_ids,
    ),
    residual = Residual(
        right_hand  = "het",
        het_formula = "1 + C(envt)",
    ),
    data   = df_sel,
    device = DEVICE,
).fit(DTYPE)

print(f"wall time      : {time.time() - t0:.1f} s")
print(f"peak allocated : {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
print(f"peak reserved  : {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB")


# %% recovery check
# Treatment coding puts BETA + env_mean[0] on the Intercept and the contrasts
# env_mean[e] - env_mean[0] on the dummies, so the truth is re-expressed in that
# basis rather than the estimates being decoded back.
est = model.estimates.set_index("term")["estimate"]
env_mean, env_labels = truth["env_mean"], truth["env_labels"]

expected = {"Intercept": BETA + env_mean[0]}
expected.update({
    f"C(envt)[T.{lab}]": env_mean[e] - env_mean[0]
    for e, lab in enumerate(env_labels) if e > 0
})

print("\nfixed effects")
for term, true_val in expected.items():
    print(f"  {term:24s} true {true_val:9.3f}   est {est[term]:9.3f}")

# The het multipliers are dimensionless ratios to the reference environment; the
# scale itself is the left-hand scalar, which estimates SIGMA_R.
res_var = model.residual.variance
h_est = {d["column"]: d["h"] for d in res_var["metadata"]["het"]}

print("\nvariance components")
print(f"  sigma_g   true {SIGMA_G:8.3f}   est {model.random[0].variance['sigma']:8.3f}")
print(f"  sigma_r0  true {SIGMA_R:8.3f}   est {res_var['sigma']:8.3f}")
for e, lab in enumerate(env_labels):
    if e == 0:
        continue
    key = f"C(envt)[T.{lab}]"
    print(f"  h[{lab}] true {np.exp(truth['env_logratio'][e]):8.3f}   est {h_est[key]:8.3f}")

# accuracy of the BLUP against the simulated breeding values
tab = model.random[0].table.set_index("unit")
u_hat = tab.loc[level_ids, "prediction"].to_numpy()
print(f"\nBLUP accuracy : {np.corrcoef(u_hat, u_sel)[0, 1]:.4f}")