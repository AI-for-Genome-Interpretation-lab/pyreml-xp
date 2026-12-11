# %% packages
import time
import pickle
from copy import deepcopy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pyreml import MixedModel, Random, A_genomic
from pyreml.Optimizer import OptiMix

MOTHER_SEED = 42
# nested factors, total number of levels; each one nests in the previous
LEVELS = {"big": 3, "mid": 30, "small": 300}
OBS = 5                       # observations per level of the finest factor
N = LEVELS["small"] * OBS
N_REP = 10
H2 = [0.03, 0.1, 0.3]
BETA = 100.0
SD_FIXED = 1.0      # sd of the level effects of each factor
# few betas: big only; more betas: big, mid nested in big, small nested in mid
REGIMES = {"few betas": ["big"], "more betas": ["big", "mid", "small"]}
FIXED = {"few betas": "C(big)", "more betas": "C(small)"}   # small nested in mid nested in big: same column space
DEVICE = "cuda"
COLORS = {True: "#257de0", False: "#f47230"}        # L-BFGS
LIGHT = {True: "#9dc8f7", False: "#f9b48f"}         # Adam
LABELS = {True: "profiled", False: "joint"}

# %% simulated breeding lines (sim.py), as in benchmark_GBLUP
with open("geno.pkl", "rb") as f:
    SNP, QTL = pickle.load(f)
SNP = SNP.subset({"stage": ["line"]})
QTL = QTL.subset({"stage": ["line"]})


def fit(df, fixed, Kinv, Klogdet, profilage):
    """GBLUP of y, beta profiled out (default) or optimized with the variances."""
    t0 = time.time()
    mod = MixedModel.from_dataframe(
        data     = df,
        response = "y",
        fixed    = fixed,
        random   = Random(
            unit         = "individual",
            right_hand   = "str",
            precision    = Kinv,
            logdet_K     = Klogdet,
            matrix_index = df["individual"],
        ),
        device = DEVICE,
    )
    if not profilage:
        mod._profilage = False
        mod.opti_REML = OptiMix(params=[mod.beta, *mod.params], compute_loss=mod.REML_loss)
    mod.fit(verbose=False)
    elapsed = time.time() - t0

    state = mod.opti_REML.LBFGS.state[mod.opti_REML.LBFGS._params[0]]
    return {
        "p": mod.p,
        "time": elapsed,
        "iterations": state.get("n_iter"),
        "evaluations": state.get("func_evals"),
        "adam": mod.opti_REML.adam_total,
        "conv": bool(mod.opti_REML.converged),
        "neg2logL": mod.neg2loglik,
    }


# %% one draw of lines per rep: its kinships serve every regime, h2 and mode
records = []
for rep in range(N_REP):
    rng = np.random.default_rng(np.random.SeedSequence([MOTHER_SEED, rep]))
    sel = [int(i) for i in rng.choice(SNP.genotypes.shape[0], size=N, replace=False)]
    snp = deepcopy(SNP).subset(sel)
    qtl = deepcopy(QTL).subset(sel)

    # true genetic values from the QTL kinship, model fitted on the marker kinship
    K_qtl = A_genomic(qtl.genotypes - 1, min_MAF=0.0, max_missing=0.0, shrink=True, device="cuda").cpu().numpy()
    Lk = np.linalg.cholesky(K_qtl)
    K = A_genomic(snp.genotypes - 1, min_MAF=0.05, max_missing=0.1, shrink=True, device="cuda").cpu().numpy()
    Kinv = np.linalg.inv(K)
    Klogdet = np.linalg.slogdet(K)[1]

    # nested factors, assigned at random
    pos = rng.permutation(N)
    levels = pd.DataFrame({f: pos // (N // n) for f, n in LEVELS.items()})

    for regime, factors in REGIMES.items():
        for h2 in H2:
            rng = np.random.default_rng(np.random.SeedSequence([MOTHER_SEED, rep, int(h2 * 1000), len(factors)]))
            df = qtl.metadata[["individual"]].reset_index(drop=True).join(levels)
            u = Lk @ rng.normal(size=N) * np.sqrt(h2)
            fixed_effects = sum(rng.normal(scale=SD_FIXED, size=df[f].max() + 1)[df[f]] for f in factors)
            df["y"] = BETA + fixed_effects + u + rng.normal(scale=np.sqrt(1 - h2), size=N)

            if not records:
                # CUDA warm-up, not recorded
                for profilage in [True, False]:
                    fit(df, FIXED[regime], Kinv, Klogdet, profilage)

            for profilage in [True, False]:
                records.append({
                    "rep": rep, "regime": regime, "h2": h2, "profilage": profilage,
                    **fit(df, FIXED[regime], Kinv, Klogdet, profilage),
                })
                print(records[-1])

res = pd.DataFrame(records)
print(res.groupby(["regime", "h2", "profilage"]).median(numeric_only=True).to_string())

# %% panel: median bar per (regime, h2) and mode, the reps as points
GROUPS = [(regime, h2) for regime in REGIMES for h2 in H2]
x = np.arange(len(GROUPS))
jitter = np.linspace(-0.08, 0.08, N_REP)


def bars(ax, col, stacked=None):
    for k, profilage in enumerate([True, False]):
        sub = res[res["profilage"] == profilage]
        by = sub.groupby(["regime", "h2"])
        pos = x + (k - 0.5) * 0.38
        med = by[col].median().loc[GROUPS]
        ax.bar(pos, med, width=0.36, color=COLORS[profilage], label=LABELS[profilage])
        total = sub[col]
        if stacked is not None:
            ax.bar(pos, by[stacked].median().loc[GROUPS], bottom=med, width=0.36, color=LIGHT[profilage])
            total = total + sub[stacked]
        for j, (regime, h2) in enumerate(GROUPS):
            ax.scatter(pos[j] + jitter, total[(sub["regime"] == regime) & (sub["h2"] == h2)], s=10, color="black", zorder=3)


fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)

bars(axes[0, 0], "time")
axes[0, 0].set_title("wall time (s)")
axes[0, 0].legend(frameon=False)

bars(axes[0, 1], "iterations", stacked="adam")
axes[0, 1].set_title("iterations: L-BFGS (dark) + Adam (light)")

bars(axes[1, 0], "evaluations")
axes[1, 0].set_title("likelihood evaluations")

wide = res.pivot(index=["rep", "regime", "h2"], columns="profilage", values="neg2logL")
gap = (wide[True] - wide[False]).reset_index(name="gap")
ax = axes[1, 1]
ax.bar(x, gap.groupby(["regime", "h2"])["gap"].median().loc[GROUPS], width=0.5, color="#8a8a8a")
for j, (regime, h2) in enumerate(GROUPS):
    ax.scatter(x[j] + jitter, gap.loc[(gap["regime"] == regime) & (gap["h2"] == h2), "gap"], s=10, color="black", zorder=3)
ax.axhline(0, color="black", lw=0.8)
ax.set_title("-2logL profiled - joint")

for ax in axes.flat:
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
for ax in axes[1]:
    ax.set_xticks(x, [f"{regime}\nh² = {h2}" for regime, h2 in GROUPS], fontsize=8)
fig.suptitle(f"Simulated GBLUP, n = {N}, {N_REP} draws: beta profiled vs optimized jointly ({DEVICE}, mixed)")
fig.tight_layout()
fig.savefig("profilage_POC.png", dpi=150)
plt.show()
