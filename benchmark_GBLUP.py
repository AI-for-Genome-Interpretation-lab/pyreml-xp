# %% set thread limits (before any numpy/torch/MKL import)
import os
N_THREADS = 64
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = str(N_THREADS)

# %% load packages
import shutil
import subprocess
from pathlib import Path
import numpy as np
import pickle
import time
import torch
import csv
import gc
from copy import deepcopy

torch.set_num_threads(N_THREADS)
torch.set_num_interop_threads(N_THREADS)

from pyreml import Random, MixedModel, A_genomic

# %% config
MOTHER_SEED = 42
SIZES = range(1000, 15_001, 1000)

SIGMA_G = 10.0
SIGMA_R = 10.0
BETA = 100.0

RUN_WOMBAT = True
WOMBAT_METHODS = ["pxai", "ai", "em"]
EM_MAX_SIZE = 5000          # standard EM is only run below this size

RUN_PYREML = True
DEVICES = ["cuda"]
DTYPES = ["double", "mixed"]

# ---------------------------------------------------------------------------
# WOMBAT configuration
# ---------------------------------------------------------------------------
WOMBAT_EXE = Path("wombat").resolve()          # executable at the project root
WORK       = Path("wombat_files")              # working directory (wiped on every run)

# Algo -> WOMBAT run option. No iterate cap and no convergence threshold are
# imposed: WOMBAT arbitrates on its own criteria.
#   --aireml : straight AI-REML          (comparable to pyreml)
#   --pxai   : PX-EM rounds then AI      (WOMBAT's own default)
#   --emalg  : standard EM               (slow reference)
WOMBAT_ALGO = {
    "ai": "--aireml",
    "pxai": "--pxai",
    "em": "--emalg",
}


def wombat_reset():
    """Wipe the working directory entirely (inputs + WOMBAT outputs)."""
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)


def wombat_write_inputs(codes, y, Kinv, Klogdet, n, meth):
    """Write data.dat, animal.gin and wombat.par. Done BEFORE the timer
    (inverting K and writing the .gin are not measured)."""

    # --- data file: columns  mu  animal  y --------------------------------
    data = np.column_stack([np.ones(n, dtype=float), codes.astype(float), y])
    np.savetxt(WORK / "data.dat", data, fmt=["%d", "%d", "%.10e"])

    # --- .gin file: Kinv (lower triangle) + logdet(K) on the first line ----
    # NB: WOMBAT reads the INVERSE directly; it does not re-invert K.
    #     The first line is the log-determinant of K (not of Kinv).
    il = np.tril_indices(n)                       # il[0] = row >= il[1] = column
    trip = np.column_stack([il[1] + 1, il[0] + 1, Kinv[il]])   # column, row, value
    with open(WORK / "animal.gin", "w") as f:
        f.write(f"{Klogdet:.10f}\n")
        np.savetxt(f, trip, fmt=["%d", "%d", "%.10e"])

    # --- parameter file ----------------------------------------------------
    # Starting values 1.0 / 1.0 match pyreml's default, so every solver starts
    # from the same point (true values are 10 / 10).
    par = f"""COMMENT GBLUP bench n={n} meth={meth}
ANALYSIS UNI
DATA data.dat
mu 1
animal {n}
y
END DATA
MODEL
FIX mu
RAN animal GIN
TRAIT y
END MODEL
VAR animal 1
1.0
VAR residual 1
1.0
"""
    (WORK / "wombat.par").write_text(par)


def wombat_run(meth):
    """Run WOMBAT and return the elapsed time (subprocess only)."""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(N_THREADS)
    env["MKL_NUM_THREADS"] = str(N_THREADS)

    cmd = [
        str(WOMBAT_EXE),
        "-t",                      # terse
        "--batch",                 # no interactive pause
        "--dense",                 # dense covariance matrix (GRM)
        "--nohead",                # no header in RnSoln_*.dat
        f"--threads{N_THREADS}",   # default is HALF the available threads
        WOMBAT_ALGO[meth],
        "wombat.par",
    ]

    t0 = time.time()
    proc = subprocess.run(cmd, cwd=WORK, env=env, capture_output=True, text=True)
    elapsed = time.time() - t0

    # WOMBAT may exit with rc=0 even on a parameter file error -> check output
    if proc.returncode != 0 or not (WORK / "SumEstimates.out").exists():
        log = (WORK / "WOMBAT.log").read_text() if (WORK / "WOMBAT.log").exists() else "(no log)"
        raise RuntimeError(
            f"WOMBAT failed (rc={proc.returncode}).\n"
            f"--- WOMBAT.log ---\n{log}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )
    return elapsed, t0


def wombat_parse():
    """Extract Sa, Sr, logL, uhat, intercept and convergence.

    Convergence is WOMBAT's own verdict, read from SumEstimates.out.
    """
    summary = (WORK / "SumEstimates.out").read_text()

    conv_txt = summary
    logf = WORK / "WOMBAT.log"
    if logf.exists():
        conv_txt += logf.read_text()
    conv = "convergence has not been achieved" not in conv_txt.lower()

    # BestPoint: line0 = logL nparam ; then residual (Sr) ; then animal (Sa)
    bp = (WORK / "BestPoint").read_text().splitlines()
    logL = float(bp[0].split()[0])
    Sr   = float(bp[1].split()[0])
    Sa   = float(bp[2].split()[0])

    # RnSoln_animal.dat: col1 running no, col4 solution (index 3)
    arr = np.atleast_2d(np.loadtxt(WORK / "RnSoln_animal.dat"))
    uhat = arr[np.argsort(arr[:, 0]), 3]

    # FixSolutions.out: intercept
    intercept = np.nan
    for line in (WORK / "FixSolutions.out").read_text().splitlines():
        if "mu" in line.split():
            floats = [float(t) for t in line.split() if _is_float(t)]
            if floats:
                intercept = floats[-1]
            break

    return dict(Sa=Sa, Sr=Sr, logL=logL, uhat=uhat, intercept=intercept, conv=conv)


def _is_float(tok):
    try:
        float(tok)
        return True
    except ValueError:
        return False


# %% import data
# Loaded once: the panel exceeds 100k lines and only its subsets are ever used.
with open("geno.pkl", "rb") as f:
    SNP, QTL = pickle.load(f)

SNP = SNP.subset({"stage": ["line"]})
QTL = QTL.subset({"stage": ["line"]})

N_PANEL = SNP.genotypes.shape[0]


# %% data builder
def build_data(n):
    """Draw n lines, then build their kinships and simulate their phenotypes.

    The sample is drawn BEFORE any kinship is computed: a float64 relationship
    matrix over the full panel is out of reach, so the marker filters, the
    centering and the shrinkage of A_genomic all apply to the selected lines
    only. K is therefore not a slice of a panel-wide matrix, and the true
    breeding values are simulated from the QTL kinship of those same lines
    rather than sliced out of a panel-wide simulation. Both are intended: each
    size is a self-contained experiment, exactly as a breeding program working
    with the lines it happens to have.

    Seeds are derived from the mother seed through a SeedSequence keyed on the
    size and on the usage, so any single size can be replayed on its own and
    yields the same sample whatever else has been run before it. Stream 0 draws
    the sample, stream 1 draws the genetic and residual noise.
    """
    rng = np.random.default_rng(np.random.SeedSequence([MOTHER_SEED, n]))

    sel = rng.choice(N_PANEL, size=n, replace=False)
    sel = [int(i) for i in sel]

    # both marker sets are subset to the very same lines, in the same order:
    # kinship rows, metadata rows and WOMBAT codes stay aligned by construction
    snp = deepcopy(SNP).subset(sel)
    qtl = deepcopy(QTL).subset(sel)

    # simulated genetic values, from the QTL kinship of the selected lines
    K_qtl = A_genomic(qtl.genotypes - 1, min_MAF=0.0, max_missing=0.0, shrink=True, device="cuda").cpu().numpy()
    Lk = np.linalg.cholesky(K_qtl)
    z = rng.normal(size=n)
    u = z @ Lk.T * np.sqrt(SIGMA_G)

    df = qtl.metadata.copy()
    df["y"] = BETA + u + rng.normal(scale=np.sqrt(SIGMA_R), size=n)

    # marker kinship of the same lines: what the solvers actually get
    K_snp = A_genomic(snp.genotypes - 1, min_MAF=0.05, max_missing=0.1, shrink=True, device="cuda").cpu().numpy()
    Kinv = np.linalg.inv(K_snp)                 # <-- OUTSIDE the timer
    Klogdet = np.linalg.slogdet(K_snp)[1]       # <-- OUTSIDE the timer

    del K_qtl, Lk, K_snp
    gc.collect()

    return df, Kinv, Klogdet, u


# %% output
fieldnames = [
    "size", "solver", "method", "device", "conv",
    "intercept", "Sa", "Sr", "LL", "accuracy", "launch", "time",
]

csv_file = open("bench_GBLUP.csv", "w", newline="")
writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction="ignore")
writer.writeheader()
csv_file.flush()


# %% run
for n_sel in SIZES:

    df_sel, Kinv, Klogdet, u_sel = build_data(n_sel)

    codes = np.arange(1, n_sel + 1)             # sequential code = order of K_snp
    y = df_sel["y"].to_numpy()

    # ------------------------------------------------------------------ WOMBAT
    if RUN_WOMBAT:
        for meth in WOMBAT_METHODS:
            if meth == "em" and n_sel > EM_MAX_SIZE:
                continue
            wombat_reset()
            wombat_write_inputs(codes, y, Kinv, Klogdet, n_sel, meth)   # OUTSIDE the timer

            elapsed, t0 = wombat_run(meth)                              # timed
            res = wombat_parse()

            row = {
                "size": n_sel,
                "solver": "WOMBAT",
                "method": meth,
                "device": f"CPU ({N_THREADS})",
                "conv": res["conv"],
                "intercept": res["intercept"],
                "Sa": res["Sa"],
                "Sr": res["Sr"],
                "LL": -2.0 * res["logL"],   # -2logL ; additive constant != breedR/pyreml
                "accuracy": np.corrcoef(res["uhat"], u_sel)[0, 1],
                "launch": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
                "time": elapsed,
            }
            writer.writerow(row)
            csv_file.flush()

    # ------------------------------------------------------------------ pyreml
    if RUN_PYREML:
        for device in DEVICES:
            for dtype in DTYPES:

                t0 = time.time()
                mod_pyreml = MixedModel.from_dataframe(
                    response  = "y",
                    fixed     = "1",
                    random    = Random(
                        formula      = "1",
                        unit         = "individual",
                        right_hand   = "str",
                        precision    = Kinv,
                        logdet_K     = Klogdet,
                        matrix_index = df_sel["individual"],
                    ),
                    data = df_sel,
                    device = device,
                ).fit(dtype)

                elapsed = time.time() - t0

                uhat = mod_pyreml.random[0].uhat.cpu().numpy().ravel()
                row = {
                    "size": n_sel,
                    "solver": "pyreml",
                    "method": f"{dtype} - SMW" if mod_pyreml.SMW else f"{dtype}",
                    "device": mod_pyreml._log[0]["gpu"] if device.startswith("cuda") else f"CPU ({N_THREADS})",
                    "conv": mod_pyreml.opti_REML.converged,
                    "intercept": mod_pyreml.estimates["estimate"][0],
                    "Sa": mod_pyreml.random[0].variance["sigma"],
                    "Sr": mod_pyreml.residual.variance["sigma"],
                    "LL": mod_pyreml.neg2loglik,
                    "accuracy": np.corrcoef(uhat, u_sel)[0, 1],
                    "launch": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
                    "time": elapsed,
                }
                writer.writerow(row)
                csv_file.flush()

                del mod_pyreml
                gc.collect()
                torch.cuda.empty_cache()

    del df_sel, Kinv, u_sel
    gc.collect()

csv_file.close()

# %%