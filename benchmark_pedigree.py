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
import pandas as pd
import pickle
import time
import torch
import csv
import gc

torch.set_num_threads(N_THREADS)
torch.set_num_interop_threads(N_THREADS)

from pyreml import (
    Random,
    MixedModel,
    A_pedigree,
    A_genomic,
    prepare_pedigree,
)

# %% config
# ---------------------------------------------------------------------------
# WOMBAT configuration
# ---------------------------------------------------------------------------
WOMBAT_EXE = Path("wombat").resolve()          # executable at the project root
WORK       = Path("wombat_files")              # working directory (wiped on every run)
CONV_C     = 1.0e-8                            # convergence criterion (delta logL)

# Algo -> WOMBAT run option.
#   --aireml  : straight AI-REML
#   --emalg   : standard EM
# Format --airemln,C : n = max iterates, C = threshold on delta logL.
WOMBAT_ALGO = {
    "ai": f"--aireml500,{CONV_C:.1e}",
    "em": f"--emalg2000,{CONV_C:.1e}",
}


def build_full_pedigree(meta):
    """Return the pedigree with lines re-parented onto their start.

    founder : sire = dam = ""   (unknown)
    start   : sire, dam = founder ids
    line    : sire = dam = the start sharing the same (sire, dam) couple
    """
    ped = meta[["individual", "sire", "dam", "stage"]].copy()
    ped[["sire", "dam"]] = ped[["sire", "dam"]].fillna("").astype(str)

    starts = ped[ped["stage"] == "start"]
    # exactly one start per (sire, dam) couple
    key2start = dict(zip(zip(starts["sire"], starts["dam"]), starts["individual"]))

    is_line = ped["stage"] == "line"
    # KeyError here would mean the (sire, dam) order was flipped by cross():
    # fail loudly rather than silently attach the wrong parent.
    parent = [
        key2start[(s, d)]
        for s, d in zip(ped.loc[is_line, "sire"], ped.loc[is_line, "dam"])
    ]
    ped.loc[is_line, "sire"] = parent
    ped.loc[is_line, "dam"] = parent

    return ped


def ancestral_closure(ped, ids):
    """`ids` plus all their ancestors, topologically ordered (parents first)."""
    parents = {
        i: (s, d)
        for i, s, d in zip(ped["individual"], ped["sire"], ped["dam"])
    }

    keep, stack = set(), list(ids)
    while stack:
        i = stack.pop()
        if i in keep or i == "":
            continue
        keep.add(i)
        s, d = parents.get(i, ("", ""))
        stack.extend([s, d])

    sub = ped[ped["individual"].isin(keep)].copy()

    # topological order: founders -> starts -> lines
    depth = {"founder": 0, "start": 1, "line": 2}
    sub["_d"] = sub["stage"].map(depth)
    sub = sub.sort_values("_d").drop(columns="_d").reset_index(drop=True)
    return sub


# %% wombat io
def wombat_reset():
    """Wipe the working directory entirely (inputs + WOMBAT outputs)."""
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)


def wombat_write_inputs(ped_sub, code, y_ids, y, meth):
    """Write pedigree.dat, data.dat and wombat.par. Done BEFORE the timer.

    ped_sub : topologically sorted pedigree (individual, sire, dam)
    code    : dict id -> integer 1..N
    y_ids   : ids of the phenotyped animals (subset of ped_sub)
    y       : phenotypes, aligned on y_ids
    """
    N = len(ped_sub)

    # --- pedigree.dat: animal sire dam (0 = unknown) -----------------------
    # WOMBAT builds A^-1 itself (Henderson's rules) -> no inversion, no logdet.
    rows = np.column_stack([
        [code[i] for i in ped_sub["individual"]],
        [code.get(s, 0) if s != "" else 0 for s in ped_sub["sire"]],
        [code.get(d, 0) if d != "" else 0 for d in ped_sub["dam"]],
    ])
    np.savetxt(WORK / "pedigree.dat", rows, fmt="%d")

    # --- data.dat: columns  mu  animal  y ----------------------------------
    data = np.column_stack([
        np.ones(len(y)),
        [code[i] for i in y_ids],
        y,
    ])
    np.savetxt(WORK / "data.dat", data, fmt=["%d", "%d", "%.10e"])

    # --- parameter file ----------------------------------------------------
    # RAN animal NRM (not GIN) -> triggers the sparse pedigree path.
    # `animal N` = size of the FULL pedigree, not the number of records.
    par = f"""COMMENT PBLUP bench N={N} meth={meth}
ANALYSIS UNI
PEDS pedigree.dat
DATA data.dat
mu 1
animal {N}
y
END DATA
MODEL
FIX mu
RAN animal NRM
TRAIT y
END MODEL
VAR animal 1
1.0
VAR residual 1
1.0
"""
    (WORK / "wombat.par").write_text(par)


# %% wombat run / parse
def wombat_run(meth):
    """Run WOMBAT and return the elapsed time (subprocess only)."""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(N_THREADS)
    env["MKL_NUM_THREADS"] = str(N_THREADS)

    # !!: no --dense
    cmd = [
        str(WOMBAT_EXE),
        "-t",                      # terse
        "--batch",                 # no interactive pause
        "--nocenter",              # raw y -> intercept comparable to y~1
        "--nolsq",                 # single fixed effect, no dependency
        "--nohead",                # no header in RnSoln_*.dat
        "--self",                  # allow selfings           
        f"--threads{N_THREADS}",
        WOMBAT_ALGO[meth],
        "wombat.par",
    ]

    t0 = time.time()
    proc = subprocess.run(cmd, cwd=WORK, env=env, capture_output=True, text=True)
    elapsed = time.time() - t0

    if proc.returncode != 0:
        raise RuntimeError(
            f"WOMBAT failed (rc={proc.returncode}).\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )
    return elapsed, t0


def wombat_parse(code, y_ids):
    """Extract Sa, Sr, logL, uhat, intercept, conv from the output files."""
    # BestPoint: line0 = logL nparam ; then residual (Sr) ; then animal (Sa)
    bp = (WORK / "BestPoint").read_text().splitlines()
    logL = float(bp[0].split()[0])
    Sr   = float(bp[1].split()[0])
    Sa   = float(bp[2].split()[0])

    # Iterates: last line, col4 = delta logL
    it = [l.split() for l in (WORK / "Iterates").read_text().splitlines() if l.strip()]
    it = [c for c in it if c[0] in ("AI", "PX", "EM")]
    conv = abs(float(it[-1][3])) < CONV_C

    # RnSoln_animal.dat: col1 = running no (= our integer code), col4 = solution.
    # uhat spans the WHOLE pedigree -> realign on the phenotyped lines only.
    arr = np.atleast_2d(np.loadtxt(WORK / "RnSoln_animal.dat"))
    sol = dict(zip(arr[:, 0].astype(int), arr[:, 3]))
    uhat = np.array([sol[code[i]] for i in y_ids])

    # FixSolutions.out: intercept (best-effort; verify against the real file)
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


# %% output
fieldnames = [
    "size", "solver", "method", "device", "conv",
    "intercept", "Sa", "Sr", "LL", "accuracy", "launch", "time",
]

csv_file = open("bench_pedigree.csv", "w", newline="")
writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction="ignore")
writer.writeheader()
csv_file.flush()

# %% import data
with open("geno.pkl", "rb") as f:
    snp, qtl = pickle.load(f)

# full metadata: founders + starts + lines. Do NOT subset to lines: the
# founders and starts ARE the carriers of relatedness in a pedigree model.
meta = snp.metadata.copy()
ped_full = build_full_pedigree(meta)

line_ids = ped_full.loc[ped_full["stage"] == "line", "individual"].to_numpy()


# %% import data
with open("geno.pkl", "rb") as f:
    snp, qtl = pickle.load(f)

qtl = qtl.subset({"stage": ["line"]})
Z_qtl = qtl.genotypes
K_qtl = A_genomic(
    Z_qtl,
    min_MAF     = 0.0,
    max_missing = 0.0,
    shrink      = True
)

# %% simulation
SigmaG = 10
SigmaR = 10
beta = 100

rng = np.random.default_rng(seed=42)

# %%
# u simulated from K_qtl, as in the original benchmark
K_qtl = A_genomic(Z_qtl, min_MAF=0.0, max_missing=0.0, shrink=True)
Lk = np.linalg.cholesky(K_qtl)
z  = rng.normal(size=Z_qtl.shape[0])
u  = z @ Lk.T * np.sqrt(SigmaG)
u_map = dict(zip(qtl.metadata["individual"], u))

df = qtl.metadata.copy()
df["y"] = beta + u + rng.normal(scale=np.sqrt(SigmaR), size=len(df))

df.head()

ped_all = prepare_pedigree(
    ped_full.rename(columns={"individual": "ID", "sire": "SIRE", "dam": "DAM"})
            [["ID", "SIRE", "DAM"]]
)
A_all   = A_pedigree(ped_all)
ids_all = ped_all["id"].tolist()

# %% benchmark
for n_sel in range(1000, 15_001, 1000):
    sel = rng.choice(np.arange(len(df)), size=n_sel, replace=False)

    df_sel  = df.iloc[sel].copy()
    sel_ids = df_sel["individual"].to_numpy()
    y       = df_sel["y"].to_numpy()

    # ancestors must be included, otherwise A is wrong. Cost is bounded:
    # N ~ n_sel + (n_starts + n_founders), i.e. a few hundred extra rows.
    ped_sub = ancestral_closure(ped_full, sel_ids)
    N       = len(ped_sub)
    code    = {i: k + 1 for k, i in enumerate(ped_sub["individual"])}

    # ------------------------------------------------------------------ WOMBAT
    for meth in ["ai"]:
        wombat_reset()
        wombat_write_inputs(ped_sub, code, sel_ids, y, meth)   # OUTSIDE the timer

        elapsed, t0 = wombat_run(meth)                         # timed
        res = wombat_parse(code, sel_ids)

        writer.writerow({
            "size": n_sel,
            "solver": "[pedigree] WOMBAT",
            "method": meth,
            "device": f"CPU ({N_THREADS})",
            "conv": res["conv"],
            "intercept": res["intercept"],
            "Sa": res["Sa"],
            "Sr": res["Sr"],
            "LL": -2.0 * res["logL"],   # additive constant != pyreml
            "accuracy": np.corrcoef(res["uhat"], u[sel])[0, 1],
            "launch": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
            "time": elapsed,
        })
        csv_file.flush()

    # ------------------------------------------------------------------ pyreml
    #for device in ["cpu", "cuda"]:
    for dtype in []:
        ped_py = prepare_pedigree(
            ped_sub.rename(columns={"individual": "ID", "sire": "SIRE", "dam": "DAM"})
                   [["ID", "SIRE", "DAM"]]
        )
        K = A_pedigree(ped_py)
        Kinv = np.linalg.inv(K)
        Klogdet = np.linalg.slogdet(K)[1]

        t0 = time.time()
        mod_pyreml = MixedModel.from_dataframe(
            response = "y",
            fixed    = "1",
            random   = Random(
                formula      = "1",
                unit         = "individual",
                right_hand   = "str",
                precision    = Kinv,
                logdet_K     = Klogdet,
                matrix_index = ped_py["id"].tolist(),
            ),
            data = df_sel,
            device = "cuda",
        ).fit(dtype)

        elapsed = time.time() - t0

        uhat_all = mod_pyreml.random[0].uhat.cpu().numpy().ravel()
        pos      = {i: k for k, i in enumerate(ped_py["id"])}
        uhat     = uhat_all[[pos[i] for i in sel_ids]]

        writer.writerow({
            "size": n_sel,
            "solver": "[pedigree] pyreml",
            "method": f"{dtype} - SMW" if mod_pyreml.SMW else dtype,
            "device": mod_pyreml._log[0]["gpu"],
            "conv": mod_pyreml.opti_REML.converged,
            "intercept": mod_pyreml.estimates["estimate"][0],
            "Sa": mod_pyreml.random[0].variance["sigma"],
            "Sr": mod_pyreml.residual.variance["sigma"],
            "LL": mod_pyreml.neg2loglik,
            "accuracy": np.corrcoef(uhat, u[sel])[0, 1],
            "launch": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
            "time": elapsed,
        })
        csv_file.flush()

        del mod_pyreml, K, ped_py
        gc.collect()
        torch.cuda.empty_cache()

csv_file.close()

# %%