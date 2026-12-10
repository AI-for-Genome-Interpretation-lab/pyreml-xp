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
import time
import csv
import torch

torch.set_num_threads(N_THREADS)
torch.set_num_interop_threads(N_THREADS)

from meiosim import Arabidopsis, MISSING
from pyreml import (
    Random,
    Residual,
    MixedModel,
)
from kinship import kinship

# ---------------------------------------------------------------------------
# CONFIG  (everything depends on this)
# ---------------------------------------------------------------------------
responses = ["DTF1", "DTF2", "DTF3", "CL", "Diameter", "Length", "RBN", "RL"]
n_axes    = 2                         # number of common factors (reduced rank)
q         = len(responses)            # number of traits

CLONE_THRESHOLD = 0.90                # genotypic correlation above which lines are quasi clones

RUN_WOMBAT = True
WOMBAT_METHODS = ["pxai"]

RUN_PYREML = True
DTYPES_BY_GPU = {"L40S": ["double", "mixed"], "A100": ["double"]}
DTYPES = next(v for k, v in DTYPES_BY_GPU.items() if k in torch.cuda.get_device_name())

RUN_LEVELED = True                    # manual pipeline, WOMBAT-level stopping rule
LEVELED_CRITERION = 2 * 0.032223      # WOMBAT's own |delta -2logL| at its last iteration

# common starting variance imposed on ALL solvers: 0.9*I + 0.1*J
SIGMA0 = 0.9 * np.eye(q) + 0.1 * np.ones((q, q))

WOMBAT_EXE = Path("wombat").resolve()

WOMBAT_ALGO = {
    "ai": "--aireml",
    "pxai": "--pxai",
    "em": "--emalg",
}

# ---------------------------------------------------------------------------
# WOMBAT helpers
# ---------------------------------------------------------------------------
def wombat_reset(work):
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)


def _write_gin(path, Kinv, Klogdet):
    """Kinv as lower triangle, WOMBAT format (column, row, value) + logdet(K)."""
    il = np.tril_indices(Kinv.shape[0])                        # il[0]=row >= il[1]=column
    trip = np.column_stack([il[1] + 1, il[0] + 1, Kinv[il]])   # column, row, value
    with open(path, "w") as f:
        f.write(f"{Klogdet:.10f}\n")
        np.savetxt(f, trip, fmt=["%d", "%d", "%.10e"])


def _tri_vals(M):
    """Upper-triangle values (row-major), one value per line.
    One-value-per-line avoids WOMBAT's record-length limit entirely."""
    q_ = M.shape[0]
    return "\n".join(f"{M[i, j]:.10e}" for i in range(q_) for j in range(i, q_))


def wombat_write_inputs(long_data, n, Kinv, Klogdet, FFp, Psi, R, meth, work):
    """Write data.dat (long, DUPLICATED code column), animal.gin, bnimal.gin
    (identical) and wombat.par. All OUTSIDE the timer.

    Starting values come from pyreml's own FA instantiation so that all
    solvers start from the exact same point:
      - common (reduced rank) seeded with FF'  (already rank n_axes)
      - specific (DIAG)       seeded with Psi
      - residual (full)       seeded with R
    """

    long_data = long_data.sort_values(["code", "traitno"], kind="stable")

    # --- long data: traitno  animal  bnimal  mu  y -------------------------
    # duplicated code column (WOMBAT forbids one column serving 2 effects)
    tn = long_data["traitno"].to_numpy()
    cd = long_data["code"].to_numpy()
    mu = np.ones(len(long_data), dtype=int)
    yv = long_data["y"].to_numpy()
    data = np.column_stack([tn, cd, cd, mu, yv])
    np.savetxt(work / "data.dat", data, fmt=["%d", "%d", "%d", "%d", "%.10e"])

    # --- two identical .gin files (same K for common and specific) --------
    _write_gin(work / "animal.gin", Kinv, Klogdet)
    _write_gin(work / "bnimal.gin", Kinv, Klogdet)

    # --- starting values (from pyreml, shared across all solvers) ---------
    common_vals = _tri_vals(FFp)
    resid_vals  = _tri_vals(R)
    spec_vals = "\n".join(f"{x:.10e}" for x in Psi)

    trnos   = " ".join(str(i) for i in range(1, q + 1))
    trlines = "\n".join(f"tr {responses[i]} {i + 1}" for i in range(q))

    # animal (common, rank n_axes) and bnimal (specific, DIAG): names differing
    # only by the first letter -> WOMBAT recognizes the FA automatically.
    par = f"""COMMENT FA bench q={q} axes={n_axes} meth={meth}
ANALYSIS MUV PC {q}
DATA data.dat GRP
TRNOS {trnos}
traitno {q}
animal {n}
bnimal {n}
mu 1
NAMES {" ".join(responses)}
END
MODEL
SUBJ animal
FIX mu
RAN animal gin
RAN bnimal gin
{trlines}
END MODEL
VAR animal {q} {n_axes}
{common_vals}
VAR bnimal {q} {q} DIAG
{spec_vals}
VAR residual {q} {q}
{resid_vals}
"""
    (work / "wombat.par").write_text(par)


def wombat_run(meth, work):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(N_THREADS)
    env["MKL_NUM_THREADS"] = str(N_THREADS)

    cmd = [
        str(WOMBAT_EXE),
        "-t",
        "--batch",
        "--dense",
        "--nohead",
        f"--threads{N_THREADS}",
        WOMBAT_ALGO[meth],
        "wombat.par",
    ]

    t0 = time.time()
    proc = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True)
    elapsed = time.time() - t0

    # WOMBAT exits with rc=0 even on a .par error -> we check the output
    if not (work / "SumEstimates.out").exists():
        log = (work / "WOMBAT.log").read_text() if (work / "WOMBAT.log").exists() else "(no log)"
        raise RuntimeError(
            f"WOMBAT did not produce SumEstimates.out (rc={proc.returncode}).\n"
            f"--- WOMBAT.log ---\n{log}\n--- stderr ---\n{proc.stderr}"
        )
    return elapsed, t0


def _floats(s):
    """All parseable floats on a line (labels like 'Value'/'Trace' are dropped)."""
    out = []
    for tok in s.split():
        try:
            out.append(float(tok))
        except ValueError:
            pass
    return out


def _re_block(txt, name):
    """Lines of the '***** Estimates for RE ... "name"' block (up to the next *****).
    'animal'/'bnimal' match exactly; 'a+bnimal' is never a false hit because the
    quotes in the search pattern ("animal") don't occur inside "a+bnimal"."""
    lines = txt.splitlines()
    start = next((i for i, l in enumerate(lines)
                  if "Estimates for RE" in l and f'"{name}"' in l), None)
    if start is None:
        raise RuntimeError(f'RE block "{name}" not found in SumEstimates.out')
    end = next((i for i in range(start + 1, len(lines)) if "*****" in lines[i]),
               len(lines))
    return lines[start:end]


def _read_eigen(block, k):
    """WOMBAT's printed eigen-decomposition of a reduced-rank block.
    Returns (Lambda[k] desc, Q[q, k]). The 'Value' line wraps past 6 columns
    (continuation lines collected until '(%)'); eigenvector rows are one trait
    per line, index-prefixed, and do not wrap up to q=8."""
    vi = next(i for i, l in enumerate(block)
              if l.strip().lower().startswith("eigenvalues of covariance"))
    vals = []
    for l in block[vi + 1:]:
        if l.strip().startswith("(%)"):
            break
        vals += _floats(l)
    Lam = np.array(vals[:k], dtype=float)

    ei = next(i for i, l in enumerate(block)
              if l.strip().lower().startswith("eigenvectors of covariance"))
    rows = []
    for l in block[ei + 1:]:
        f = _floats(l)
        if len(f) < 1 + k:           # left the eigenvector table
            break
        rows.append(f[1:1 + k])      # f[0] = row index
    Q = np.array(rows, dtype=float)
    return Lam, Q


def _read_diag(block, q_):
    """Specific variances of a DIAG effect, printed by WOMBAT as a
    'Variance components' list (index + value per line), NOT as a matrix."""
    vi = next((i for i, l in enumerate(block)
               if l.strip().lower().startswith("variance components")), None)
    if vi is None:
        raise RuntimeError("'Variance components' not found in bnimal block")
    psi = []
    for l in block[vi + 1:]:
        f = _floats(l)
        if len(f) < 2:               # table ended
            break
        psi.append(f[1])             # f[0] = row index
        if len(psi) == q_:
            break
    return np.array(psi, dtype=float)


def _read_resid_cov(txt, q_):
    """Residual covariance matrix, from the 'Estimates of residual covariances'
    block. WOMBAT prints the LOWER triangle, one row per line, wrapping past 6
    columns. Each row is preceded by its index, so the flat stream of floats is
    [1, a11, 2, a21, a22, 3, a31, a32, a33, ...]: consuming it positionally is
    wrap-agnostic and needs no line-based logic."""
    lines = txt.splitlines()
    start = next((i for i, l in enumerate(lines)
                  if "Estimates of residual covariances" in l), None)
    if start is None:
        raise RuntimeError("residual covariance block not found in SumEstimates.out")
    ci = next(i for i in range(start, len(lines))
              if lines[i].strip().lower().startswith("covariance matrix"))

    vals = []
    for l in lines[ci + 1:]:
        if l.strip().lower().startswith("eigenvalues"):
            break
        vals += _floats(l)

    R = np.zeros((q_, q_), dtype=float)
    pos = 0
    for i in range(q_):
        if pos >= len(vals) or int(round(vals[pos])) != i + 1:
            raise RuntimeError("unexpected layout in the residual covariance block")
        pos += 1
        for j in range(i + 1):
            R[i, j] = R[j, i] = vals[pos]
            pos += 1
    return R


def _read_intercepts(work, q_):
    """The q intercepts (one per trait) from FixSolutions.out, in trait order.
    Each 'mu' line is assumed to carry the solution as its last float."""
    vals = []
    for l in (work / "FixSolutions.out").read_text().splitlines():
        if "mu" in l.split():
            f = _floats(l)
            if f:
                vals.append(f[-1])
    if len(vals) != q_:
        raise RuntimeError(
            f"expected {q_} intercepts in FixSolutions.out, found {len(vals)}"
        )
    return np.array(vals, dtype=float)


def wombat_parse_fa(work):
    """FA solution read from WOMBAT's own printed quantities:
      common FF' -> eigenvalues (Lambda) + eigenvectors (Q) of the 'animal' block
      specific D -> 'Variance components' of the 'bnimal' block (Psi)
      residual   -> full covariance matrix R
      fixed      -> the q intercepts
    The downstream reconstruction Gamma Gamma' + diag(Psi) reproduces the
    'a+bnimal' (Sigma) block exactly, so it is not parsed here.
    Convergence uses WOMBAT's own verdict rather than Delta logL alone."""
    txt = (work / "SumEstimates.out").read_text()

    conv_txt = txt
    logf = work / "WOMBAT.log"
    if logf.exists():
        conv_txt += logf.read_text()
    conv = "convergence has not been achieved" not in conv_txt.lower()

    Lam, Q = _read_eigen(_re_block(txt, "animal"), n_axes)
    Psi     = _read_diag(_re_block(txt, "bnimal"), q)
    R       = _read_resid_cov(txt, q)
    mu      = _read_intercepts(work, q)

    return conv, Q, Lam, Psi, R, mu


def add_axes(row, Q, Lam):
    for i in range(n_axes):
        row[f"Q{i + 1}"] = ",".join(map(str, Q[:, i]))
        row[f"l{i + 1}"] = float(Lam[i])
    return row


def make_random(init):
    """The genetic FA effect. `init` sets the FA starting covariance (d x d)."""
    return Random(
        formula      = "1",
        unit         = "individual",
        right_hand   = "str",
        left_hand    = "fa",
        n_axes       = n_axes,
        precision    = Kinv,
        logdet_K     = Klogdet,
        matrix_index = pop.metadata["individual"].astype(str),
        init         = init,
        jitter       = 1e-6,
    )


def pyreml_fa_seed(Sigma0, pheno):
    """Build a pyreml FA model WITHOUT fitting and read back the starting
    values it instantiates (FF' for the common part, Psi for the specific,
    R for the residual), so WOMBAT starts from the exact same point.

    Relies on formula='1' => c=1 => d = q, matching the FA log_S layout
    [ M (d*n_axes) | log_Lambda (n_axes) | log_Psi (d) ] from build_S.
    """
    mod = MixedModel.from_dataframe(
        response = responses,
        fixed    = "1",
        random   = make_random(Sigma0),
        residual = Residual(left_hand="full", init=Sigma0),
        data     = pheno,
        device   = "cpu",
    )
    comp = mod.random[0]
    d = q
    log_S = comp.log_S.detach()
    M   = log_S[: d * n_axes].reshape(d, n_axes)
    Q, _ = torch.linalg.qr(M)
    Lam = torch.exp(log_S[d * n_axes: d * n_axes + n_axes])
    Psi = torch.exp(log_S[d * n_axes + n_axes:])
    FFp = ((Q * Lam) @ Q.T).cpu().numpy()          # d x d, rank n_axes
    Psi = Psi.cpu().numpy()                        # d
    R   = mod.residual.build_S().detach().cpu().numpy()   # d x d, full (= SIGMA0)
    return FFp, Psi, R


# ---------------------------------------------------------------------------
# CSV  (schema = FA res dict, dynamic based on n_axes)
# ---------------------------------------------------------------------------
axis_fields = [f"Q{i}" for i in range(1, n_axes + 1)] + [f"l{i}" for i in range(1, n_axes + 1)]
fieldnames = (
    ["traits", "solver", "method", "device", "conv", "launch", "time"]
    + axis_fields
    + ["psi", "R", "intercepts"]
)

csv_file = open("bench_fa.csv", "w", newline="")
writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction="ignore")
writer.writeheader()
csv_file.flush()

# ---------------------------------------------------------------------------
# DATA (taken from fa.py)
# ---------------------------------------------------------------------------

pop = Arabidopsis(0, seed=42) # the whole RegMap panel
print(pop.genotypes.shape)

# keep individuals with at least one non-NA phenotype among responses
ok = pop.phenotypes[responses].notna().any(axis=1)
pheno_ids = set(pop.phenotypes.loc[ok, "individual"])
keep = pop.metadata["individual"].isin(pheno_ids).to_numpy()
pop = pop.subset(np.where(keep)[0].tolist())
print(pop.genotypes.shape)

# remove clones and quasi clones.
# Same recoding as the kinship helper: the int8 dosage is centered to -1/0/1
# and missing calls are turned into NaN. A plain Z @ Z.T on the raw int8 would
# overflow silently and would count the missing code as a genotype; a masked
# correlation keeps the 0.90 threshold on the scale it was calibrated for.
Zc = pop.genotypes.astype(np.float64) - 1.0
Zc[pop.genotypes == MISSING] = np.nan
C = np.ma.corrcoef(np.ma.masked_invalid(Zc)).filled(0.0)
dup = (np.triu(C, 1) >= CLONE_THRESHOLD).any(axis=0)
pop = pop.subset(np.where(~dup)[0].tolist())
print(pop.genotypes.shape)

del Zc, C

# kinship
K = kinship(pop, min_MAF=0.05, max_missing=0.1, shrink=True)

Kt = torch.as_tensor(K, dtype=torch.double, device="cuda")
Kinv = torch.linalg.inv(Kt)               # <-- OUTSIDE the timer
Klogdet = torch.linalg.slogdet(Kt)[1]     # <-- OUTSIDE the timer
Kinv = Kinv.cpu().numpy()
Klogdet = Klogdet.cpu().item()

# individual -> code 1..n mapping (order of K = order of pop.metadata)
ids = pop.metadata["individual"].to_numpy()
id_to_code = {v: i + 1 for i, v in enumerate(ids)}
n = len(ids)

# ---------------------------------------------------------------------------
# PHENOTYPES
# ---------------------------------------------------------------------------
# Single scaling for every solver: each trait is centered and reduced, so the
# traits enter the FA on a common unit scale and the shared SIGMA0 starting
# point means the same thing for all of them.
pheno = pop.phenotypes.copy()
pheno[responses] = (
    pheno[responses] - pheno[responses].mean()
) / pheno[responses].std()

# wide -> long, code column, missing values dropped
long_data = (
    pheno
    .melt(id_vars=["individual"], value_vars=responses, var_name="trait", value_name="y")
    .dropna(subset=["y"])
)
long_data["traitno"] = long_data["trait"].map({r: i + 1 for i, r in enumerate(responses)})
long_data["code"] = long_data["individual"].map(id_to_code)

# shared starting point for every solver, taken from pyreml's own FA init
FFp, Psi_seed, R_seed = pyreml_fa_seed(SIGMA0, pheno)

# ---------------------------------------------------------------------------
# WOMBAT
# ---------------------------------------------------------------------------
# %%
if RUN_WOMBAT:
    for meth in WOMBAT_METHODS:

        work = Path(f"wombat_files_meth{meth}")

        wombat_reset(work)
        wombat_write_inputs(long_data, n, Kinv, Klogdet, FFp, Psi_seed, R_seed, meth, work)   # OUTSIDE the timer

        elapsed, t0 = wombat_run(meth, work)                                                  # timed

        conv, Q, Lam, Psi, R, mu = wombat_parse_fa(work)

        row = {
            "traits": ",".join(map(str, responses)),
            "solver": "WOMBAT",
            "method": meth,
            "device": f"CPU ({N_THREADS})",
            "conv": conv,
            "launch": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
            "time": elapsed,
            "psi": ",".join(map(str, Psi)),
            "R": ",".join(map(str, R.ravel())),
            "intercepts": ",".join(map(str, mu)),
        }
        add_axes(row, Q, Lam)
        writer.writerow(row)
        csv_file.flush()

# ---------------------------------------------------------------------------
# pyreml
# ---------------------------------------------------------------------------
# %%
if RUN_PYREML:
    for dtype in DTYPES:
        t0 = time.time()
        mod_pyreml = MixedModel.from_dataframe(
            response = responses,
            fixed    = "1",
            random   = make_random(SIGMA0),
            residual = Residual(left_hand="full", init=SIGMA0, jitter = 1e-6),
            data     = pheno,
            device   = "cuda",
        ).fit(dtype)
        elapsed = time.time() - t0

        fa = mod_pyreml.random[0].variance["metadata"]["fa"]
        # estimates is response-outer / term-inner; fixed="1" gives one term per
        # response, so the estimate column is already the q intercepts in order.
        mu = mod_pyreml.estimates["estimate"].to_numpy()
        R = np.asarray(mod_pyreml.residual.variance["sigma"], dtype=float)

        row = {
            "traits": ",".join(map(str, responses)),
            "solver": "pyreml",
            "method": f"{dtype} - SMW" if mod_pyreml.SMW else f"{dtype}",
            "device": mod_pyreml._log[0]["gpu"],
            "conv": mod_pyreml.opti_REML.converged,
            "launch": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
            "time": elapsed,
            "psi": ",".join(map(str, fa["Psi"])),
            "R": ",".join(map(str, R.ravel())),
            "intercepts": ",".join(map(str, mu)),
        }
        add_axes(row, fa["Q"], fa["Lambda"])
        writer.writerow(row)
        csv_file.flush()

# ---------------------------------------------------------------------------
# pyreml, leveled
# ---------------------------------------------------------------------------
# %%
# Manual fit() replay (double path) with the stopping rule hardcoded to WOMBAT's
# own last |delta -2logL|. Purpose is timing the walk to the same plateau, not
# producing estimates: fit() never exposes `criterion`, this is a debug entry
# point only. Written to the same CSV schema as the other solvers, identified
# by its `method` label; step counts and -2logL go to stdout only.
if RUN_LEVELED:
    torch.cuda.synchronize()
    t0 = time.time()

    mod_lvl = MixedModel.from_dataframe(          # instantiation inside the timer
        response = responses,
        fixed    = "1",
        random   = make_random(SIGMA0),
        residual = Residual(left_hand="full", init=SIGMA0, jitter=1e-6),
        data     = pheno,
        device   = "cuda",
    )
    mod_lvl.migrate(torch.double)
    mod_lvl.OLS(terminate=False)
    mod_lvl.REML(criterion=LEVELED_CRITERION)
    mod_lvl.HMME()

    torch.cuda.synchronize()
    elapsed = time.time() - t0

    print(
        f"leveled: criterion={mod_lvl.opti_REML.absolute_tolerance:.6g} "
        f"steps={len(mod_lvl.opti_REML.loss)} "
        f"adam={mod_lvl.opti_REML.adam_total} "
        f"-2logL={mod_lvl.opti_REML.loss[-1]:.6f} "
        f"conv={mod_lvl.opti_REML.converged}"
    )

    fa = mod_lvl.random[0].variance["metadata"]["fa"]
    mu = mod_lvl.estimates["estimate"].to_numpy()
    R = np.asarray(mod_lvl.residual.variance["sigma"], dtype=float)

    row = {
        "traits": ",".join(map(str, responses)),
        "solver": "pyreml",
        "method": f"leveled: {mod_lvl.opti_REML.absolute_tolerance:.6g}" + (" - SMW" if mod_lvl.SMW else ""),
        "device": torch.cuda.get_device_name("cuda"),
        "conv": mod_lvl.opti_REML.converged,
        "launch": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
        "time": elapsed,
        "psi": ",".join(map(str, fa["Psi"])),
        "R": ",".join(map(str, R.ravel())),
        "intercepts": ",".join(map(str, mu)),
    }
    add_axes(row, fa["Q"], fa["Lambda"])
    writer.writerow(row)
    csv_file.flush()

    opti = mod_lvl.opti_REML
    print(
        f"\n--- pyreml leveled ---\n"
        f"device                : {torch.cuda.get_device_name('cuda')}\n"
        f"SMW                   : {mod_lvl.SMW}\n"
        f"criterion requested   : {LEVELED_CRITERION:.6g}\n"
        f"criterion effective   : {opti.absolute_tolerance:.6g}\n"
        f"degenerate            : {opti.degenerate}\n"
        f"converged             : {opti.converged}\n"
        f"n steps total         : {len(opti.loss)}\n"
        f"n steps adam          : {opti.adam_total}\n"
        f"-2logL final          : {opti.loss[-1]:.6f}\n"
        f"last |delta -2logL|   : {abs(opti.loss[-1] - opti.loss[-2]):.6g}\n"
    )


# %%
csv_file.close()