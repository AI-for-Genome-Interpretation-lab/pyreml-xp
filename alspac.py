# %% [markdown]
# ## Analysis of the ALSPAC panel

# %% set thread limits (before any numpy/torch/MKL import)
import os
N_THREADS = 24
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = str(N_THREADS)

# %%
import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats
from pyreml import (
    MixedModel,
    Random,
    Residual,
)
import gc
from scipy.stats import norm
import json
import os

# %%
from alspac_prepare import get_geno, get_pheno

df = get_pheno()
matrix_index, markerinfo, Z = get_geno()

# %%
mask = df["age"].isin([8, 11]) & df["height"].notna() & df["height"].ne(0)

df.loc[mask, "bmi"] = (
    df.loc[mask, "weight"]
    / (df.loc[mask, "height"] / 100) ** 2
)

# %%
ids = df["sample"].dropna().unique()[:60]
for sid in ids:
    sub = df[(df["sample"] == sid) & df["bmi"].notna()]
    if len(sub) > 1:
        plt.plot(sub["age_real"], sub["bmi"], marker="o", lw=0.7, alpha=0.5)

plt.xlabel("age (days)")
plt.ylabel("BMI")

# %%
for sid in ids:
    sub = df[(df["sample"] == sid) & df["height"].notna()]
    if len(sub) > 1:
        plt.plot(sub["age_real"], sub["height"], marker="o", lw=0.7, alpha=0.5)

plt.xlabel("age (days)")
plt.ylabel("height (cm)")

# %%
# print(Z.shape)
# sl = slice(None, None, 10)
# Z = Z[:, sl].copy()
# markerinfo = markerinfo.iloc[sl].reset_index(drop=True)
# gc.collect()
# print(Z.shape)

# %%
# --- allele frequencies, accumulated in float64 from the int8 matrix ---
CHUNK = 20000

freq = np.empty(Z.shape[1])
for s in range(0, Z.shape[1], CHUNK):
    sl = slice(s, min(s + CHUNK, Z.shape[1]))
    freq[sl] = Z[:, sl].sum(axis=0, dtype=np.float64) / (2 * Z.shape[0])

maf = np.minimum(freq, 1 - freq)
maf_threshold = 0.025
keep = maf >= maf_threshold
print(f"{keep.sum()} / {len(keep)} markers retained")

Z = Z[:, keep]   # int8 copy, ~12 GB
markerinfo = markerinfo.loc[keep].reset_index(drop=True)
freq = freq[keep]
maf = maf[keep]
gc.collect()

m = Z.shape[1]
var_A = 2 * np.mean(freq * (1 - freq))

# --- kinship without ever materialising the centred matrix -------------------
# With Zc = Z - 2f (broadcast over rows), s = Z @ (2f) and c = 4 f'f:
#     Zc Zc' = ZZ' - s1' - 1s' + c 11'
# Both ZZ' and s are accumulated over column blocks, each block promoted to
# float64 on the fly. The correction is then applied on an n x n matrix.
n = Z.shape[0]
K = np.zeros((n, n))
s = np.zeros(n)

for start in range(0, m, CHUNK):
    sl = slice(start, min(start + CHUNK, m))
    Zb = Z[:, sl].astype(np.float64)            # (n, CHUNK), ~300 MB
    K += Zb @ Zb.T
    s += Zb @ (2 * freq[sl])
    del Zb

c_const = float(np.sum((2 * freq) ** 2))
K -= s[:, None] + s[None, :]
K += c_const
K /= var_A * m

# %%
eps = 0
Ksh = K + eps * np.eye(len(K))

ev = np.linalg.eigvalsh(Ksh)
cond = ev[-1] / ev[0]
print(f"eps={eps:.0e}  λmin={ev[0]:.3e}  λmax={ev[-1]:.3e}  cond={cond:.3e}  log={np.log10(cond):.1f}")

# %%
eps = 1e-6
Ksh = K + eps * np.eye(len(K))

ev = np.linalg.eigvalsh(Ksh)
cond = ev[-1] / ev[0]
print(f"eps={eps:.0e}  λmin={ev[0]:.3e}  λmax={ev[-1]:.3e}  cond={cond:.3e}  log={np.log10(cond):.1f}")

# %%
Kinv = np.linalg.inv(Ksh)
Klogdet = np.linalg.slogdet(Ksh)[1]

# %%
df["year_real"] = df["age_real"] / 365.25
df

# %%
trait = "height"
trait_legend = "height (cm)"

# %%
fixform = "1 + sex*year_real"

rands = [
    Random(
        formula = "1 + year_real",
        unit = "sample",
        left_hand = "full",
        right_hand = "str",
        matrix_index = matrix_index,
        precision = Kinv,
        logdet_K = Klogdet,
        jitter = 1e-6,
    ),
    Random(
        formula = "1 + year_real",
        unit = "sample",
        left_hand = "full",
        right_hand = "iid",
    )
]
resid = Residual(
    right_hand = "het",
    het_formula = "1 + year_real",
)

mod_rr = MixedModel.from_dataframe(
    data = df,
    fixed = fixform,
    response = trait,
    random = rands,
    residual = resid,
    device = "cuda:0"
)

# %%
mod_rr.fit() # 37 min

# %%
mod_rr.estimates

# %%
mod_rr.residual.variance

# %%
mod_rr.residual.table

# %%
mod_rr.random[0].variance

# %%
mod_rr.random[1].variance

# %%
mod_rr.random[0].table

# %%
r = mod_rr.residual.table["residual"].to_numpy()
sd = mod_rr.residual.table["SD"].to_numpy()
r_naive = (r - r.mean()) / r.std(ddof=1)
r_scaled = (r - r.mean()) / sd

fig, axes = plt.subplots(1, 2, figsize=(8,3), sharex=True, sharey=True)

for ax, data, title in [
    (axes[0], r_naive, "Naive residuals"),
    (axes[1], r_scaled, "Heteroscedasticity learnt from the data"),
]:
    stats.probplot(data, dist="norm", plot=ax)
    pts = ax.get_lines()[0]
    pts.set_markersize(3)
    pts.set_alpha(0.4)
    ax.get_lines()[1].remove()
    lim = [-4, 4]
    ax.plot(lim, lim, "r-", lw=1.2, alpha=0.7)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Theoretical quantiles")
    ax.set_ylabel("Observed quantiles")
plt.show()

# %% [markdown]
# ### Visualization

# %%
age_min, age_max = (
    df.loc[df[trait].notna(), "age"].min(),
    df.loc[df[trait].notna(), "age"].max() + 1,
)
t = np.linspace(age_min, age_max, 1000)

# %%
est = mod_rr.estimates.set_index("term")["estimate"]
b0    = est["Intercept"]
bmale = est["sex[T.male]"]
bage  = est["year_real"]
bint  = est["sex[T.male]:year_real"]

y_f = b0 + bage * t
y_m = (b0 + bmale) + (bage + bint) * t

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(t, y_f, "-", color="deeppink", lw=2, label="female")
ax.plot(t, y_m, "-", color="lightblue", lw=2, label="male")

ax.set_xlim(age_min-0.25, age_max+0.25)
ax.set_xlabel("age (years)")
ax.set_ylabel(trait_legend)
ax.legend()
plt.show()

# %%
rand_g  = mod_rr.random[0].table 
rand_pe = mod_rr.random[1].table 
est   = mod_rr.estimates.set_index("term")["estimate"]
b0    = est["Intercept"]
bmale = est["sex[T.male]"]
bage  = est["year_real"]
bint  = est["sex[T.male]:year_real"]

colors = {"female": "deeppink", "male": "tab:blue"}

all_ids = sorted(set(df["sample"]) & set(rand_g["unit"]))

y_min_global, y_max_global = df[trait].min(), df[trait].max()
y_min_global, y_max_global = df[trait].min(), df[trait].max()

def get_uu(tbl, ID):
    u0 = tbl[(tbl["unit"] == ID) & (tbl["component"] == "Intercept")]["prediction"].iloc[0]
    u1 = tbl[(tbl["unit"] == ID) & (tbl["component"] == "year_real")]["prediction"].iloc[0]
    return u0, u1

# --- sélection : 3 filles / 3 garçons ---
rng = random.Random(777)
ids_by_sex = {"female": [], "male": []}
for ID in all_ids:
    sx = df.loc[df["sample"] == ID, "sex"].iloc[0]
    ids_by_sex[sx].append(ID)
picks = {sx: rng.sample(ids_by_sex[sx], 3) for sx in ("female", "male")}

# --- plot ---
xs = np.array([age_min, age_max])
fig, axes = plt.subplots(2, 3, figsize=(8, 4), sharex=True, sharey=True)

for row, sx in enumerate(("female", "male")):
    pb0, pb1 = (b0 + bmale, bage + bint) if sx == "male" else (b0, bage)
    c = colors[sx]
    for col, ID in enumerate(picks[sx]):
        ax = axes[row, col]
        obs = df[df["sample"] == ID].sort_values("age")

        g0, g1   = get_uu(rand_g,  ID)
        pe0, pe1 = get_uu(rand_pe, ID)

        y_fixed    = pb0 + pb1 * xs
        y_fixed_pe = (pb0 + pe0)      + (pb1 + pe1)      * xs
        y_total    = (pb0 + pe0 + g0) + (pb1 + pe1 + g1) * xs

        # intérêt croissant : fixed -> +PE (pointillé) -> +genetic (clair, total)
        ax.plot(xs, y_fixed,    color=c, lw=2)
        ax.plot(xs, y_fixed_pe, color=c, lw=2, ls="--")
        ax.plot(xs, y_total,    color=c, lw=2, alpha=0.4)

        ax.scatter(obs["age"], obs[trait], facecolors="none", edgecolors=c,
                   s=40, linewidths=1.5, zorder=5)
        ax.set_title(f"{ID}\n{sx}", fontsize=9)
        ax.grid(alpha=0.3)

legend_elems = [
    Line2D([0], [0], color="black", lw=2,            label="fixed effects"),
    Line2D([0], [0], color="black", lw=2, ls="--",   label="+ permanent environment"),
    Line2D([0], [0], color="black", lw=2, alpha=0.4, label="+ genetic (total)"),
]
axes[0, 0].legend(handles=legend_elems, fontsize=7)

axes[0, 0].set_xlim(age_min - 0.25, age_max + 0.25)
axes[0, 0].set_ylim(y_min_global, y_max_global)
for ax in axes[-1, :]:
    ax.set_xlabel("age (years)")
for ax in axes[:, 0]:
    ax.set_ylabel(trait_legend)
fig.tight_layout()

# %% [markdown]
# ### Genetic parameters as f(t)

# %%
SigmaG  = np.asarray(mod_rr.random[0].variance["sigma"], dtype=float)
SigmaPE = np.asarray(mod_rr.random[1].variance["sigma"], dtype=float)

rvar = mod_rr.residual.variance
sigma_r = float(rvar["sigma"])
h_age = next(d["h"] for d in rvar["metadata"]["het"] if d["column"] == "year_real")

X = np.column_stack([np.ones_like(t), t])

cov_gg = X @ SigmaG  @ X.T
cov_pe = X @ SigmaPE @ X.T

var_g  = np.diag(cov_gg)
var_pe = np.diag(cov_pe)
var_r  = sigma_r * h_age ** t

h2     = var_g / (var_g + var_pe + var_r)

sd_g = np.sqrt(var_g)
corr_gg = cov_gg / np.outer(sd_g, sd_g)                # age * age genetic correlation

corr_min = corr_gg[0, :]        # age_min vs all
corr_max = corr_gg[:, -1]       # all vs age_max

fig, axes = plt.subplots(1, 3, figsize=(8, 3))

axes[0].plot(t, h2, color="black", lw=2)
axes[0].set_ylim(-0.05, 1.05)
axes[0].axhline(0, color="grey", lw=0.5)
axes[0].axhline(1, color="grey", lw=0.5)
axes[0].set_ylabel("heritability  $h^2$")
axes[0].set_title("Heritability")

axes[1].plot(t, corr_min, color="black", lw=2)
axes[1].set_ylim(-1.05, 1.05)
axes[1].axhline(-1, color="grey", lw=0.5)
axes[1].axhline(0, color="grey", lw=0.5)
axes[1].axhline(1, color="grey", lw=0.5)
axes[1].set_ylabel(f"genetic corr. with age {age_min:g}")
axes[1].set_title(f"$r_g$(age {age_min:g}, age)")

axes[2].plot(t, corr_max, color="black", lw=2)
axes[2].set_ylim(-1.05, 1.05)
axes[2].axhline(-1, color="grey", lw=0.5)
axes[2].axhline(0, color="grey", lw=0.5)
axes[2].axhline(1, color="grey", lw=0.5)
axes[2].set_ylabel(f"genetic corr. with age {age_max:g}")
axes[2].set_title(f"$r_g$(age, age {age_max:g})")

for ax in axes:
    ax.set_xlim(age_min - 0.25, age_max + 0.25)
    ax.set_xlabel("age (years)")

fig.tight_layout()

# %% [markdown]
# ### Cross validation

# %%
do_cv = False

if do_cv:

    rng = np.random.default_rng(42)

    # five folds
    ids = np.asarray(df["sample"].unique(), dtype=object)
    ids = rng.permutation(ids)
    folds = {i: set(f) for i, f in enumerate(np.array_split(ids, 5), start=1)}

    est_terms = None
    results = {}
    for k, test_ids in folds.items():
        d = df.copy()
        test_mask_rows = d["sample"].isin(test_ids)
        d.loc[test_mask_rows, trait] = np.nan

        mod = MixedModel.from_dataframe(
            data = d,
            fixed = fixform,
            response = trait,
            random = rands,
            residual = resid,
            device = "cuda:0",
        ).fit(verbose = False)

        # --- coefficients ---
        est = mod.estimates.set_index("term")["estimate"]
        b0, bmale, bage, bint = est["Intercept"], est["sex[T.male]"], est["year_real"], est["sex[T.male]:year_real"]

        # --- BLUP ---
        rt = mod.random[0].table
        u_int = rt[rt["component"]=="Intercept"].set_index("unit")["prediction"]
        u_slp = rt[rt["component"]=="year_real"].set_index("unit")["prediction"]

        # --- true phenotypes ---
        tst = df[df["sample"].isin(test_ids)].copy()
        male = (tst["sex"] == "male").astype(float).values
        age  = tst["year_real"].values
        y    = tst[trait].values

        yhat_fix = b0 + bmale*male + bage*age + bint*male*age
        ui = tst["sample"].map(u_int).values
        us = tst["sample"].map(u_slp).values
        yhat_int   = yhat_fix + ui
        yhat_slope = yhat_int + us*age

        ss_tot = np.sum((y - y.mean())**2)
        r2 = lambda yh: 1 - np.sum((y - yh)**2)/ss_tot
        results[k] = (r2(yhat_fix), r2(yhat_int), r2(yhat_slope))

# %%
if do_cv:
    ks = sorted(results)
    r2_fix   = np.array([results[k][0] for k in ks])
    r2_int   = np.array([results[k][1] for k in ks])
    r2_slope = np.array([results[k][2] for k in ks])

    gain_int   = np.clip(r2_int   - r2_fix, 0, None)
    gain_slope = np.clip(r2_slope - r2_int, 0, None)
    base_fix   = np.clip(r2_fix, 0, None)

    fig, ax = plt.subplots(figsize=(6,4))
    ax.bar(ks, base_fix,   color="grey",       label="fixed (sex × age)")
    ax.bar(ks, gain_int,   bottom=base_fix,            color="tab:orange", label="+ random intercept")
    ax.bar(ks, gain_slope, bottom=base_fix+gain_int,   color="tab:blue",   label="+ random slope")
    ax.set_ylim(0 , 1)
    ax.set_xlabel("fold"); ax.set_ylabel("phenotypic R² (test)")
    ax.set_xticks(ks); ax.legend(frameon=False)
    fig.tight_layout()

# %% [markdown]
# ### Single step GWAS

# %% Single-step GWAS by back-solving, chunked over markers

# --- alignment check: BLUP order must match kinship / genotype row order ---
rand_tbl = mod_rr.random[0].table
units = rand_tbl.loc[rand_tbl["component"] == "Intercept", "unit"].to_numpy()
assert np.array_equal(units, np.asarray(matrix_index)), "unit order mismatch"

p = len(matrix_index)
n = df.loc[df[trait].notna(), "sample"].nunique()
assert Kinv.shape == (p, p), "Kinv / matrix_index size mismatch"
assert Z.shape[0] == p, "Z row count does not match matrix_index"

a0 = rand_tbl.loc[rand_tbl["component"] == "Intercept", "prediction"].to_numpy(float)
a1 = rand_tbl.loc[rand_tbl["component"] == "year_real", "prediction"].to_numpy(float)
assert len(a0) == p and len(a1) == p, "BLUP length does not match matrix_index"

# --- PEV blocks for the genetic effect ---
# random[0].PEV is the (2p, 2p) prediction error variance of the genetic effect
# alone, laid out component-major: intercept block first, then slope. Reading it
# from the effect avoids slicing the full stacked PEV, whose layout also depends
# on the permanent-environment effect (n != p here: p genotyped individuals in
# the kinship, n phenotyped ones).
SigmaG = np.asarray(mod_rr.random[0].variance["sigma"], dtype=float)  # 2x2 [Intercept, age]

PEV_g = mod_rr.random[0].PEV
assert tuple(PEV_g.shape) == (2 * p, 2 * p), "unexpected genetic PEV shape"
PEV_g = PEV_g.detach().cpu().numpy()

PEV00 = PEV_g[:p, :p]
PEV11 = PEV_g[p:(2 * p), p:(2 * p)]
PEV01 = PEV_g[:p, p:(2 * p)]

# Sanity check: each diagonal block should live on the same scale as its
# variance component.
print(f"mean diag PEV00 = {np.diag(PEV00).mean():.3e}   SigmaG[0,0] = {SigmaG[0, 0]:.3e}")
print(f"mean diag PEV11 = {np.diag(PEV11).mean():.3e}   SigmaG[1,1] = {SigmaG[1, 1]:.3e}")

# Sanity check on PEV block ordering: each diagonal block should live on the
# same scale as its variance component. Orders of magnitude far apart suggest
# the blocks are interleaved by individual rather than stacked by component.
print(f"mean diag PEV00 = {np.diag(PEV00).mean():.3e}   SigmaG[0,0] = {SigmaG[0, 0]:.3e}")
print(f"mean diag PEV11 = {np.diag(PEV11).mean():.3e}   SigmaG[1,1] = {SigmaG[1, 1]:.3e}")

# --- contrasts, evaluated on the age scale actually used in the model ---
age_obs = df.loc[df["bmi"].notna(), "year_real"]
t_min, t_max = float(age_obs.min()), float(age_obs.max())

contrasts = {
    "intercept": (1.0, 0.0),
    "slope":     (0.0, 1.0),
    "t_min":     (1.0, t_min),
    "t_max":     (1.0, t_max),
}
print(f"contrast ages: t_min = {t_min:.2f}, t_max = {t_max:.2f}")

# %%
def backsolve_all(contrasts, chunk=2000, verbose=True):
    """Back-solve SNP effects for several linear contrasts in a single pass.

    For a contrast c = (c0, c1), the SNP effect and its prediction error
    variance are

        g_hat = Z' K^-1 (c0 * a0 + c1 * a1)
        var_g = sigma2_c * diag(Z' K^-1 Z) - diag(Z' K^-1 PEV_c K^-1 Z)

    Contrast-independent quantities are accumulated once per marker chunk and
    recombined afterwards, so the expensive product K^-1 Z is computed only
    once for all contrasts. Memory peak is O(n * chunk) on top of Z.

    Parameters
    ----------
    contrasts : dict mapping name -> (c0, c1)
    chunk : number of markers processed per iteration
    verbose : print progress every 20 chunks

    Returns
    -------
    dict mapping name -> (g_hat, var_g, snpe), each of shape (m,)
    """
    import time

    m = Z.shape[1]
    v0 = Kinv @ a0
    v1 = Kinv @ a1

    gh0 = np.empty(m)
    gh1 = np.empty(m)
    d1 = np.empty(m)
    q00 = np.empty(m)
    q11 = np.empty(m)
    q01 = np.empty(m)

    t0 = time.time()
    n_chunks = (m + chunk - 1) // chunk

    for i, s in enumerate(range(0, m, chunk)):
        sl = slice(s, min(s + chunk, m))
        Zc = Z[:, sl].astype(np.float64) - 2 * freq[sl]   # centred block, (n, c)
        Ac = Kinv @ Zc                                          # (n, c)

        gh0[sl] = Zc.T @ v0
        gh1[sl] = Zc.T @ v1
        d1[sl] = (Zc * Ac).sum(axis=0)
        q00[sl] = (Ac * (PEV00 @ Ac)).sum(axis=0)
        q11[sl] = (Ac * (PEV11 @ Ac)).sum(axis=0)
        q01[sl] = (Ac * (PEV01 @ Ac)).sum(axis=0)

        if verbose and (i % 20 == 0 or i == n_chunks - 1):
            el = time.time() - t0
            eta = el / (i + 1) * (n_chunks - i - 1)
            print(f"chunk {i + 1}/{n_chunks}  elapsed {el / 60:.1f} min  eta {eta / 60:.1f} min",
                  flush=True)

    out = {}
    for name, (c0, c1) in contrasts.items():
        sig2_c = (c0 * c0 * SigmaG[0, 0] + c1 * c1 * SigmaG[1, 1]
                  + 2 * c0 * c1 * SigmaG[0, 1])
        g_hat = c0 * gh0 + c1 * gh1
        diag2 = c0 * c0 * q00 + c1 * c1 * q11 + 2 * c0 * c1 * q01
        var_g = sig2_c * d1 - diag2

        n_bad = int((var_g <= 0).sum())
        if n_bad:
            print(f"{name}: {n_bad} / {len(var_g)} markers with non-positive var_g, set to NaN")
        var_g = np.where(var_g > 0, var_g, np.nan)

        out[name] = (g_hat, var_g, g_hat / np.sqrt(var_g))

    return out

results = backsolve_all(contrasts)

# %%
# --- genomic inflation factor: a null result is only publishable if calibrated ---
for name, (_, _, snpe) in results.items():
    chi2_obs = snpe[np.isfinite(snpe)] ** 2
    lam = np.median(chi2_obs) / stats.chi2.ppf(0.5, 1)
    print(f"{name:10s} lambda_GC = {lam:.3f}   ({np.isfinite(snpe).sum()} markers)")

# %%
threshold = -np.log10((5/100) / 1e6) # European cohort, Pe'er et al 2008
threshold

# %%
mi = markerinfo.copy()
mi["x"] = np.arange(len(mi))                      
chrom_ids = mi["chromosome"].unique()

colors = ["#3b82f6", "#ff650c"]
color_vec = np.array([colors[i % 2] for i in mi["chromosome"].to_numpy()])

ticks = mi.groupby("chromosome")["x"].mean()

fig, axes = plt.subplots(4, 1, figsize=(20, 15), sharex=True)
for ax, name in zip(axes, contrasts):
    _, _, snpe_c = results[name]
    logp = -(np.log(2) + norm.logsf(np.abs(snpe_c))) / np.log(10)
    ax.scatter(mi["x"], logp, s=3, c=color_vec, edgecolors="none")
    ax.set_ylabel(r"$-\log_{10}(p)$")
    ax.set_title(name, fontsize=10, loc="left")
    ax.axhline(threshold, color="red", ls="-", lw=1, label=r"$5\times10^{-8}$")

axes[-1].set_xticks(ticks)
axes[-1].set_xticklabels(chrom_ids)
axes[-1].set_xlabel("chromosome")
fig.tight_layout()

# %% [markdown]
# ## save results

# %%

# %%
OUTDIR = "alspac_results"
os.makedirs(OUTDIR, exist_ok=True)

def to_jsonable(obj):
    """Recursively convert numpy / torch objects into JSON-serialisable types.

    The variance dictionaries returned by pyreml mix plain scalars, numpy
    arrays (variance-covariance matrices) and nested lists of dicts (the
    heteroscedasticity metadata), so the conversion has to walk the whole
    structure rather than only its first level.
    """
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.generic,)):
        return obj.item()
    if hasattr(obj, "detach"):                      # torch tensor
        return obj.detach().cpu().numpy().tolist()
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict("records")
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


# --- flat GWAS table: one row per marker -------------------------------------
m_res = len(next(iter(results.values()))[0])
assert len(markerinfo) == m_res, "marker / result length mismatch"
assert len(freq) == m_res, "freq / result length mismatch"

gwas = markerinfo.copy()
gwas["freq"] = freq.astype(np.float32)
gwas["maf"] = maf.astype(np.float32)
for name, (g_hat, var_g, snpe) in results.items():
    gwas[f"{name}_g_hat"] = g_hat.astype(np.float32)
    gwas[f"{name}_var_g"] = var_g.astype(np.float32)
    gwas[f"{name}_snpe"] = snpe.astype(np.float32)

gwas.to_parquet(f"{OUTDIR}/gwas.parquet", index=False, compression="zstd")
print(f"gwas.parquet: {len(gwas)} markers, {gwas.shape[1]} columns")
del gwas
gc.collect()

# --- small tables: already pandas, dumped as-is ------------------------------
mod_rr.estimates.to_csv(f"{OUTDIR}/estimates.csv", index=False)
mod_rr.residual.table.to_csv(f"{OUTDIR}/residuals.csv", index=False)
mod_rr.random[0].table.to_csv(f"{OUTDIR}/blup_genetic.csv", index=False)
mod_rr.random[1].table.to_csv(f"{OUTDIR}/blup_pe.csv", index=False)
print("estimates / residuals / blup_genetic / blup_pe written as csv")

# --- everything that is neither m-long nor n-long ----------------------------
meta = {
    "run": {
        "date": pd.Timestamp.now().isoformat(timespec="seconds"),
        "trait": trait,
        "fixed": fixform,
        "note": ("Refitting the model requires the genotype matrix Z and the "
                 "kinship K, which are not stored here. These files allow the "
                 "figures and downstream analyses to be reproduced only."),
    },
    "design": {
        "n_individuals": int(n),
        "n_observations": int(len(mod_rr.residual.table)),
        "n_genotyped": int(p),
        "n_markers": int(m_res),
        "maf_threshold": float(maf_threshold),
        "var_A": float(var_A),
        "kinship_ridge": float(eps),
        "age_min": float(age_min),
        "age_max": float(age_max),
        "t_min": float(t_min),
        "t_max": float(t_max),
        "contrasts": {k: list(map(float, v)) for k, v in contrasts.items()},
        "threshold_log10p": float(threshold),
    },
    "random": {
        "genetic": to_jsonable(mod_rr.random[0].variance),
        "permanent_env": to_jsonable(mod_rr.random[1].variance),
    },
    "residual": to_jsonable(mod_rr.residual.variance),
}

with open(f"{OUTDIR}/variances.json", "w") as f:
    json.dump(meta, f, indent=2)
print("variances.json written")


