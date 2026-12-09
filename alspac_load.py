# %% [markdown]
# ## Reload of the ALSPAC results and regeneration of the figures

# %%
import json
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats
from scipy.stats import norm
from pathlib import Path

OUTDIR = "alspac_results"
FIGDIR = Path(OUTDIR) / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)
DPI = 300

# %%
with open(f"{OUTDIR}/variances.json") as f:
    meta = json.load(f)

design = meta["design"]
trait = meta["run"]["trait"]
trait_legend = "BMI"

estimates = pd.read_csv(f"{OUTDIR}/estimates.csv")
residuals = pd.read_csv(f"{OUTDIR}/residuals.csv")
blup_g = pd.read_csv(f"{OUTDIR}/blup_genetic.csv", dtype={"unit": str})
blup_pe = pd.read_csv(f"{OUTDIR}/blup_pe.csv", dtype={"unit": str})

# Variance components. The genetic and permanent-environment sigmas are the
# 2x2 covariance matrices of (intercept, slope); the residual one is a scalar
# multiplied by an age-dependent factor h ** t.
SigmaG = np.asarray(meta["random"]["genetic"]["sigma"], dtype=float)
SigmaPE = np.asarray(meta["random"]["permanent_env"]["sigma"], dtype=float)
sigma_r = float(meta["residual"]["sigma"])
h_age = next(
    d["h"] for d in meta["residual"]["metadata"]["het"] if d["column"] == "year_real"
)

est = estimates.set_index("term")["estimate"]
b0 = est["Intercept"]
bmale = est["sex[T.male]"]
bage = est["year_real"]
bint = est["sex[T.male]:year_real"]

age_min, age_max = design["age_min"], design["age_max"]
t = np.linspace(age_min, age_max, 1000)

# %%
# Phenotypes are not part of the dump: rebuild them exactly as in the analysis
# script. Only the phenotype table is needed here, not the genotypes.
from alspac_prepare import get_pheno

df = get_pheno()

mask = df["age"].isin([8, 11]) & df["height"].notna() & df["height"].ne(0)
df.loc[mask, "bmi"] = df.loc[mask, "weight"] / (df.loc[mask, "height"] / 100) ** 2
df["year_real"] = df["age_real"] / 365.25
df["sample"] = df["sample"].astype(str)


# %%
ids = df["sample"].dropna().unique()[:60]
for sid in ids:
    sub = df[(df["sample"] == sid) & df["bmi"].notna()]
    if len(sub) > 1:
        plt.plot(sub["age_real"], sub["bmi"], marker="o", lw=0.7, alpha=0.5)

plt.xlabel("age (days)")
plt.ylabel("BMI")
plt.gcf().savefig(FIGDIR / "raw_trajectories.png", dpi=DPI, bbox_inches="tight")

# %%
# --- 1. residual normality -------------------------------------------------

r = residuals["residual"].to_numpy()
sd = residuals["SD"].to_numpy()
r_scaled = (r - r.mean()) / sd

fig, ax = plt.subplots(figsize=(5,4))

(osm, osr), _ = stats.probplot(r_scaled, dist="norm", plot=ax)
pts = ax.get_lines()[0]
pts.set_markersize(3)
pts.set_alpha(0.4)
ax.get_lines()[1].remove()

lo = min(osm.min(), osr.min())
hi = max(osm.max(), osr.max())
pad = 0.03 * (hi - lo)
lim = (lo - pad, hi + pad)

ax.plot(lim, lim, "r-", lw=1.2, alpha=0.7)
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_aspect("equal")
ax.set_title("Heteroscedasticity learnt from the data", fontsize=10)
ax.set_xlabel("Theoretical quantiles")
ax.set_ylabel("Observed quantiles")

fig.tight_layout()
fig.savefig(FIGDIR / "residual_qqplot.png", dpi=DPI, bbox_inches="tight")
plt.show()
# %%
# --- 2. genetic parameters as f(t) -----------------------------------------
X = np.column_stack([np.ones_like(t), t])

cov_gg = X @ SigmaG @ X.T
cov_pe = X @ SigmaPE @ X.T

var_g = np.diag(cov_gg)
var_pe = np.diag(cov_pe)
var_r = sigma_r * h_age ** t

h2 = var_g / (var_g + var_pe + var_r)

sd_g = np.sqrt(var_g)
corr_gg = cov_gg / np.outer(sd_g, sd_g)   # age * age genetic correlation
corr_min = corr_gg[0, :]
corr_max = corr_gg[:, -1]

fig, axes = plt.subplots(1, 3, figsize=(8, 3))

axes[0].plot(t, h2, color="black", lw=2)
axes[0].set_ylim(-0.05, 1.05)
axes[0].axhline(0, color="grey", lw=0.5)
axes[0].axhline(1, color="grey", lw=0.5)
axes[0].set_ylabel("heritability  $h^2$")
axes[0].set_title("Heritability")

for ax, corr, ref in [
    (axes[1], corr_min, age_min),
    (axes[2], corr_max, age_max),
]:
    ax.plot(t, corr, color="black", lw=2)
    ax.set_ylim(-1.05, 1.05)
    for y in (-1, 0, 1):
        ax.axhline(y, color="grey", lw=0.5)
    ax.set_ylabel(f"genetic corr. with age {ref:g}")
    ax.set_title(f"$r_g$(age {ref:g}, age)")

for ax in axes:
    ax.set_xlim(age_min - 0.25, age_max + 0.25)
    ax.set_xlabel("age (years)")

fig.tight_layout()
fig.savefig(FIGDIR / "genetic_parameters.png", dpi=DPI, bbox_inches="tight")

# %%
# --- 3. six random individuals ---------------------------------------------
colors = {"female": "deeppink", "male": "tab:blue"}
all_ids = sorted(set(df["sample"]) & set(blup_g["unit"]))
y_min_global, y_max_global = df[trait].min(), df[trait].max()


def get_uu(tbl, unit_id):
    """Return the (intercept, slope) prediction of one unit in a BLUP table."""
    sub = tbl[tbl["unit"] == unit_id]
    u0 = sub.loc[sub["component"] == "Intercept", "prediction"].iloc[0]
    u1 = sub.loc[sub["component"] == "year_real", "prediction"].iloc[0]
    return u0, u1


rng = random.Random(10)
ids_by_sex = {"female": [], "male": []}
for unit_id in all_ids:
    sx = df.loc[df["sample"] == unit_id, "sex"].iloc[0]
    ids_by_sex[sx].append(unit_id)
picks = {sx: rng.sample(ids_by_sex[sx], 3) for sx in ("female", "male")}

xs = np.array([age_min, age_max])
fig = plt.figure(figsize=(9.5, 4))
gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.7])

axes = np.empty((2, 3), dtype=object)
base = None
for row in range(2):
    for col in range(3):
        ax = fig.add_subplot(gs[row, col], sharex=base, sharey=base)
        base = base if base is not None else ax
        axes[row, col] = ax

leg_ax = fig.add_subplot(gs[:, 3])
leg_ax.set_axis_off()

xs = np.array([age_min, age_max])

for row, sx in enumerate(("female", "male")):
    pb0, pb1 = (b0 + bmale, bage + bint) if sx == "male" else (b0, bage)
    c = colors[sx]
    for col, unit_id in enumerate(picks[sx]):
        ax = axes[row, col]
        obs = df[df["sample"] == unit_id].sort_values("age")

        g0, g1 = get_uu(blup_g, unit_id)
        pe0, pe1 = get_uu(blup_pe, unit_id)

        y_fixed = pb0 + pb1 * xs
        y_fixed_pe = (pb0 + pe0) + (pb1 + pe1) * xs
        y_total = (pb0 + pe0 + g0) + (pb1 + pe1 + g1) * xs

        ax.plot(xs, y_fixed, color=c, lw=2)
        ax.plot(xs, y_fixed_pe, color=c, lw=2, ls="--")
        ax.plot(xs, y_total, color=c, lw=2, alpha=0.4)

        ax.scatter(obs["age"], obs[trait], facecolors="none", edgecolors=c,
                   s=40, linewidths=1.5, zorder=5)
        ax.set_title(f"{unit_id}\n{sx}", fontsize=9)
        ax.grid(alpha=0.3)
        if row == 0:
            ax.tick_params(labelbottom=False)
        if col > 0:
            ax.tick_params(labelleft=False)

legend_elems = [
    Line2D([0], [0], color="black", lw=2, label="fixed effects"),
    Line2D([0], [0], color="black", lw=2, ls="--", label="+ permanent environment"),
    Line2D([0], [0], color="black", lw=2, alpha=0.4, label="+ genetic (total)"),
    Line2D([0], [0], marker="o", color="none", markerfacecolor="none",
           markeredgecolor="black", markersize=7, label="observed"),
]
leg_ax.legend(handles=legend_elems, loc="center left", fontsize=8, frameon=False)

axes[0, 0].set_xlim(age_min - 0.25, age_max + 0.25)
axes[0, 0].set_ylim(y_min_global, y_max_global)
for ax in axes[-1, :]:
    ax.set_xlabel("age (years)")
for ax in axes[:, 0]:
    ax.set_ylabel(trait_legend)
fig.tight_layout()
fig.savefig(FIGDIR / "individual_curves.png", dpi=DPI, bbox_inches="tight")

# %%
# --- 4. one Manhattan plot per contrast ------------------------------------
gwas = pd.read_parquet(f"{OUTDIR}/gwas.parquet")
gwas["x"] = np.arange(len(gwas))

chrom_ids = gwas["chromosome"].unique()
palette = ["#3b82f6", "#ff650c"]
color_vec = np.array([palette[i % 2] for i in gwas["chromosome"].to_numpy()])
ticks = gwas.groupby("chromosome")["x"].mean()

threshold = design["threshold_log10p"]

contrast_names = list(design["contrasts"])

figs = {}
for name in contrast_names:
    snpe = gwas[f"{name}_snpe"].to_numpy(float)
    logp = -(np.log(2) + norm.logsf(np.abs(snpe))) / np.log(10)

    fig, ax = plt.subplots(figsize=(20, 4))
    ax.scatter(gwas["x"], logp, s=3, c=color_vec, edgecolors="none")
    ax.axhline(threshold, color="red", ls="-", lw=1, label=r"$5\times10^{-8}$")
    ax.set_ylabel(r"$-\log_{10}(p)$")
    ax.set_xticks(ticks)
    ax.set_xticklabels(chrom_ids)
    ax.set_xlabel("chromosome")
    fig.tight_layout()
    figs[name] = fig
    fig.savefig(FIGDIR / f"manhattan_{name}.png", dpi=DPI, bbox_inches="tight")

# %%

def cov2cor(cov):
    std = np.sqrt(np.diag(cov))
    print(cov / np.outer(std, std))

SigmaG  = np.asarray(meta["random"]["genetic"]["sigma"], dtype=float)
SigmaPE = np.asarray(meta["random"]["permanent_env"]["sigma"], dtype=float)

cov2cor(SigmaG)
cov2cor(SigmaPE)
# %%
