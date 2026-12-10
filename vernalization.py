# %% packages
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from meiosim import Arabidopsis
from pyreml import MixedModel, Random, Residual, A_genomic
import time
from scipy import stats

WEEKS = [0, 2, 4, 8]
FT_COLS = [f"FT_{w}W" for w in WEEKS]

# %% data: genotyped accessions with at least one vernalization measurement
pop = Arabidopsis(0, seed=42)

ok = pop.phenotypes[FT_COLS].notna().any(axis=1)
keep = pop.metadata["individual"].isin(pop.phenotypes.loc[ok, "individual"])
pop.subset(np.where(keep.to_numpy())[0].tolist())

# drop clones and quasi-clones
Z = pop.genotypes
C = (Z @ Z.T) / Z.shape[1]
pop.subset(np.where(~(np.triu(C, 1) >= 0.90).any(axis=0))[0].tolist())
print(f"{pop.genotypes.shape[0]} accessions retained")

# wide -> long, one row per accession x dose
df = pop.phenotypes.melt(
    id_vars="individual", value_vars=FT_COLS, var_name="dose", value_name="FT"
).dropna(subset=["FT"])
df["weeks"] = df["dose"].str.extract(r"FT_(\d+)W").astype(float)
print(df.groupby("weeks")["FT"].agg(["count", "mean", "max"]))

# %% kinship
K = A_genomic(pop.genotypes - 1, min_MAF=0.05, max_missing=0.1, shrink=True).numpy()
Kinv = np.linalg.inv(K)
Klogdet = np.linalg.slogdet(K)[1]


# %% raw data
fig, ax = plt.subplots(figsize=(4, 4))
for _, sub in df.groupby("individual"):
    sub = sub.sort_values("weeks")
    ax.plot(sub["weeks"], sub["FT"], marker="o", ms=3, lw=0.6, alpha=0.25, color="tab:green")
ax.set_xticks(WEEKS)
ax.set_xlabel("vernalization (weeks)")
ax.set_ylabel("flowering time (days)")
ax.set_title("Observed")
fig.tight_layout()

# %% random regression on the vernalization dose

t0 = time.time()
mod0 = MixedModel.from_dataframe(
    data     = df,
    response = "FT",
    fixed    = "1 + weeks",
    random   = Random(
        formula      = "1 + weeks",
        unit         = "individual",
        left_hand    = "full",
        right_hand   = "str",
        precision    = Kinv,
        logdet_K     = Klogdet,
        matrix_index = pop.metadata["individual"].astype(str).tolist(),
    ),
    residual = Residual(),
    device = "cuda",
).fit(verbose = False)

t1 = time.time()
mod1 = MixedModel.from_dataframe(
    data     = df,
    response = "FT",
    fixed    = "1 + weeks",
    random   = Random(
        formula      = "1 + weeks",
        unit         = "individual",
        left_hand    = "full",
        right_hand   = "str",
        precision    = Kinv,
        logdet_K     = Klogdet,
        matrix_index = pop.metadata["individual"].astype(str).tolist(),
    ),
    residual = Residual(
        right_hand  = "het",
        het_formula = "1 + weeks",
    ),
    device = "cuda",
).fit(verbose = False)
t2 = time.time()

mod2 = MixedModel.from_dataframe(
    data     = df,
    response = "FT",
    fixed    = "1 + weeks",
    random   = Random(
        formula      = "1 + weeks",
        unit         = "individual",
        left_hand    = "full",
        right_hand   = "str",
        precision    = Kinv,
        logdet_K     = Klogdet,
        matrix_index = pop.metadata["individual"].astype(str).tolist(),
    ),
    residual = Residual(
        right_hand  = "het",
        het_formula = "C(weeks)",
    ),
    device = "cuda",
).fit(verbose = False)
t3 = time.time()

print(t1 - t0)
print(mod0.AIC)


print(t2 - t1)
print(mod1.AIC)


print(t3 - t2)
print(mod2.AIC)

# %%
lat = pop.metadata.set_index("individual")["latitude"]
model = mod2
model.log()

# %%
est = model.estimates.set_index("term")["estimate"]
b0, b1 = est["Intercept"], est["weeks"]

tbl = model.random[0].table
u0 = tbl[tbl["component"] == "Intercept"].set_index("unit")["prediction"]
u1 = tbl[tbl["component"] == "weeks"].set_index("unit")["prediction"]

t = np.linspace(0, 8, 200)

# Symmetric normalisation around the panel median, so the neutral grey of the
# diverging map sits at a meaningful reference rather than at an arbitrary zero
centre = float(lat.median())
half = float(np.abs(lat - centre).quantile(0.95))
norm = mpl.colors.TwoSlopeNorm(vmin=centre - half, vcenter=centre, vmax=centre + half)
cmap = mpl.cm.coolwarm_r

fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")

# Sort by |latitude - centre| so the extreme accessions are drawn on top
order = (lat.loc[list(u0.index)] - centre).abs().sort_values().index

for ID in order:
    if np.isnan(lat.get(ID, np.nan)):
        continue
    ax.plot(
        t,
        (b0 + u0[ID]) + (b1 + u1[ID]) * t,
        lw=0.8,
        alpha=0.6,
        color=cmap(norm(lat[ID]))
    )

# ax.plot(t, b0 + b1 * t, lw=2.5, color="black")

ax.set_xticks(WEEKS)
ax.set_xlabel("vernalization (weeks)")
ax.set_ylabel("flowering time (days)")

# Colorbar below the plot

fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label="latitude (°N)")

plt.savefig("vernalization.png", dpi=300)
plt.show()

# %% residuals
r = model.residual.table["residual"].to_numpy()
sd = model.residual.table["SD"].to_numpy()
r_scaled = (r - r.mean()) / sd

fig, ax = plt.subplots(figsize=(6,6))
stats.probplot(r_scaled, dist="norm", plot=ax)
pts = ax.get_lines()[0]
pts.set_markersize(3)
pts.set_alpha(0.4)
ax.get_lines()[1].remove()
lim = [-4, 4]
ax.plot(lim, lim, "r-", lw=1.2, alpha=0.7)
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_xlabel("Theoretical quantiles")
ax.set_ylabel("Observed quantiles")
plt.show()


# %%
