# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import torch
from pyreml import Random, Residual, MixedModel

df = pd.concat([pd.read_csv("bench_spatial/bench_spatial_pyreml.csv"), pd.read_csv("bench_spatial/bench_spatial_spamm.csv")], ignore_index=True)
df = df[df["trait"] != "Diameter"]

DEVICE_RENAME = {
    "NVIDIA RTX 2000 Ada Generation Laptop GPU": "NVIDIA RTX 2000",
    "NVIDIA A100 80GB PCIe": "NVIDIA A100",
}
df["device"] = df["device"].replace(DEVICE_RENAME)

df["combo"] = df["solver"] + " - " + df["device"]
combo_of = df.drop_duplicates("solver").set_index("solver")["combo"].to_dict()

wide = df.pivot(index="trait", columns="solver",
                values=["rho", "var_spatial", "var_resid", "time"])

traits = list(wide.index)
cmap = plt.cm.tab10
color_of = {t: cmap(i % 10) for i, t in enumerate(traits)}

REF, TEST = "spaMM", "pyreml"

# %%
ftsize = 14

quantities = ["rho", "var_spatial", "var_resid"]
titles = {"rho": "(a)", "var_spatial": "(b)", "var_resid": "(c)"}

fig = plt.figure(figsize=(15, 9))
# rows: scatters (taller) then time; 4 cols -> 3 scatters + 1 legend
gs = fig.add_gridspec(
    2, 4, height_ratios=[0.75, 1],
    width_ratios=[1, 1, 1, 0.5],
    hspace=0.3, wspace=0.35
)

# --- top row: a, b, c scatters + d legend ---
scatter_axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
ax_leg = fig.add_subplot(gs[0, 3])
ax_leg.axis("off")

for ax, q in zip(scatter_axes, quantities):
    x = wide[q][REF].to_numpy()
    y = wide[q][TEST].to_numpy()

    for t in traits:
        ax.scatter(
            wide.loc[t, (q, REF)],
            wide.loc[t, (q, TEST)],
            color=color_of[t], s=120, alpha=0.85, zorder=3,
        )

    lo = min(x.min(), y.min())
    hi = max(x.max(), y.max(), 10)
    lims = (lo / 1.6, hi * 1.6)

    ax.plot(lims, lims, ls="--", color="gray", lw=1.2, zorder=1)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(titles[q], fontsize=ftsize)
    ax.set_xlabel(REF, fontsize=ftsize)
    ax.set_ylabel(TEST, fontsize=ftsize)
    ax.tick_params(axis="both", labelsize=ftsize)

# shared trait legend (d), smaller
trait_handles = [
    Line2D([0], [0], marker="o", linestyle="", color=color_of[t], label=t)
    for t in traits
]
ax_leg.legend(
    handles=trait_handles,
    loc="center",
    frameon=True,
    fontsize=ftsize,
)

# --- bottom row: e, time across full width ---
ax_time = fig.add_subplot(gs[1, :])

xpos = np.arange(len(traits))
width = 0.38
t_ref = wide["time"][REF].to_numpy()
t_test = wide["time"][TEST].to_numpy()

ax_time.bar(xpos - width / 2, t_ref,  width, label=combo_of[REF],  color="lightgray", edgecolor="black")
ax_time.bar(xpos + width / 2, t_test, width, label=combo_of[TEST], color=cmap(0),     edgecolor="black")

ax_time.set_xticks(xpos)
ax_time.set_xticklabels(traits, fontsize=ftsize)
plt.setp(ax_time.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
ax_time.set_ylabel("time (s)", fontsize=ftsize)
ax_time.tick_params(axis="y", labelsize=ftsize)
ax_time.legend(fontsize=ftsize, frameon=True)
ax_time.set_title("(d)", fontsize=ftsize)

fig.savefig("bench_spatial.png", dpi=300, bbox_inches="tight")
plt.show()
# %%

# %%
TRAIT = "Diameter"

# %% latex
bench = pd.concat([pd.read_csv("bench_spatial/bench_spatial_pyreml.csv"), pd.read_csv("bench_spatial/bench_spatial_spamm.csv")], ignore_index=True)
cand = bench[bench["trait"] == TRAIT].set_index("solver")[
    ["rho", "var_spatial", "var_resid"]
]

df = pd.read_csv(f"bench_spatial/data_{TRAIT}.csv")

def reml_at(rho, var_spatial, var_resid):
    """Load the parameters into a MixedModel and read -2logL_REML. No fitting."""
    mod = MixedModel.from_dataframe(
        response = TRAIT,
        data     = df,
        random   = Random(
            right_hand = "eucl",
            unit       = ["latitude", "longitude"],
            init       = float(var_spatial),
        ),
        residual = Residual(left_hand="iid", init=float(var_resid)),
        device   = "cpu",
    )
    mod.migrate(torch.double)

    with torch.no_grad():
        mod.random[0].log_rho.copy_(
            torch.as_tensor(np.log(float(rho)), dtype=torch.double)
        )

    mod.HMME()   # BLUE(beta) given these variances

    with torch.no_grad():
        return float(mod.REML_loss())

# %% latex
res = cand.copy()
res["REML_loss"] = [
    reml_at(p["rho"], p["var_spatial"], p["var_resid"])
    for _, p in cand.iterrows()
]

print(res.to_string())

# %% latex
tab = res.reset_index()[
    ["solver", "rho", "var_spatial", "var_resid", "REML_loss"]
].rename(columns={
    "solver":      "Solver",
    "rho":         r"$\rho$",
    "var_spatial": r"$\sigma^2_{\mathrm{spatial}}$",
    "var_resid":   r"$\sigma^2_{\mathrm{residual}}$",
    "REML_loss":   r"$-2\ell_{\text{REML}}$",
})

latex = tab.to_latex(
    index=False,
    escape=False,
    formatters={
        r"$\rho$":                          lambda v: f"{v:.4g}",
        r"$\sigma^2_{\mathrm{spatial}}$":   lambda v: f"{v:.4g}",
        r"$\sigma^2_{\mathrm{residual}}$":  lambda v: f"{v:.4g}",
        r"$-2\log L_{\mathrm{REML}}$":      lambda v: f"{v:.4f}",
    },
    column_format="lrrrr",
    caption=(
        f"{TRAIT}: the two solutions lie on a flat ridge of the restricted likelihood. The REML likelihood was measured using \\pyreml in both case."
    ),
    label=f"tab:degeneracy_{TRAIT.lower()}",
)

print(latex)