# %%
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

df = pd.concat([pd.read_csv("bench_GBLUP_A100.csv"), pd.read_csv("bench_GBLUP_L40S.csv")], ignore_index=True)
df = df[df["size"] <= 15_000]

DEVICE_RENAME = {
    "NVIDIA RTX 2000 Ada Generation Laptop GPU": "RTX 2000",
    "NVIDIA L40S": "L40S",
    "NVIDIA A100 80GB PCIe": "A100",
}

df["device"] = df["device"].replace(DEVICE_RENAME)

# Identifiant utilisé pour les couleurs et la légende
df["combo"] = df["solver"] + " - " + df["method"] + " - " + df["device"]

# ------------------------------------------------------------------
# Palette fixe
# ------------------------------------------------------------------
# Les clés doivent correspondre exactement aux valeurs de df["combo"].
#
# Wombat AI :
#   - ai : rouge foncé
#   - em : rouge-orangé
#   - px : orange
#
# PyREML :
#   - double : teinte foncée
#   - mixed  : teinte claire
# ------------------------------------------------------------------

COLOR_OF = {
    # Wombat
    "WOMBAT - ai - CPU (64)": "#A50044",
    "WOMBAT - em - CPU (64)": "#DD3497",
    "WOMBAT - pxai - CPU (64)": "#FA9FB5",

    # PyREML — A100
    "pyreml - double - A100": "#2166AC",
    "pyreml - mixed - A100": "#67A9CF",

    # PyREML — L40S
    "pyreml - double - L40S": "#1B7837",
    "pyreml - mixed - L40S": "#7FBF7B",

    # PyREML — CPU
    "pyreml - double - CPU (64)": "#6B3E26",
    "pyreml - mixed - CPU (64)":  "#B07D62",
}

combos = sorted(df["combo"].unique())
sizes = sorted(df["size"].unique())

# Vérification explicite des clés manquantes
missing_colors = sorted(set(combos) - set(COLOR_OF))

if missing_colors:
    raise ValueError(
        "Certaines combinaisons n'ont pas de couleur définie dans COLOR_OF :\n"
        + "\n".join(f"  - {combo}" for combo in missing_colors)
    )

# %%
ftsize = 10

fig1, ax = plt.subplots(
    figsize=(5, 5),
    layout="constrained",
)

for combo, g in df.groupby("combo", sort=False):
    g = g.sort_values("size")

    ax.plot(
        g["size"],
        g["time"],
        marker="o",
        markersize=5,
        linewidth=1.8,
        color=COLOR_OF[combo],
        label=combo,
        alpha=0.85,
    )

ax.set_xlabel("Size", fontsize=ftsize)
ax.set_ylabel("Time (s)", fontsize=ftsize)

ax.set_xticks(sizes)
ax.set_xlim(0, 16_000)

ax.tick_params(
    axis="both",
    labelsize=ftsize,
)

plt.setp(
    ax.get_xticklabels(),
    rotation=45,
    ha="right",
    rotation_mode="anchor",
)

ax.grid(
    axis="both",
    linestyle=":",
    linewidth=0.7,
    alpha=0.4,
)

ax.legend(
    loc="upper left",
    frameon=True,
    fontsize=ftsize,
    labelspacing=0.25,
)

fig1.savefig(
    "bench_time.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()

# %%
ftsize = 20

fig2, ax_left = plt.subplots(
    figsize=(16, 8),
    layout="constrained",
)

ax_right = ax_left.twinx()

# Décalage horizontal distinct pour chaque combinaison
n_combo = len(combos)

step = min(np.diff(sizes)) if len(sizes) > 1 else 1
jitter_span = 0.25 * step

offsets = {
    combo: (
        (i - (n_combo - 1) / 2)
        / max(n_combo - 1, 1)
        * jitter_span
    )
    for i, combo in enumerate(combos)
}

for combo, g in df.groupby("combo", sort=False):
    g = g.sort_values("size")

    color = COLOR_OF[combo]
    x = g["size"].to_numpy() + offsets[combo]

    ax_left.scatter(
        x,
        g["Sa"],
        color=color,
        marker="o",
        s=70,
        alpha=0.8,
        edgecolors="white",
        linewidths=0.6,
        zorder=3,
    )

    ax_left.scatter(
        x,
        g["Sr"],
        color=color,
        marker="^",
        s=75,
        alpha=0.8,
        edgecolors="white",
        linewidths=0.6,
        zorder=3,
    )

    ax_right.scatter(
        x,
        g["accuracy"],
        color=color,
        marker="x",
        s=75,
        alpha=0.9,
        linewidths=1.8,
        zorder=4,
    )

ax_left.set_xlabel("Size", fontsize=ftsize)
ax_left.set_ylabel("Variance", fontsize=ftsize)
ax_right.set_ylabel("Accuracy", fontsize=ftsize)

ax_right.set_ylim(0, 1)

ax_left.set_xticks(sizes)

ax_left.tick_params(
    axis="both",
    labelsize=ftsize,
)

ax_right.tick_params(
    axis="y",
    labelsize=ftsize,
)

plt.setp(
    ax_left.get_xticklabels(),
    rotation=45,
    ha="right",
    rotation_mode="anchor",
)

ax_left.grid(
    axis="both",
    linestyle=":",
    linewidth=0.8,
    alpha=0.4,
)

# ------------------------------------------------------------------
# Légende structurée
# ------------------------------------------------------------------

blank = Line2D(
    [0],
    [0],
    linestyle="",
    marker="",
)

handles = []
labels = []

handles.append(blank)
labels.append(r"$\bf{Configuration}$")

for combo in combos:
    handles.append(
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=9,
            markerfacecolor=COLOR_OF[combo],
            markeredgecolor=COLOR_OF[combo],
        )
    )
    labels.append(combo)

handles.append(blank)
labels.append(r"$\bf{Quantity}$")

quantity_styles = [
    ("o", "Genetic variance"),
    ("^", "Residual variance"),
    ("x", "Accuracy"),
]

for marker, label in quantity_styles:
    handles.append(
        Line2D(
            [0],
            [0],
            marker=marker,
            linestyle="",
            color="gray",
            markersize=9,
            markeredgewidth=1.5,
        )
    )
    labels.append(label)

ax_left.legend(
    handles,
    labels,
    loc="center left",
    bbox_to_anchor=(1.12, 0.5),
    frameon=True,
    fontsize=ftsize,
    handletextpad=0.6,
    labelspacing=0.5,
)

fig2.savefig(
    "bench_variance.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()