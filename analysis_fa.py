# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------

INPUT_FILES = ["bench_fa_A100.csv", "bench_fa_L40S.csv"]
DASHBOARD_FILE = "barplot_loadings.png"

DEVICE_RENAME = {
    "NVIDIA RTX 2000 Ada Generation Laptop GPU": "NVIDIA RTX 2000",
    "NVIDIA A100 80GB PCIe": "NVIDIA A100",
}

# Dashboard legend only. Insertion order drives the plotting order, so no
# Categorical / sort is needed downstream.
MODEL_LABELS = {
    ("WOMBAT", "pxai"): "Wombat - 64 CPU",
    ("pyreml", "double"): "pyreml - converged - A100",
    ("pyreml", "leveled: 0.064446"): "pyreml - 35 steps - A100",
}

ANCHOR_TRAIT = "DTF1"

# Colour recall of the reference figure. The non-converged run reuses the
# converged colour with a white hatch, so the pair reads as one solver.
MODEL_STYLES = {
    "Wombat - 64 CPU": {
        "color": "#E8701A",
        "hatch": None,
        "edgecolor": "black",
    },
    "pyreml - converged - A100": {
        "color": "#1B4F9C",
        "hatch": None,
        "edgecolor": "black",
    },
    "pyreml - 35 steps - A100": {
        "color": "#5B9BD5",
        "hatch": None,
        "edgecolor": "black",
    },
}

def parse_vector(x):
    return np.array([float(v) for v in x.split(",")], dtype=float)


def parse_traits(x):
    return [t.strip() for t in x.split(",")]


def model_label(row):
    """Return the dashboard legend label of a benchmark row.

    Raises on unknown combinations: a silent fallback would produce a plot
    with a wrong or empty legend entry.
    """
    key = (row["solver"], row["method"])

    if key not in MODEL_LABELS:
        raise KeyError(
            f"unknown (solver, method) combination: {key}. "
            f"Known: {sorted(MODEL_LABELS)}"
        )

    return MODEL_LABELS[key]


# ------------------------------------------------------------------
# Load
# ------------------------------------------------------------------

df = pd.concat([pd.read_csv(f) for f in INPUT_FILES], ignore_index=True)

required_columns = {
    "traits", "solver", "method", "device",
    "Q1", "Q2", "l1", "l2", "psi", "time",
}

missing_columns = required_columns.difference(df.columns)

if missing_columns:
    raise ValueError(
        f"{INPUT_FILES}: missing columns: {sorted(missing_columns)}"
    )


# ------------------------------------------------------------------
# Correlation circles: one per solver * method * device
# ------------------------------------------------------------------
ftsize = 10

for _, row in df.iterrows():
    traits = parse_traits(row["traits"])

    Q = np.column_stack([parse_vector(row["Q1"]), parse_vector(row["Q2"])])
    psi = parse_vector(row["psi"])

    eigenvalues = np.array([float(row["l1"]), float(row["l2"])], dtype=float)

    gamma = Q * np.sqrt(eigenvalues)
    covariance = gamma @ gamma.T + np.diag(psi)

    variances = np.diag(covariance)
    coordinates = np.diag(1.0 / np.sqrt(variances)) @ gamma

    total_variance = np.trace(covariance)
    explained = eigenvalues / total_variance

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")

    ax.add_patch(
        plt.Circle((0, 0), 1, fill=False, color="grey", linewidth=0.8)
    )

    ax.axhline(0, color="grey", linewidth=0.5)
    ax.axvline(0, color="grey", linewidth=0.5)

    for i, trait in enumerate(traits):
        x = coordinates[i, 0]
        y = coordinates[i, 1]

        ax.annotate(
            "",
            xy=(x, y),
            xytext=(0, 0),
            arrowprops={
                "arrowstyle": "->",
                "color": "grey",
                "linewidth": 1.0,
            },
        )

        ax.text(
            x * 1.05,
            y * 1.05,
            trait,
            fontsize=ftsize,
            color="black",
            ha="center",
            va="center",
        )

    axis_1_label = f"Axis 1 ({100 * explained[0]:.1f}%)"
    axis_2_label = f"Axis 2 ({100 * explained[1]:.1f}%)"

    pc_lim = 1.1
    ax.set_xlim(-pc_lim, pc_lim)
    ax.set_ylim(-pc_lim, pc_lim)
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel(axis_1_label, fontsize=ftsize)
    ax.set_ylabel(axis_2_label, fontsize=ftsize)

    ax.tick_params(axis="both", labelsize=ftsize)

    # The combination is identifiable by the file name,
    # so no title or colour code is needed.
    fig.tight_layout()

    device_label = DEVICE_RENAME.get(row["device"], row["device"])
    device_slug = device_label.replace(" ", "_")

    output_file = (
        f"circle_{row['solver']}_{row['method']}_{device_slug}.png"
    )

    fig.savefig(output_file, dpi=200)
    plt.close(fig)

    print(f"Created: {output_file}")


# ------------------------------------------------------------------
# Dashboard
# ------------------------------------------------------------------
ftsize = 10
records = []

for _, row in df.iterrows():
    traits = parse_traits(row["traits"])

    Q = np.column_stack([parse_vector(row["Q1"]), parse_vector(row["Q2"])])
    psi = parse_vector(row["psi"])

    eigenvalues = np.array([float(row["l1"]), float(row["l2"])])

    gamma = Q * np.sqrt(eigenvalues)

    # Sign anchoring: a factor is only defined up to a global sign,
    # so we force DTF1 to load positively on both axes.
    anchor = traits.index(ANCHOR_TRAIT)
    gamma = gamma * np.sign(gamma[anchor, :])

    covariance = gamma @ gamma.T + np.diag(psi)

    loadings = gamma / np.sqrt(np.diag(covariance))[:, None]

    # Specific variance as a share of the trait's own genetic variance: the
    # part the common factors leave unexplained. It completes panels (a) and
    # (b) exactly, since the squared loadings of one trait plus its specific
    # share sum to one.
    specific = psi / np.diag(covariance)

    # Lambdas expressed as a share of total variance.
    explained = eigenvalues / np.trace(covariance)

    group = model_label(row)

    for i, trait in enumerate(traits):
        records.append({
            "trait": trait,
            "solver": row["solver"],
            "method": row["method"],
            "device": row["device"],
            "group": group,
            "axis_1": loadings[i, 0],
            "axis_2": loadings[i, 1],
            "specific": specific[i],
            "lambda_1": explained[0],
            "lambda_2": explained[1],
            "time": float(row["time"]),
        })

data = pd.DataFrame(records)

traits = list(dict.fromkeys(data["trait"]))

# Plotting order follows MODEL_LABELS, restricted to what is actually present.
labels_present = set(data["group"])
groups = [g for g in MODEL_LABELS.values() if g in labels_present]

# One row per group for the scalar panels.
scalars = (
    data.drop_duplicates("group")
    .set_index("group")
    .loc[groups, ["lambda_1", "lambda_2", "time"]]
)

styles = [MODEL_STYLES[group] for group in groups]

x = np.arange(len(traits))
width = 0.8 / len(groups)

fig = plt.figure(figsize=(8, 10))
grid = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.35)

ax_axis_1 = fig.add_subplot(grid[0, :])
ax_axis_2 = fig.add_subplot(grid[1, :], sharex=ax_axis_1)
ax_specific = fig.add_subplot(grid[2, :], sharex=ax_axis_1)
ax_lambda = fig.add_subplot(grid[3, 0:2])
ax_time = fig.add_subplot(grid[3, 2])

# Per-trait panels: the two axis correlations, then the specific share, which
# is bounded in [0, 1] rather than [-1, 1] and so carries its own limits.
panels = [
    (ax_axis_1, "axis_1", "axis 1 correlation", (-1, 1)),
    (ax_axis_2, "axis_2", "axis 2 correlation", (-1, 1)),
    (ax_specific, "specific", "relative specificity", (0, 1)),
]

for ax, column, ylabel, ylim in panels:
    for j, group in enumerate(groups):
        subset = data[data["group"] == group].set_index("trait")

        values = [subset[column].get(trait, np.nan) for trait in traits]

        ax.bar(
            x + (j - (len(groups) - 1) / 2) * width,
            values,
            width,
            color=styles[j]["color"],
            hatch=styles[j]["hatch"],
            edgecolor=styles[j]["edgecolor"],
            linewidth=0.3,
            label=group,
        )

    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel, fontsize=ftsize)
    ax.tick_params(axis="both", labelsize=ftsize)

# Only the bottom per-trait panel carries the trait labels.
for ax in (ax_axis_1, ax_axis_2):
    ax.tick_params(axis="x", labelbottom=False)

ax_specific.set_xticks(x)
ax_specific.set_xticklabels(traits, fontsize=ftsize)

# --- Lambdas ---

x_lambda = np.arange(2)

for j, group in enumerate(groups):
    values = [scalars.loc[group, "lambda_1"], scalars.loc[group, "lambda_2"]]

    ax_lambda.bar(
        x_lambda + (j - (len(groups) - 1) / 2) * width,
        values,
        width,
        color=styles[j]["color"],
        hatch=styles[j]["hatch"],
        edgecolor=styles[j]["edgecolor"],
        linewidth=0.3,
    )

ax_lambda.set_xticks(x_lambda)
ax_lambda.set_xticklabels([r"$\lambda_1$", r"$\lambda_2$"], fontsize=ftsize)
ax_lambda.set_ylim(0, 1)
ax_lambda.set_ylabel("relative inertia", fontsize=ftsize)
ax_lambda.tick_params(axis="both", labelsize=ftsize)

# --- Time ---

for j, group in enumerate(groups):
    ax_time.bar(
        (j - (len(groups) - 1) / 2) * width,
        scalars.loc[group, "time"],
        width,
        color=styles[j]["color"],
        hatch=styles[j]["hatch"],
        edgecolor=styles[j]["edgecolor"],
        linewidth=0.3,
    )

ax_time.set_xticks([0])
ax_time.set_xticklabels(["time"], fontsize=ftsize)
ax_time.set_xlim(-0.5, 0.5)
ax_time.yaxis.set_label_position("right")
ax_time.yaxis.tick_right()
ax_time.set_ylabel("time (s)", fontsize=ftsize)
ax_time.tick_params(axis="both", labelsize=ftsize)

# --- Shared legend ---

handles, labels = ax_axis_1.get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="center left",
    bbox_to_anchor=(0.92, 0.5),
    fontsize=ftsize - 2,
    frameon=False,
)

ax_axis_1.set_title("(a)", fontsize=ftsize)
ax_axis_2.set_title("(b)", fontsize=ftsize)
ax_specific.set_title("(c)", fontsize=ftsize)
ax_lambda.set_title("(d)", fontsize=ftsize)
ax_time.set_title("(e)", fontsize=ftsize)

fig.savefig(DASHBOARD_FILE, dpi=200, bbox_inches="tight")

print(f"Created: {DASHBOARD_FILE}")