# %% Thread limits must be set before numpy / torch / MKL are imported
import os

N_THREADS = 64
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = str(N_THREADS)

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import torch

torch.set_num_threads(N_THREADS)
torch.set_num_interop_threads(N_THREADS)

from meiosim import Arabidopsis
from pyreml import MixedModel, Random, Residual, A_genomic


# ===========================================================================
# CONFIG
# ===========================================================================

OUTPUT_FILE = "panel.png"
FIGSIZE = (12, 8)
DPI = 300
FTSIZE = 10

# --- (a) benchmark curves ---------------------------------------------------
BENCH_GBLUP_FILES = ["bench_GBLUP_A100.csv", "bench_GBLUP_L40S.csv"]
MAX_SIZE = 15_000

DEVICE_RENAME = {
    "NVIDIA RTX 2000 Ada Generation Laptop GPU": "RTX 2000",
    "NVIDIA L40S": "L40S",
    "NVIDIA A100 80GB PCIe": "A100",
}

COLOR_OF = {
    "WOMBAT - ai - CPU (64)": "#A50044",
    "WOMBAT - em - CPU (64)": "#DD3497",
    "WOMBAT - pxai - CPU (64)": "#FA9FB5",
    "pyreml - double - A100": "#2166AC",
    "pyreml - mixed - A100": "#67A9CF",
    "pyreml - double - L40S": "#1B7837",
    "pyreml - mixed - L40S": "#7FBF7B",
    "pyreml - double - CPU (64)": "#6B3E26",
    "pyreml - mixed - CPU (64)": "#B07D62",
}

# --- (b) correlation circle -------------------------------------------------
BENCH_FA_FILES = ["bench_fa_A100.csv", "bench_fa_L40S.csv"]

# Single row of the FA benchmark to display in the circle panel.
CIRCLE_SELECTION = {
    "solver": "pyreml",
    "method": "double",
    "device": "NVIDIA A100 80GB PCIe",
}

# --- (c) vernalization reaction norms ---------------------------------------
WEEKS = [0, 2, 4, 8]
FT_COLS = [f"FT_{w}W" for w in WEEKS]
CLONE_THRESHOLD = 0.90

# --- (d) spatial map --------------------------------------------------------
MAP_TRAIT = "DTF1"
LON_MIN, LON_MAX = -10.0, 40.0
MARGIN_LAT = 2.0
GRID_ASPECT = 1.55  # target lon_span / lat_span, matched to the panel slot
STEP = 0.1
CHUNK = 5000
ROUND_DIGITS = 6

TRAIT_UNIT = {
    "DTF1": "days", "DTF2": "days", "DTF3": "days",
    "Diameter": "cm", "Length": "cm",
}


# ===========================================================================
# PANEL (a): solver timings versus problem size
# ===========================================================================

def panel_benchmark_time(ax):
    """Wall-clock time of each solver / method / device against problem size."""
    df = pd.concat([pd.read_csv(f) for f in BENCH_GBLUP_FILES], ignore_index=True)
    df = df[df["size"] <= MAX_SIZE]
    df["device"] = df["device"].replace(DEVICE_RENAME)
    df["combo"] = df["solver"] + " - " + df["method"] + " - " + df["device"]

    missing = sorted(set(df["combo"].unique()) - set(COLOR_OF))
    if missing:
        raise ValueError(
            "combinations without a colour in COLOR_OF:\n"
            + "\n".join(f"  - {c}" for c in missing)
        )

    sizes = sorted(df["size"].unique())

    for combo, g in df.groupby("combo", sort=False):
        g = g.sort_values("size")
        ax.plot(
            g["size"], g["time"],
            marker="o", markersize=4, linewidth=1.4,
            color=COLOR_OF[combo], label=combo, alpha=0.85,
        )

    ax.set_xlabel("Size", fontsize=FTSIZE)
    ax.set_ylabel("Time (s)", fontsize=FTSIZE)
    ax.set_xticks(sizes)
    ax.set_xlim(0, 16_000)
    ax.tick_params(axis="both", labelsize=FTSIZE)

    plt.setp(
        ax.get_xticklabels(),
        rotation=45, ha="right", rotation_mode="anchor",
    )

    ax.grid(axis="both", linestyle=":", linewidth=0.7, alpha=0.4)
    ax.legend(
        loc="upper left", frameon=True,
        fontsize=FTSIZE, labelspacing=0.2,
    )


# ===========================================================================
# PANEL (b): correlation circle of the two-factor genetic covariance
# ===========================================================================

def _parse_vector(x):
    return np.array([float(v) for v in x.split(",")], dtype=float)


def _parse_traits(x):
    return [t.strip() for t in x.split(",")]


def panel_correlation_circle(ax):
    """Trait correlations with the first two factors of the FA decomposition."""
    df = pd.concat([pd.read_csv(f) for f in BENCH_FA_FILES], ignore_index=True)

    mask = np.ones(len(df), dtype=bool)
    for column, value in CIRCLE_SELECTION.items():
        mask &= (df[column] == value).to_numpy()

    selected = df[mask]
    if len(selected) != 1:
        raise ValueError(
            f"{BENCH_FA_FILES}: {CIRCLE_SELECTION} matches {len(selected)} rows, "
            "expected exactly 1"
        )

    row = selected.iloc[0]
    traits = _parse_traits(row["traits"])

    Q = np.column_stack([_parse_vector(row["Q1"]), _parse_vector(row["Q2"])])
    psi = _parse_vector(row["psi"])
    eigenvalues = np.array([float(row["l1"]), float(row["l2"])], dtype=float)

    gamma = Q * np.sqrt(eigenvalues)
    covariance = gamma @ gamma.T + np.diag(psi)

    # Loadings rescaled to correlations: each trait is divided by its own
    # genetic standard deviation, which puts every arrow inside the unit circle.
    coordinates = gamma / np.sqrt(np.diag(covariance))[:, None]
    explained = eigenvalues / np.trace(covariance)

    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="grey", linewidth=0.8))
    ax.axhline(0, color="grey", linewidth=0.5)
    ax.axvline(0, color="grey", linewidth=0.5)

    for i, trait in enumerate(traits):
        x, y = coordinates[i, 0], coordinates[i, 1]
        ax.annotate(
            "", xy=(x, y), xytext=(0, 0),
            arrowprops={"arrowstyle": "->", "color": "grey", "linewidth": 1.0},
        )
        ax.text(
            x * 1.05, y * 1.05, trait,
            fontsize=FTSIZE, color="black", ha="center", va="center",
        )

    pc_lim = 1.1
    ax.set_xlim(-pc_lim, pc_lim)
    ax.set_ylim(-pc_lim, pc_lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"Axis 1 ({100 * explained[0]:.1f}%)", fontsize=FTSIZE)
    ax.set_ylabel(f"Axis 2 ({100 * explained[1]:.1f}%)", fontsize=FTSIZE)
    ax.tick_params(axis="both", labelsize=FTSIZE)


# ===========================================================================
# PANEL (c): random regression on the vernalization dose
# ===========================================================================

def panel_vernalization(ax, fig):
    """Individual reaction norms of flowering time to vernalization."""
    pop = Arabidopsis(0, seed=42)

    ok = pop.phenotypes[FT_COLS].notna().any(axis=1)
    keep = pop.metadata["individual"].isin(pop.phenotypes.loc[ok, "individual"])
    pop.subset(np.where(keep.to_numpy())[0].tolist())

    # Drop clones and quasi-clones: they inflate the kinship matrix without
    # adding information.
    Z = pop.genotypes
    C = (Z @ Z.T) / Z.shape[1]
    pop.subset(np.where(~(np.triu(C, 1) >= CLONE_THRESHOLD).any(axis=0))[0].tolist())

    df = pop.phenotypes.melt(
        id_vars="individual", value_vars=FT_COLS,
        var_name="dose", value_name="FT",
    ).dropna(subset=["FT"])
    df["weeks"] = df["dose"].str.extract(r"FT_(\d+)W").astype(float)

    K = A_genomic(pop.genotypes, min_MAF=0.05, max_missing=0.1, shrink=True)
    Kinv = np.linalg.inv(K)
    Klogdet = np.linalg.slogdet(K)[1]

    model = MixedModel.from_dataframe(
        data=df,
        response="FT",
        fixed="1 + weeks",
        random=Random(
            formula="1 + weeks",
            unit="individual",
            left_hand="full",
            right_hand="str",
            precision=Kinv,
            logdet_K=Klogdet,
            matrix_index=pop.metadata["individual"].astype(str).tolist(),
        ),
        residual=Residual(right_hand="het", het_formula="C(weeks)"),
        device="cuda",
    ).fit(verbose=False)

    est = model.estimates.set_index("term")["estimate"]
    b0, b1 = est["Intercept"], est["weeks"]

    tbl = model.random[0].table
    u0 = tbl[tbl["component"] == "Intercept"].set_index("unit")["prediction"]
    u1 = tbl[tbl["component"] == "weeks"].set_index("unit")["prediction"]

    lat = pop.metadata.set_index("individual")["latitude"]
    t = np.linspace(0, 8, 200)

    # Symmetric normalisation around the panel median, so the neutral grey of
    # the diverging map sits at a meaningful reference rather than at zero.
    centre = float(lat.median())
    half = float(np.abs(lat - centre).quantile(0.95))
    norm = mpl.colors.TwoSlopeNorm(
        vmin=centre - half, vcenter=centre, vmax=centre + half,
    )
    cmap = mpl.cm.coolwarm_r

    # Draw the extreme accessions last so they stay visible.
    order = (lat.loc[list(u0.index)] - centre).abs().sort_values().index

    for ID in order:
        if np.isnan(lat.get(ID, np.nan)):
            continue
        ax.plot(
            t,
            (b0 + u0[ID]) + (b1 + u1[ID]) * t,
            lw=0.8, alpha=0.6, color=cmap(norm(lat[ID])),
        )

    ax.set_xticks(WEEKS)
    ax.set_xlabel("vernalization (weeks)", fontsize=FTSIZE)
    ax.set_ylabel("flowering time (days)", fontsize=FTSIZE)
    ax.tick_params(axis="both", labelsize=FTSIZE)

    cbar = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
    )
    cbar.set_label("latitude (°N)", fontsize=FTSIZE)
    cbar.ax.tick_params(labelsize=FTSIZE)


# ===========================================================================
# PANEL (d): spatial BLUP surface
# ===========================================================================

def panel_spatial_map(ax, fig):
    """Kriged spatial random effect of one trait over the sampling area."""
    pop = Arabidopsis(1, seed=42)

    coord_ok = pop.metadata[["latitude", "longitude"]].notna().all(axis=1)
    keep = (
        coord_ok
        & (pop.metadata["longitude"] >= LON_MIN)
        & (pop.metadata["longitude"] <= LON_MAX)
    ).to_numpy()
    pop = pop.subset(np.where(keep)[0].tolist())

    pheno_ids = set(pop.phenotypes.loc[pop.phenotypes[MAP_TRAIT].notna(), "individual"])
    coord_ok = pop.metadata[["latitude", "longitude"]].notna().all(axis=1)
    keep = pop.metadata["individual"].isin(pheno_ids).to_numpy() & coord_ok.to_numpy()
    pop = pop.subset(np.where(keep)[0].tolist())

    df = pop.phenotypes.copy().merge(pop.metadata, on="individual")

    model = MixedModel.from_dataframe(
        response=MAP_TRAIT,
        data=df,
        random=Random(right_hand="eucl", unit=["latitude", "longitude"]),
        device="cuda",
    ).fit("mixed", False)

    intercept = float(model.estimates["estimate"][0])

    coords = df[["latitude", "longitude"]].to_numpy()

    lat_min = coords[:, 0].min() - MARGIN_LAT
    lat_max = coords[:, 0].max() + MARGIN_LAT

    # PlateCarree keeps 1 degree of longitude as wide as 1 degree of latitude,
    # so the axes shrinks unless the extent matches the slot aspect. The
    # longitude span is widened around its centre to fill the panel; the
    # kriging grid is widened with it, otherwise the surface stops short of
    # the frame.
    lon_centre = 0.5 * (coords[:, 1].min() + coords[:, 1].max())
    lon_half = 0.5 * GRID_ASPECT * (lat_max - lat_min)

    gx = np.arange(lon_centre - lon_half, lon_centre + lon_half + STEP, STEP)
    gy = np.arange(lat_min, lat_max + STEP, STEP)

    GX, GY = np.meshgrid(gx, gy)
    grid = np.column_stack([GY.ravel(), GX.ravel()])  # (lat, lon): order of `unit`

    train_coords = [tuple(c) for c in coords]
    grid_coords = [tuple(c) for c in grid]

    def key(lat, lon):
        return (round(float(lat), ROUND_DIGITS), round(float(lon), ROUND_DIGITS))

    blup = {
        key(*c): float(v)
        for c, v in zip(train_coords, model.random[0].table["prediction"])
    }

    # Predict the grid in chunks: the full grid does not fit in GPU memory.
    for i in range(0, len(grid_coords), CHUNK):
        chunk = grid_coords[i:i + CHUNK]
        p = model.random[0].predict(matrix_index=train_coords + chunk)
        for lat, lon, v in zip(p["latitude"], p["longitude"], p["prediction"]):
            blup[key(lat, lon)] = float(v)
        torch.cuda.empty_cache()

    vals = np.array([blup.get(key(*c), np.nan) for c in grid_coords], dtype=float)
    surface = (intercept + vals).reshape(GX.shape)

    m = np.nanmax(np.abs(surface - intercept))

    ax.set_extent([gx.min(), gx.max(), gy.min(), gy.max()], crs=ccrs.PlateCarree())

    im = ax.imshow(
        surface,
        origin="lower",
        extent=[gx.min(), gx.max(), gy.min(), gy.max()],
        transform=ccrs.PlateCarree(),
        cmap="RdBu_r",
        vmin=intercept - m,
        vmax=intercept + m,
        zorder=0,
    )

    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=1)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=":", zorder=1)

    ax.scatter(
        df["longitude"], df["latitude"],
        c=df[MAP_TRAIT], cmap="RdBu_r",
        vmin=intercept - m, vmax=intercept + m,
        s=10, edgecolors="black", linewidths=0.45,
        transform=ccrs.PlateCarree(), zorder=2,
    )

    gl = ax.gridlines(draw_labels=True, linewidth=0.2, alpha=0.5)
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": FTSIZE}
    gl.ylabel_style = {"size": FTSIZE}

    cbar = fig.colorbar(im, ax=ax, orientation="vertical", shrink=0.85)
    cbar.set_label(
        f"{MAP_TRAIT} ({TRAIT_UNIT.get(MAP_TRAIT, '')})", fontsize=FTSIZE,
    )
    cbar.ax.tick_params(labelsize=FTSIZE)


# ===========================================================================
# ASSEMBLY
# ===========================================================================


fig = plt.figure(figsize=FIGSIZE, layout="constrained")

# 4 x 6 grid: (a) and (c) take the top half, (b) two columns of the bottom
# half and (d) the remaining four.
# 5 x 8 grid: (a) and (c) share the top two rows, (b) three columns of the
# bottom three rows and (d) the remaining five.
grid = fig.add_gridspec(5, 8)

ax_a = fig.add_subplot(grid[0:2, 0:4])
ax_c = fig.add_subplot(grid[0:2, 4:8])
ax_b = fig.add_subplot(grid[2:5, 0:3])
ax_d = fig.add_subplot(grid[2:5, 3:8], projection=ccrs.PlateCarree())
panel_benchmark_time(ax_a)
panel_correlation_circle(ax_b)
panel_vernalization(ax_c, fig)
panel_spatial_map(ax_d, fig)

for ax, letter in ((ax_a, "(a)"), (ax_b, "(b)"), (ax_c, "(c)"), (ax_d, "(d)")):
    ax.set_title(letter, fontsize=FTSIZE)

fig.savefig(OUTPUT_FILE, dpi=DPI, bbox_inches="tight")
print(f"Created: {OUTPUT_FILE}")
