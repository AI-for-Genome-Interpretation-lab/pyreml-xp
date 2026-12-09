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
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import pandas as pd
import torch

torch.set_num_threads(N_THREADS)
torch.set_num_interop_threads(N_THREADS)

from meiosim import Arabidopsis
from pyreml import (
    Random,
    Residual,
    MixedModel,
    A_genomic,
)

records = []
for y in ["DTF1", "DTF2", "DTF3", "CL", "Diameter", "Length", "RBN", "RL"]:
# %%
    print(y)

    pop = Arabidopsis(1, seed=42)
    print(pop.genotypes.shape)

    coord_ok = pop.metadata[["latitude", "longitude"]].notna().all(axis=1)
    keep = (
        pop.metadata[["latitude", "longitude"]].notna().all(axis=1)
        & (pop.metadata["longitude"] >= -10)
        & (pop.metadata["longitude"] <= 40)
    ).to_numpy()
    pop = pop.subset(np.where(keep)[0].tolist())
    print(pop.genotypes.shape)

    # %%
    print(len(np.where(pop.phenotypes["DTF1"].notna())[0]))
    print(len(np.where(pop.phenotypes["DTF2"].notna())[0]))
    print(len(np.where(pop.phenotypes["DTF3"].notna())[0]))
    print(len(np.where(pop.phenotypes["Diameter"].notna())[0]))

    # %%
    ok = pop.phenotypes[y].notna()
    pheno_ids = set(pop.phenotypes.loc[ok, "individual"])
    coord_ok = pop.metadata[["latitude", "longitude"]].notna().all(axis=1)
    keep = pop.metadata["individual"].isin(pheno_ids).to_numpy() & coord_ok.to_numpy()
    pop = pop.subset(np.where(keep)[0].tolist())
    print(pop.genotypes.shape)

    # %%
    df = pop.phenotypes.copy()
    df = df.merge(pop.metadata, on = "individual")
    df[["individual", "latitude", "longitude", y]].to_csv(f"bench_spatial/data_{y}.csv", index=False)
    df

    # %%
    t0 = time.time()
    mod_pyreml = MixedModel.from_dataframe(
        response = y,
        data = df,
        random = Random(
            right_hand = "eucl",
            unit = ["latitude","longitude"]
        ),
        device = "cuda",
    ).fit("mixed", False)
    elapsed = time.time() - t0

    intercept = float(mod_pyreml.estimates["estimate"][0])

    records.append({
        "trait": y,
        "solver": "pyreml",
        "device": mod_pyreml._log[0].get("gpu", mod_pyreml.device),
        "n_obs": mod_pyreml.n,
        "n_levels": mod_pyreml.random[0].L,
        "conv": bool(mod_pyreml.opti_REML.converged),
        "rho": float(mod_pyreml.random[0].variance["metadata"]["rho"]),
        "var_spatial": float(mod_pyreml.random[0].variance["sigma"]),
        "var_resid": float(mod_pyreml.residual.variance["sigma"]),
        "intercept": intercept,
        "launch": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
        "time": elapsed,
    })

    # %%
    MARGIN = 2.0
    STEP = 0.1

    coords = df[["latitude", "longitude"]].to_numpy()

    gx = np.arange(coords[:, 1].min() - MARGIN, coords[:, 1].max() + MARGIN + STEP, STEP)  # lon
    gy = np.arange(coords[:, 0].min() - MARGIN, coords[:, 0].max() + MARGIN + STEP, STEP)  # lat

    GX, GY = np.meshgrid(gx, gy)
    grid = np.column_stack([GY.ravel(), GX.ravel()])   # (lat, lon) : ordre de `unit`

    train_coords = [tuple(c) for c in coords]
    grid_coords = [tuple(c) for c in grid]

    train_blup = dict(zip(train_coords, mod_pyreml.random[0].table["prediction"]))

    new_coords = [c for c in grid_coords if c not in train_blup]
    print(len(train_coords), len(new_coords))

    # %%
    R = 6

    def key(lat, lon):
        return (round(float(lat), R), round(float(lon), R))

    CHUNK = 5000

    blup = {}  
    for c, v in zip(train_coords, mod_pyreml.random[0].table["prediction"]):
        blup[key(*c)] = float(v)

    for i in range(0, len(grid_coords), CHUNK):
        chunk = grid_coords[i : i + CHUNK]
        p = mod_pyreml.random[0].predict(matrix_index=train_coords + chunk)
        for lat, lon, v in zip(p["latitude"], p["longitude"], p["prediction"]):
            blup[key(lat, lon)] = float(v)
        torch.cuda.empty_cache()

    vals = np.array([blup.get(key(*c), np.nan) for c in grid_coords], dtype=float)
    print("manquants:", np.isnan(vals).sum(), "/", vals.size)

    surface = (intercept + vals).reshape(GX.shape)

    # %%
    ftsize = 10
    m = np.nanmax(np.abs(surface - intercept))

    fig = plt.figure(figsize=(5,5), layout="constrained")
    ax = plt.axes(projection=ccrs.PlateCarree())

    ax.set_extent(
        [gx.min(), gx.max(), gy.min(), gy.max()],
        crs=ccrs.PlateCarree(),
    )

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

    ax.add_feature(
        cfeature.COASTLINE,
        linewidth=0.5,
        zorder=1,
    )

    ax.add_feature(
        cfeature.BORDERS,
        linewidth=0.3,
        linestyle=":",
        zorder=1,
    )

    ax.scatter(
        df["longitude"],
        df["latitude"],
        c=df[y],
        cmap="RdBu_r",
        vmin=intercept - m,
        vmax=intercept + m,
        s=10,
        edgecolors="black",
        linewidths=0.45,
        transform=ccrs.PlateCarree(),
        zorder=2,
    )

    gl = ax.gridlines(
        draw_labels=True,
        linewidth=0.2,
        alpha=0.5,
    )

    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": ftsize}
    gl.ylabel_style = {"size": ftsize}

    cbar = plt.colorbar(
        im,
        ax=ax,
        orientation="horizontal",
        shrink=0.7,
    )
    unit = {
        "DTF1": "days", "DTF2": "days", "DTF3": "days",
        "Diameter": "cm", "Length": "cm",
    }.get(y, "")
    cbar.set_label(
        f"{y} ({unit})",
        fontsize=ftsize,
    )

    cbar.ax.tick_params(
        labelsize=ftsize,
    )

    #plt.show()
    fig.savefig(f"bench_spatial/map_{y}.png", dpi=300)
    plt.close(fig)

# %%

pd.DataFrame(records).to_csv("bench_spatial/bench_spatial_pyreml.csv", index=False)