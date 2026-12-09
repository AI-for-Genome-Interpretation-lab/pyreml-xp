## Experiments for the pyreml paper

Code to reproduce the results of
Marchal et al., pyreml: a general-purpose, GPU-accelerated mixed model solver in Python ([bioRxiv](https://www.biorxiv.org/content/10.64898/2026.10.20.757556v1)).

### Setup

- Python packages: `pyreml`, `meiosim` (ships all Arabidopsis datasets), `torch`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `cartopy`.
- R package `spaMM` (spatial comparison only).
- The [Wombat](https://didgeridoo.une.edu.au/km/wombat.php) executable, placed at the repository root as `./wombat`.
- A CUDA GPU. The paper used an NVIDIA A100 and an NVIDIA L40S.

GPU computation can be performed on the cloud, for instance [runpod](https://www.runpod.io/).

Scripts are run from the repository root. Outputs (csv, png, logs) are written next to them.

### Experiments

| Paper | Steps |
|---|---|
| Simulated population (§3.1) | `python sim.py` → `geno.pkl` |
| GBLUP benchmark (Fig. 1a) | `python benchmark_GBLUP.py` on each GPU → `bench_GBLUP.csv`; concatenate the runs into `bench_GBLUP_all.csv`; `python analysis_GBLUP.py` |
| Extreme GBLUP, 10⁶ observations (§3.1) | `python -u extreme_GBLUP.py > extreme_GBLUP.log 2>&1`; `python analysis_extreme_GBLUP.py` |
| Factor analytic model (Fig. 1b) | `python benchmark_fa.py` → `bench_fa.csv`; concatenate the runs into `bench_fa_all.csv`; `python analysis_fa.py` |
| Vernalization, random regression (Fig. 1c) | `python vernalization.py` |
| Spatial analysis (Fig. 1d) | `python benchmark_spatial.py`; `Rscript benchmark_spatial.R`; merge both csv files of `bench_spatial/` into `bench_spatial.csv`; `python analysis_spat.py` |
| Figure 1 panel | `python overview_plot.py` → `panel.png` (needs `bench_GBLUP_all.csv` and `bench_fa_all.csv`) |
| ALSPAC longitudinal GWAS | `python alspac.py`, then `python alspac_load.py` to regenerate the figures. Requires access to the ALSPAC data, which are not distributed here. |

`benchmark_pedigree.py` and `kinship_plot.py` are additional analyses that are not in the main text.
