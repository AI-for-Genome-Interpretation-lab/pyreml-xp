#%%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#%%
def get_geno():
    base = "/scratch/drl_scratch/ALSPAC/genotype_matricesMAF2.5"

    matrix_index = np.load(f"{base}/sample_names.npy", allow_pickle=True).tolist()

    chroms = [str(c) for c in np.arange(1, 23)]
    # chroms.append("X")

    # Pre-allocate the full matrix once and fill it chromosome by chromosome.
    # Dosages are 0/1/2, so int8 is lossless and keeps the footprint at ~12 GB
    # instead of the 94 GB a float64 copy would need.
    widths = []
    for c in chroms:
        widths.append(np.load(f"{base}/chr{c}_dosage.npy", mmap_mode="r").shape[1])

    n = len(matrix_index)
    m_total = int(sum(widths))
    Z = np.empty((n, m_total), dtype=np.int8)

    info_parts = []
    off = 0
    for c, w in zip(chroms, widths):
        d = np.load(f"{base}/chr{c}_dosage.npy", mmap_mode="r")
        Z[:, off:off + w] = d                       # single copy, no dtype promotion
        v = np.load(f"{base}/chr{c}_variants.npz", allow_pickle=True)
        info_parts.append(pd.DataFrame({
            "chromosome": int(c),
            "pos": v["pos"],
            "ref": v["ref"],
            "alt": v["alt"],
        }))
        off += w
        del d
        print(f"chr{c}: {w} SNPs")

    markerinfo = pd.concat(info_parts, ignore_index=True)

    print("Z shape:", Z.shape)
    print("markerinfo shape:", markerinfo.shape)
    assert markerinfo.shape[0] == Z.shape[1]
    assert len(matrix_index) == Z.shape[0]

    return matrix_index, markerinfo, Z

def get_pheno(viz=True):
    """Load ALSPAC phenotypes: raw wide table + long table of repeated traits."""

    # %%
    PATH = "/scratch/drl_scratch/ALSPAC/phenotypes/UK10K_ALSPAC_Phenotype_Data_August_2013_1867samples.txt"

    # %% raw read
    df_wide = pd.read_csv(PATH, sep="\t", na_values=["NA", ""])
    print(df_wide.shape)
    print(df_wide.columns.tolist())
    print(df_wide.head())

    # %% typing: keep categorical columns out of the float cast
    cat_cols = ["Public_ID", "twin_mark", "twin", "Sex",
                "hand_dom_11", "HAND_10", "HAND_draw_10", "EYE_7"]
    cat_cols = [c for c in cat_cols if c in df_wide.columns]
    num_cols = [c for c in df_wide.columns if c not in cat_cols]

    for c in num_cols:
        df_wide[c] = pd.to_numeric(df_wide[c], errors="coerce")

    print(df_wide.dtypes)

    # %% hunt for negative missing-value codes
    desc = df_wide[num_cols].describe().T
    print(desc[["count", "min", "max"]])
    print("\ncolumns holding values <= 0:")
    print((df_wide[num_cols] <= 0).sum().loc[lambda s: s > 0])

    # %% unit check: BMI_9 against wt_9 / ht_9**2
    chk = df_wide[["BMI_9", "ht_9", "wt_9"]].dropna()
    print(chk.describe())
    for div in (1.0, 100.0):
        r = chk["wt_9"] / (chk["ht_9"] / div) ** 2 / chk["BMI_9"]
        print(f"ht divided by {div} -> median ratio = {r.median():.4f}")

    print("\nheight magnitudes:")
    print(df_wide[["ht_8", "ht_9", "ht_11"]].describe())
    print("\nweight magnitudes:")
    print(df_wide[["wt_8", "wt_9", "wt_11"]].describe())

    # %% build the long format
    # One entry per nominal visit age, listing which raw column feeds which trait.
    SPEC = {
        7:  {"bmi": "BMI_7"},
        8:  {"height": "ht_8",  "weight": "wt_8"},
        9:  {"bmi": "BMI_9",  "height": "ht_9",  "weight": "wt_9"},
        11: {"height": "ht_11", "weight": "wt_11"},
        13: {"bmi": "BMI_13"},
        15: {"bmi": "BMI_15"},
    }
    AGE_REAL = {a: f"age_{a}_clinic" for a in SPEC}
    UNIT_SCALE = {"ht_8": 100.0}
    AGE_SCALE = {13: 7.0}

    blocks = []
    for age, traits in SPEC.items():
        age_col = AGE_REAL[age]
        age_real = df_wide.get(age_col)
        if age_real is not None:
            age_real = age_real * AGE_SCALE.get(age, 1.0)

        b = pd.DataFrame({
            "sample": df_wide["Public_ID"],
            "sex": df_wide["Sex"],
            "age": age,
            "age_real": age_real,
        })
        for trait in ("bmi", "height", "weight"):
            src = traits.get(trait)
            b[trait] = df_wide[src] * UNIT_SCALE.get(src, 1.0) if src else pd.NA
        blocks.append(b)

    df_long = pd.concat(blocks, ignore_index=True)
    for c in ("bmi", "height", "weight"):
        df_long[c] = pd.to_numeric(df_long[c], errors="coerce")
    df_long = df_long.sort_values(["sample", "age"]).reset_index(drop=True)

    print(df_long.shape)
    print(df_long.head(20))

    # %% coverage
    print(df_long.groupby("age")[["bmi", "height", "weight"]].count())
    print("\nnumber of non-NaN points per individual:")
    for c in ("bmi", "height", "weight"):
        n = df_long.groupby("sample")[c].count()
        print(c, n.value_counts().sort_index().to_dict())

    print("\nage_real per visit:")
    print(df_long.groupby("age")["age_real"].describe())

    # %% boxplots stratified by sex, with age_real as a scaling sanity check
    if viz:
        sexes = sorted(df_long["sex"].dropna().unique())
        fig, axes = plt.subplots(len(sexes), 4, figsize=(17, 4 * len(sexes)), squeeze=False)

        for i, s in enumerate(sexes):
            sub = df_long[df_long["sex"] == s]

            for j, trait in enumerate(("bmi", "height", "weight")):
                ax = axes[i][j]
                ages = sorted(sub.loc[sub[trait].notna(), "age"].unique())
                data = [sub.loc[(sub["age"] == a) & sub[trait].notna(), trait].values for a in ages]
                if data:
                    ax.boxplot(data, tick_labels=ages, showfliers=False)
                ax.set_title(f"{trait} - sex={s}")
                ax.set_xlabel("age (nominal)")

            ax = axes[i][3]
            ages = sorted(sub.loc[sub["age_real"].notna(), "age"].unique())
            data = [sub.loc[(sub["age"] == a) & sub["age_real"].notna(), "age_real"].values / 365.25
                    for a in ages]
            if data:
                ax.boxplot(data, tick_labels=ages, showfliers=False)
                ax.plot(range(1, len(ages) + 1), ages, "r--", marker="x", label="nominal")
                ax.legend(fontsize=8)
            ax.set_title(f"age_real (years) - sex={s}")
            ax.set_xlabel("age (nominal)")
        fig.tight_layout()

        # %% individual trajectories (sample of subjects)
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        ids = df_long["sample"].dropna().unique()[:60]
        for ax, trait in zip(axes, ("bmi", "height", "weight")):
            for sid in ids:
                sub = df_long[(df_long["sample"] == sid) & df_long[trait].notna()]
                if len(sub) > 1:
                    ax.plot(sub["age"], sub[trait], marker="o", lw=0.7, alpha=0.5)
            ax.set_title(trait)
            ax.set_xlabel("age")
        fig.tight_layout()

    # %%
    return df_long
