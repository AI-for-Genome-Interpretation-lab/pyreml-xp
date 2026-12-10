
# %% F1 kinship
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pyreml import A_genomic

snp, qtl = pickle.load(open("geno.pkl", "rb"))

# Restrict to the F1 layer: 1225 individuals is small enough for a dense K.
starts = snp.subset({"stage": "start"})
print(f"n F1: {len(starts.metadata)}")

# %%
K = A_genomic(starts.genotypes - 1, min_MAF=0.05, max_missing=0.1, shrink=True).numpy()

# Order by parental pair so that F1 sharing a founder sit next to each other,
# otherwise the block structure is invisible whatever the colour scale.
order = np.lexsort((
    starts.metadata["dam"].values,
    starts.metadata["sire"].values,
))
K = K[np.ix_(order, order)]

plt.figure(figsize=(9, 8))
sns.heatmap(K, cmap="coolwarm", center=0, square=True, xticklabels=False, yticklabels=False)
plt.savefig("K.png", dpi=300, bbox_inches="tight")
plt.show()
# %%
