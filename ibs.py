import numpy as np
from meiosim import MISSING


def IBS(genotypes):
    """Identity by state ZZ' / m, Z coded -1/0/1 and missing calls imputed by the marker mean."""
    Z = genotypes.astype(np.float32) - 1
    Z[genotypes == MISSING] = np.nan
    Z = np.where(np.isnan(Z), np.nanmean(Z, axis=0), Z)
    return Z @ Z.T / Z.shape[1]


def filter_IBS(pop, threshold):
    """Drop clones and quasi-clones: individuals whose IBS with an earlier one reaches threshold."""
    C = IBS(pop.genotypes)
    dup = (np.triu(C, 1) >= threshold).any(axis=0)
    return pop.subset(np.where(~dup)[0].tolist())
