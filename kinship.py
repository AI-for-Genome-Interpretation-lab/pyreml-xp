from meiosim import MISSING
from pyreml import A_genomic
import numpy as np


def kinship(pop, *args, **kwargs):
    """Genomic relationship matrix for a meiosim Population.

    Recodes the int8 0/1/2 dosage into the centered -1/0/1 scale expected by
    A_genomic, and restores NaN where the genotype is missing so that the
    max_missing filter sees it. Memory scales as n_individuals * n_markers,
    so this is meant for subsets, not for a full breeding population.
    """
    missing = pop.genotypes == MISSING
    Z = pop.genotypes.astype(np.float64) - 1.0
    Z[missing] = np.nan
    return A_genomic(Z, *args, **kwargs)