"""Fixed settings of projections over derived quantities."""

# An L-BFGS-B run keeps its constrained steps this far inside the faces of a
# cell, in cell widths, and ends with one evaluation EDGE_MARGIN inside the
# face it converged on.
PROJECT_MARGIN = 0.005
EDGE_MARGIN = 0.002

# Recheck: number of waves, and of points taken from neighbours, from cells up
# to RECHECK_RING grid steps away and from the pool.
RECHECK_MAX_WAVES = 10
RECHECK_NEIGHBOUR_SEEDS = 3
RECHECK_RING = 3
RECHECK_RING_SEEDS = 3
RECHECK_POOL_SEEDS = 3
# A seed is optimised from if it beats the cell by RECHECK_MIN_GAIN, or, with
# recheck_max_polishes, if it lies within RECHECK_TOLERANCE of it.
RECHECK_MIN_GAIN = 1e-3
RECHECK_TOLERANCE = 1.0
# Parameter distance (fraction of the bound extent) below which two seeds are
# the same point, and above which they belong to different optima.
RECHECK_SAME_SEED = 1e-3
RECHECK_DISTINCT = 0.05

# Activation rounds after the recheck (master_main).
MAX_REACTIVATION_ROUNDS = 3
