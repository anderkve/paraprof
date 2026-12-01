"""Fixed settings of projections over derived quantities (see ProfileProjector).

The polish keeps its constrained steps PROJECT_MARGIN cell widths inside a
cell's faces, a margin for the first-order projection. A run that converged on
a face ends with one evaluation EDGE_MARGIN inside the true face.

After the recheck, the neighbours of cells that patching or the recheck
lifted into the region of interest are activated, and the optimisation,
patching and the recheck run again for them, at most MAX_REACTIVATION_ROUNDS
times.

The recheck stage evaluates, at every cell of the region of interest, the
points of other cells moved into it: of up to RECHECK_NEIGHBOUR_SEEDS
neighbours, of up to RECHECK_RING_SEEDS cells two to RECHECK_RING grid steps
away, and RECHECK_POOL_SEEDS pool points near the cell. A seed that beats the
cell by more than RECHECK_MIN_GAIN is polished. The extra polishes
(advanced_config['derived']['recheck_max_polishes']) take seeds within
RECHECK_TOLERANCE of the cell's value.
"""

MAX_REACTIVATION_ROUNDS = 3

PROJECT_MARGIN = 0.005
EDGE_MARGIN = 0.002

RECHECK_MAX_WAVES = 10
RECHECK_NEIGHBOUR_SEEDS = 3
RECHECK_RING = 3
RECHECK_RING_SEEDS = 3
RECHECK_POOL_SEEDS = 3
RECHECK_MIN_GAIN = 1e-3
RECHECK_TOLERANCE = 1.0
# Two seeds closer than this (fraction of the bound extent, L2 over the
# parameters) count as the same point, and seeds further apart than
# RECHECK_DISTINCT as different basins.
RECHECK_SAME_SEED = 1e-3
RECHECK_DISTINCT = 0.05
