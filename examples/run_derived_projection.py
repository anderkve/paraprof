"""
Example: projections over derived quantities.

The 4D Himmelblau log-likelihood is profiled over two quantities computed
from its parameters, u = x0 + x2 and v = x1 + x3, and over u alone. The
target returns them with the log-likelihood. Run with MPI:

    mpiexec -n <ncores> python run_derived_projection.py

Required: at least 2 MPI ranks (1 master + 1+ workers).

Outputs (in the working directory): the profile plots, and ``samples.csv``
with one row ``[x0, x1, x2, x3, logL, phase, u, v]`` per evaluation.
"""
import numpy as np
from mpi4py import MPI

from paraprof import (
    ProfileProjector, run_scan, worker_main, get_test_function, set_log_level,
)

set_log_level('INFO')

comm = MPI.COMM_WORLD
myrank = comm.Get_rank()

np.random.seed(750123)

log_likelihood, param_bounds, _ = get_test_function('himmelblau_4d')


def target(params):
    """The log-likelihood and the derived quantities at ``params``."""
    return log_likelihood(params), {'u': params[0] + params[2],
                                    'v': params[1] + params[3]}


PROJECTIONS = [
    # The grid covers the given range of each quantity. Every parameter is profiled.
    {'derived': ['u', 'v'], 'ranges': [[-12.0, 12.0], [-12.0, 12.0]], 'grid_points': [40, 40]},
    {'derived': ['u'], 'ranges': [[-12.0, 12.0]], 'grid_points': [60]},
]

if myrank == 0:
    with ProfileProjector(
        target_func=target,
        bounds=param_bounds,
        projections=PROJECTIONS,
        derived_names=['u', 'v'],
        roi_threshold=4.0,
        samples_output_file="samples.csv",
    ) as sampler:
        results = run_scan(
            comm=comm, sampler=sampler, projections=PROJECTIONS,
            save_plots=True, myrank=myrank,
        )

        for result in results:
            solution = result['coarse_solution']
            cells = solution['solutions']
            best = max(cells.values(), key=lambda cell: cell['likelihood'])
            where = ", ".join(f"{name} = {value:.3f}"
                              for name, value in zip(solution['derived'], best['derived']))
            print(f"\nProjection over {solution['derived']}: {len(cells)} cells with a value")
            print(f"  best log-likelihood {best['likelihood']:.4f} at {where}, "
                  f"parameters {np.round(best['full_params'], 3)}")
        print(f"\nTarget evaluations: {sampler.target_calls}")
else:
    worker_main(comm, myrank)
