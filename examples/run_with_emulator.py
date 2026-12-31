"""
Example: a scan with an emulator of the log-likelihood.

The emulator learns from the evaluations of the scan and lets ParaProf skip
some of them (see "Emulators" in the README). Here it is made of StreamGP
learners (``streamgp_emulator.py``), which needs StreamGP from the pygptreeo
repository: ``pip install -e stream_gp`` from its root. Run with MPI:

    mpiexec -n <ncores> python run_with_emulator.py

Set ``USE_EMULATOR = False`` to compare the number of target calls.
"""
import os

# StreamGP's matrices are small: it is fastest with NumPy on one thread.
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
from mpi4py import MPI

from paraprof import (
    ProfileProjector, run_scan, worker_main,
    get_test_function, set_log_level,
)

USE_EMULATOR = True

set_log_level('INFO')

comm = MPI.COMM_WORLD
myrank = comm.Get_rank()

np.random.seed(750123)

# Test function: 6 parameters, two modes whose order changes across a projection.
log_likelihood, param_bounds, _ = get_test_function('octant_6d')

PROJECTIONS = [
    {'dims': [4], 'grid_points': [60]},
    {'dims': [0, 2], 'grid_points': [30, 30]},
]

if myrank == 0:
    emulator = None
    if USE_EMULATOR:
        # The emulator lives in the master only.
        from streamgp_emulator import StreamGPEmulator
        emulator = StreamGPEmulator()

    with ProfileProjector(
        target_func=log_likelihood,
        bounds=param_bounds,
        projections=PROJECTIONS,
        roi_threshold=6.0,
        periodic=[0],
        emulator=emulator,
        # A looser tolerance for the runs at grid points leaves more to the emulator.
        advanced_config={'lbfgsb': {'cell_ftol': 1e-4}},
    ) as sampler:

        results = run_scan(
            comm=comm,
            sampler=sampler,
            projections=PROJECTIONS,
            save_plots=False,
            myrank=myrank,
        )
        print(f"Target calls: {sampler.target_calls}")
else:
    worker_main(comm, myrank)
