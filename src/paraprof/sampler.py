"""Profile Likelihood Projector with Grid-Based Optimization."""
import os
import math
import collections
import functools
import numpy as np
import itertools
from scipy.stats.qmc import LatinHypercube as LHS
from .logger import get_logger
from .exceptions import (
    InvalidBoundsError, InvalidProjectionError, ConfigurationError,
)
from .sample_io import create_sample_writer, read_samples
from .phases import PHASE_UNKNOWN
from .volume import normalize_volume_config
from .emulation import Emulation
from .derived_constants import (
    PROJECT_MARGIN, RECHECK_MIN_GAIN, RECHECK_NEIGHBOUR_SEEDS, RECHECK_RING,
    RECHECK_RING_SEEDS, RECHECK_POOL_SEEDS, RECHECK_SAME_SEED, RECHECK_DISTINCT,
)
from .jobs.lbfgsb_job import LBFGSBJob
from .jobs.activation_job import ActivationJob
from .jobs.de_job import DEGridPointJob


# n_initial_optimizations default: min(MAX, MULTIPLIER * n_dims). A ceiling;
# the Bayesian stopping rule sets the actual number of starts.
DEFAULT_BASIN_CAP_MULTIPLIER = 50
DEFAULT_BASIN_CAP_MAX = 400

# Basin detection for the initial-optimization stage: online single-linkage
# clustering of converged optima feeds a Boender-Rinnooy Kan Bayesian stopping
# rule over ROI optima.
DEFAULT_BASIN_BATCH_SIZE = None             # None -> FD-aware auto (see resolve_initial_opt_batch_size)
# Not a user knob: it tracks internal scales (bounds normalization, L-BFGS-B
# tolerance), not the target. Larger values merge distinct optima.
DEFAULT_BASIN_MERGE_TOL = 0.02              # RMS bounds-normalized param distance to merge optima
DEFAULT_BASIN_UNDISCOVERED_THRESHOLD = 0.5  # stop when E[undiscovered ROI optima] < this
DEFAULT_BASIN_MIN_STARTS_MULTIPLIER = 3     # min starts before the rule applies = mult * n_dims
DEFAULT_BASIN_MIN_STARTS_FLOOR = 10         # ... floored at this many

# Global solution pool size: clip(n_dims * PER_DIM, POOL_SIZE, POOL_MAX).
# The ceiling caps master memory and the proximity-cache rebuild cost.
DEFAULT_GLOBAL_POOL_SIZE = 10000
DEFAULT_GLOBAL_POOL_PER_DIM = 2500
DEFAULT_GLOBAL_POOL_MAX = 100000

# DE per-cell convergence cutoff: mean logL improvement per generation over
# `de.convergence_window` generations.
DEFAULT_CONVERGENCE_THRESHOLD = 1e-6

# DE mutation settings (the mutation is current-to-pbest/1, see
# jobs/de_job.py). Not user-tunable.
DEFAULT_DE_PBEST_FRACTION = 0.1
DEFAULT_DE_NEIGHBOR_PULL_PROBABILITY = 0.5
DEFAULT_DE_CONVERGENCE_WINDOW = 3
DEFAULT_DE_NUM_GENERATIONS = 100000

# allow_early_DE_exit: when a fresh cell's neighbours agree on the profiled
# argmax and the neighbour warm start was the best activation seed, the cell
# runs one DE generation and goes to the L-BFGS-B polish, instead of waiting out
# `de.convergence_window`. A cell that improves in that generation keeps
# evolving. Disable it when the profiled parameters have a multimodal inner
# problem, where one generation under-explores the modes.
DEFAULT_DE_ALLOW_EARLY_DE_EXIT = True
# Reduced per-cell convergence window applied to skip-DE-eligible cells.
SKIP_DE_WINDOW = 1
# Max per-profiled-dim deviation of the neighbours' argmax from their mean (as a
# fraction of the profiled-dim bounds extent) for a cell to be skip-DE-eligible.
SKIP_DE_PHI_SPREAD = 0.05

DEFAULT_LBFGSB_FTOL = 1e-9
# Finite-difference step of the L-BFGS-B gradient: a fraction of each
# parameter's bound extent, or 'auto' (from a noise estimate of the target,
# see jobs/noise_job.py).
DEFAULT_LBFGSB_FD_STEP = 'auto'
# Bounds on the automatic step, and the step used when the estimate fails.
LBFGSB_FD_STEP_MIN = 1e-8
LBFGSB_FD_STEP_MAX = 1e-3
LBFGSB_FD_STEP_FALLBACK = 1e-6
# Accepted curvature scales remembered per kind of run (global start / cell).
LBFGSB_SCALE_MEMORY = 64
# Base points of the noise estimate.
NOISE_BASE_POINTS = 3
# Base points at which the target is compared at the two bounds of a periodic
# parameter (two evaluations per base point and periodic parameter).
PERIODIC_CHECK_BASE_POINTS = 3
# Bounds on the step of the second differences (fraction of the bound extent).
LBFGSB_HESSIAN_STEP_MIN = 1e-4
LBFGSB_HESSIAN_STEP_MAX = 0.05

# Patching: two neighbouring grid points hold different optima if a profiled
# parameter differs between them by more than median + k * MAD of its
# differences over all neighbour pairs, and by more than the floor (a fraction
# of the bound extent).
PATCHING_JUMP_K = 3.0
PATCHING_JUMP_FLOOR = 1e-3
# After its first wave, patching tests the parameters of an updated grid point
# up to this many grid steps away, so that the border between two optima can
# move by more than one grid point per wave. By number of projection
# dimensions; PATCHING_LOOK_AHEAD_DEFAULT for more. The number of grid points
# within reach grows with the dimension, hence the smaller values.
PATCHING_LOOK_AHEAD = {1: 6, 2: 3}
PATCHING_LOOK_AHEAD_DEFAULT = 2


# Activation-population mix ratios (neighbours / global pool / random LHS).
# Not user-tunable.
DEFAULT_ACTIVATION_MIX_RATIOS = {
    'neighbors': 0.5,
    'global':    0.25,
    'random':    0.25,
}

# Projections over derived quantities (advanced_config['derived']).
DEFAULT_DERIVED_PENALTY_SCALE = 0.3
DEFAULT_DERIVED_RECHECK_MAX_POLISHES = 0
# Size at which the cache of derived values is pruned.
DERIVED_CACHE_SIZE = 200000

DEFAULT_CLUSTERING_EPS_MULTIPLIER = 3.0
DEFAULT_CLUSTERING_PROJECTION_WEIGHT = 1.0


@functools.lru_cache(maxsize=None)
def _offsets_within(ndim, depth):
    """Non-zero grid offsets up to Chebyshev distance ``depth``, nearest first."""
    offsets = [o for o in itertools.product(range(-depth, depth + 1), repeat=ndim) if any(o)]
    return sorted(offsets, key=lambda o: max(abs(v) for v in o))


class ProfileProjector:
    """
    State and configuration of a grid-based profile likelihood scan.

    Cells are optimised with differential evolution (DE) or L-BFGS-B. The
    execution logic is in the Job classes and master_main.
    """
    def __init__(self,
                 target_func,
                 bounds,
                 projections,
                 # Core tuning parameters (commonly adjusted)
                 roi_threshold=4.0,
                 pop_per_grid_point=3,
                 max_patching_waves=None,
                 lbfgsb_max_iter=50,
                 lbfgsb_polish=True,
                 n_initial_optimizations=None,
                 n_optima=None,
                 initial_points=None,
                 refine_initial_points=False,
                 # Optional user-supplied gradient
                 grad_func=None,
                 # Optional emulator of the target
                 emulator=None,
                 # Feature toggles
                 use_clustering=True,
                 refinement_direct_eval=False,
                 # I/O
                 samples_output_file=None,
                 warm_start_file=None,
                 # Post-projection volume-sampling stage (optional)
                 volume_sampling=None,
                 # Parameter naming (optional, enables string dims in projections)
                 parameter_names=None,
                 # Advanced configuration (optional)
                 advanced_config=None,
                 # Parameters whose bounds span one period (optional)
                 periodic=None,
                 # Names of the derived quantities the target returns (optional)
                 derived_names=None):
        """
        Parameters
        ----------
        target_func : callable
            The target function to maximize (e.g., log-likelihood)
        bounds : array-like, shape (n_dims, 2)
            Parameter bounds for each dimension
        projections : list of dict
            List of projection configurations, each with 'dims' and
            'grid_points'. A projection over derived quantities has
            ``'derived'`` (names from ``derived_names``), ``'ranges'`` (one
            ``[lo, hi]`` per name, the range the grid covers) and
            'grid_points' instead; every parameter is profiled in it.
        grad_func : callable, optional
            Gradient of ``target_func``, the function being maximised
            (default: None). Used only by L-BFGS-B. Two return formats:

            - length-``n_dims`` array of floats; entries that are ``NaN``,
              ``+inf`` or ``-inf`` are treated as "not provided" and filled
              in by finite differences.
            - ``{dim_index: value}`` dict of known components; any dim not
              in the dict is filled in by finite differences.

            Provided components replace finite-difference evaluations; the
            saved calls are counted in
            ``sampler.target_calls_saved_by_user_gradient``.
        emulator : object, optional
            An emulator of ``target_func`` that learns during the scan
            (default: None). It has the methods ``learn(x, value)`` and
            ``predict(x) -> (mean, sigma)``, and optionally
            ``learn_gradient(x, dims, gradient, sigma)`` and
            ``predict_gradient(x, dims) -> (mean, sigma)``; see
            ``paraprof.emulation``. It lives in the master. An evaluation
            whose only use is a comparison is skipped when the prediction
            settles the comparison, and predicted gradient components replace
            finite differences where their uncertainty allows. The grid
            values of a scan are still true evaluations. Not used in the cell
            jobs of a projection over derived quantities; its gradients are
            not used together with ``grad_func``.

        Core Tuning Parameters
        ----------------------
        roi_threshold : float, optional
            Depth of the region of interest below the global maximum, in units
            of the target (default: 4.0). For a log-likelihood this is half a
            chi-squared difference: 3 sigma for two degrees of freedom is 5.92.
        pop_per_grid_point : int, optional
            DE population size per grid point (default: 3). Typical values: 1-5.
        max_patching_waves : int, optional
            Maximum number of patching waves. A wave moves the border between
            two optima by a few grid points at most (``PATCHING_LOOK_AHEAD``).
            Default: the largest number of grid points along a projection
            dimension, so that patching ends when a wave updates nothing.
        lbfgsb_max_iter : int, optional
            Maximum L-BFGS-B iterations per optimization (default: 50).
        lbfgsb_polish : bool, optional
            Polish DE results with L-BFGS-B (default: True).
        n_initial_optimizations : int, optional
            Maximum number of global L-BFGS-B optimizations that find the
            initial maxima (default: None, which gives min(400, 50 * n_dims)).
            The Bayesian stopping rule usually ends the stage earlier, so set
            it generously. See ``advanced_config['basin_detection']``.
        n_optima : int or dict, optional
            Known number of optima of the target over the full parameter
            space (default: None). An ``int`` (exact) or
            ``{'min': int, 'max': int}``. The initial multistart stops once
            ``max`` distinct optima are found, skipping the
            ``basin_detection.min_starts`` floor (``n_optima=1`` stops after the
            first converged start), and runs until ``min`` are found. If the
            true count exceeds ``max``, the stage can stop before finding the
            global maximum.
        initial_points : array-like, shape (n_points, n_dims), optional
            Points in the full parameter space (default: None), e.g.
            ``[[3.0, 0.0, -3.0, 0.0]]`` in 4D. Each activates its nearest grid
            point. The points replace the global L-BFGS-B starts. They are
            evaluated, not optimised: unless a grid point later exceeds it, the
            best of them is the maximum the region of interest is measured from.
        refine_initial_points : bool, optional
            Run one L-BFGS-B optimisation over all parameters from every
            entry of ``initial_points`` before the grid points are activated
            (default: False). The endpoints join the initial maxima. Use it
            when the points are near the maximum but not known to be at it,
            e.g. the best fit of an earlier run with a different target.

        Feature Toggles
        ---------------
        use_clustering : bool, optional
            Cluster solutions into modes during grid refinement (default: True).
        refinement_direct_eval : bool, optional
            During refinement, evaluate interpolated points instead of
            optimising them (default: False).

        I/O
        ---
        samples_output_file : str, optional
            Path to save all evaluated points (default: None). Each row is
            ``[params..., logL, phase]``, where ``phase`` tags the stage that
            produced the point (see :mod:`paraprof.phases`). With
            ``derived_names`` the derived values follow as further columns
            (NaN where an evaluation returned none). ``.h5``/``.hdf5``
            writes HDF5 (needs ``h5py``); anything else writes CSV. A CSV
            file starts with a header line, ``#`` followed by the
            comma-separated column labels (``parameter_names``, or ``x0``,
            ``x1``, ... without them).
        warm_start_file : str, optional
            Sample file from a previous run (default: None). When set and
            warm start is allowed for the projection, ``initial_maxima`` are
            read from it and the global L-BFGS-B starts are skipped. It may be
            the same path as ``samples_output_file``. A projection over
            derived quantities needs the derived columns in the file.
        volume_sampling : dict, optional
            Configuration of the volume-sampling stage after the projections
            (default: None, disabled). It collects a stratified sample inside
            ``{logL > global_max - roi_threshold}``, where the stage's
            ``roi_threshold`` defaults to the projection's. See
            ``volume.VOLUME_CONFIG_DEFAULTS`` for the keys.

        Parameter Naming
        ----------------
        parameter_names : list of str, optional
            One name per parameter (default: None). Projection ``dims`` may
            then hold names, indices, or a mix.

        Periodic Parameters
        -------------------
        periodic : list of int or str, optional
            Parameters whose bounds span exactly one period, so the lower and
            the upper bound are the same point (default: None). Entries are
            parameter indices, or names if ``parameter_names`` is given.

            As a projection dimension, the first and the last grid point of
            such a parameter are neighbours of each other and of the grid
            points next to either, so the region of interest is followed
            through the bound. Both are still evaluated.

            As a profiled parameter, a value that leaves the bounds comes
            back in on the other side instead of stopping at the bound, and
            differences between two values are taken the short way round.

            Before the scan the target is evaluated at the two bounds of
            each periodic parameter and a difference is logged as a warning.
            With bounds that do not span one period the scan still returns
            true target values, but cells and optimisers are continued from
            a point that is not the same point.

        Derived Quantities
        ------------------
        derived_names : list of str, optional
            Names of the derived quantities the target returns with the
            log-likelihood (default: None). ``target_func`` then returns
            ``(logL, derived)``, with ``derived`` an array in this order or a
            ``{name: value}`` dict. The values are written to the sample
            file, and a projection can be laid over them (see
            ``projections``). A grid point of such a projection stands for
            the cell around it. Its value is the best evaluation whose
            derived values fell inside the cell; a cell that no evaluation
            entered has none.

        Advanced Configuration
        ----------------------
        advanced_config : dict, optional
            Expert settings. Structure:
            {
                'convergence_threshold': float,    # Default: 1e-6

                'de': {
                    'convergence_window': int,     # Default: 3
                    'num_generations': int,        # Default: 100000
                    'allow_early_DE_exit': bool,        # Default: True
                },

                'lbfgsb': {
                    'ftol': float,                 # Default: 1e-9
                    'cell_ftol': float,            # Default: None (same as ftol)
                    'gradient_method': str,        # Default: 'forward'
                    'fd_step': 'auto'|float,       # Default: 'auto'
                    'activation_depth': int,       # Default: 1
                },

                'emulator': {
                    'sigmas': float,               # Default: 3.0
                    'gradients': bool,             # Default: True
                    'gradient_sigmas': float,      # Default: 2.0
                },

                'clustering': {
                    'method': str,                 # Default: 'dbscan'
                    'eps': float,                  # Default: None (auto-estimated)
                    'min_samples': int,            # Default: None (auto: max(2, n_prof_dims))
                    'eps_multiplier': float,       # Default: 3.0
                    'projection_weight': float,    # Default: 1.0
                },

                'cross_projection': {
                    'proximity_warm_start': bool,        # Default: True
                    'pool_seeded_initial_maxima': bool,  # Default: True
                    'eager_start': bool,                 # Default: True
                },

                'basin_detection': {
                    'batch_size': int,              # Default: None (FD-aware auto)
                    'undiscovered_threshold': float,# Default: 0.5 (0 disables early stop)
                    'min_starts': int,              # Default: None (auto)
                },

                'derived': {
                    'penalty_scale': float,         # Default: 0.3
                    'recheck_max_polishes': int,    # Default: 0
                },
            }

        The ``derived`` sub-dict applies to projections over derived
        quantities. ``penalty_scale`` is the penalty for a point one cell
        width outside its cell, in units of ``roi_threshold``.
        ``recheck_max_polishes`` is the number of further points of other
        optima that the recheck optimises from per cell.

        The ``lbfgsb`` sub-dict controls the L-BFGS-B runs (global starts,
        cell optimisations, polish).

        ``fd_step`` is the finite-difference step of the gradient, as a
        fraction of each parameter's bound extent. ``'auto'`` estimates the
        numerical noise of the target before the first optimisation (about
        60 evaluations, logged) and sets the step to about
        ``sqrt(noise / curvature)``. A run stops once an accepted step
        changes the target by less than ``max(ftol, 4 * noise)``.

        ``cell_ftol`` replaces ``ftol`` in the runs at grid points; the
        global starts keep ``ftol``. The end points of the global starts are
        compared to count the distinct optima, and with a loose tolerance
        those of one optimum can end too far apart to be merged. A looser
        ``cell_ftol`` (e.g. 1e-4) saves evaluations at the grid points
        without that effect. A run can stop ten or more tolerances below its
        optimum.

        In an ``optimization_method='lbfgsb'`` projection a cell is optimised
        as soon as its activation returns and activates its neighbours as
        soon as it finishes inside the region of interest. While workers are
        idle, a cell whose activation samples put it inside the region of
        interest activates its neighbours before its own optimisation.
        ``activation_depth`` is how many cells ahead it then activates (1:
        its neighbours). Cells further out get only idle workers and are
        dropped unless they or a neighbour turn out to lie inside the region
        of interest, so the result holds the same cells as with depth 1;
        their evaluations are lost.

        The ``emulator`` sub-dict controls the use of an ``emulator``. An
        evaluation whose only use is a comparison is skipped if the
        prediction is ``sigmas`` standard deviations below the value to beat.
        ``gradients=False`` leaves the emulator's gradients unused. A
        predicted gradient component is taken to be uncertain by
        ``gradient_sigmas`` standard deviations; it replaces a finite
        difference if the gain that the uncertainties of all predicted
        components could hide is below the function tolerance or a quarter
        of the gain the step promises.

        The ``basin_detection`` sub-dict controls the initial-optimization
        stage: a rolling Latin-hypercube multistart whose converged optima are
        clustered into basins. A Boender-Rinnooy Kan Bayesian stopping rule
        over the optima inside the region of interest ends the stage once the
        expected number of undiscovered ones falls below
        ``undiscovered_threshold`` (after at least ``min_starts`` starts),
        aborting running optimizations. At the ``n_initial_optimizations``
        cap, running optimizations finish instead. ``batch_size`` sets how
        many run concurrently (see :meth:`resolve_initial_opt_batch_size`).
        ``undiscovered_threshold=0`` disables early stopping; set
        ``n_initial_optimizations`` explicitly then.

        The ``cross_projection`` sub-dict toggles the hooks that pass
        results from one projection to the next. All default to ``True``.

        ``eager_start`` (default ``True``) starts the next projection on
        workers the current one leaves idle, once a tenth of the workers is
        idle and the projection started before it has finished its first
        cell optimisation (or DE generation). It needs
        ``pool_seeded_initial_maxima``. Earlier projections are served
        first. Projections with ``grid_refinement_factor`` or without
        profiled parameters are not overlapped. A projection that starts
        early is seeded from a smaller pool than in a sequential run. On a
        target with several optima single cells can then end at a different
        optimum, as they do between two random seeds. Set it to ``False``
        to run the projections one after another.

        While projections overlap, log lines are prefixed with the number
        of the projection they belong to (``[P2]``). The call counts in the
        result of a projection are those of the whole scan at the time that
        projection ended. The projection listed last need not end last, so
        the total of the scan is the sampler's ``target_calls``.

        The DE mutation settings, global pool size, patching jump threshold,
        activation mix ratios and basin ``merge_tol`` are module-level
        constants, not options.
        """
        # --- Input validation ---

        # Validate target function
        if not callable(target_func):
            raise ConfigurationError("target_func must be callable", parameter="target_func", value=target_func)

        # Validate optional user gradient function
        if grad_func is not None and not callable(grad_func):
            raise ConfigurationError(
                "grad_func must be callable or None",
                parameter="grad_func", value=grad_func,
            )

        if emulator is not None:
            needed = ['learn', 'predict']
            if hasattr(emulator, 'predict_gradient'):
                needed.append('learn_gradient')
            missing = [m for m in needed if not callable(getattr(emulator, m, None))]
            if missing:
                raise ConfigurationError(
                    f"emulator lacks the method(s) {', '.join(missing)}",
                    parameter="emulator", value=type(emulator).__name__,
                )

        # Validate and set bounds
        self.bounds = np.array(bounds)
        if self.bounds.ndim != 2 or self.bounds.shape[1] != 2:
            raise InvalidBoundsError(
                f"bounds must be shape (n_dims, 2), got {self.bounds.shape}",
                bounds=bounds
            )
        if np.any(self.bounds[:, 0] >= self.bounds[:, 1]):
            raise InvalidBoundsError(
                "Lower bounds must be < upper bounds for all dimensions",
                bounds=bounds
            )

        self.target_func = target_func
        self.grad_func = grad_func
        self.dims = len(self.bounds)

        # Validate parameter_names (optional) and store as a name->index map
        if parameter_names is not None:
            if (not isinstance(parameter_names, (list, tuple))
                    or len(parameter_names) != self.dims
                    or not all(isinstance(n, str) for n in parameter_names)):
                raise ConfigurationError(
                    f"parameter_names must be a list of {self.dims} strings, "
                    f"one per parameter dimension",
                    parameter="parameter_names",
                    value=parameter_names,
                )
            if len(set(parameter_names)) != len(parameter_names):
                raise ConfigurationError(
                    "parameter_names must not contain duplicates",
                    parameter="parameter_names",
                    value=parameter_names,
                )
            self.parameter_names = list(parameter_names)
            self._name_to_dim = {n: i for i, n in enumerate(self.parameter_names)}
        else:
            self.parameter_names = None
            self._name_to_dim = None

        # Periodic parameters: sorted indices and a mask over all parameters.
        self.periodic_dims = self._resolve_periodic(periodic)
        self._periodic_mask = np.zeros(self.dims, dtype=bool)
        self._periodic_mask[self.periodic_dims] = True
        self._has_periodic = bool(self.periodic_dims)
        self._periodic_checked = False       # see PeriodicCheckJob

        # Names of the derived quantities the target returns with its value.
        if derived_names is not None:
            if (not isinstance(derived_names, (list, tuple)) or len(derived_names) == 0
                    or not all(isinstance(n, str) for n in derived_names)
                    or len(set(derived_names)) != len(derived_names)):
                raise ConfigurationError(
                    "derived_names must be a non-empty list of distinct strings",
                    parameter="derived_names", value=derived_names)
        self.derived_names = list(derived_names) if derived_names else None

        # Validate projections
        if not isinstance(projections, list) or len(projections) == 0:
            raise InvalidProjectionError("projections must be a non-empty list")

        # Rewrite string dims to indices in place.
        for i, proj in enumerate(projections):
            if isinstance(proj, dict) and 'dims' in proj:
                resolved = self._resolve_dims(proj['dims'], context=f"projection {i}")
                if resolved is not None:
                    proj['dims'] = resolved

        for i, proj in enumerate(projections):
            if not isinstance(proj, dict):
                raise InvalidProjectionError(f"Projection {i} must be a dictionary", projection=proj)
            if 'derived' in proj:
                self._check_derived_projection(proj, f"Projection {i}")
                continue
            if 'dims' not in proj:
                raise InvalidProjectionError(f"Projection {i} missing 'dims' key", projection=proj)
            if 'grid_points' not in proj:
                raise InvalidProjectionError(f"Projection {i} missing 'grid_points' key", projection=proj)

            dims = proj['dims']
            grid_points = proj['grid_points']

            if not isinstance(dims, (list, tuple)) or len(dims) == 0:
                raise InvalidProjectionError(
                    f"Projection {i} 'dims' must be a non-empty list/tuple",
                    projection=proj
                )
            if not isinstance(grid_points, (list, tuple)) or len(grid_points) != len(dims):
                raise InvalidProjectionError(
                    f"Projection {i} 'grid_points' length must match 'dims' length",
                    projection=proj
                )

            # Check dimension indices are valid
            for dim in dims:
                if not isinstance(dim, int) or dim < 0 or dim >= self.dims:
                    raise InvalidProjectionError(
                        f"Projection {i} has invalid dimension index {dim} (must be 0-{self.dims-1})",
                        projection=proj
                    )

            # Check grid points are positive integers
            for gp in grid_points:
                if not isinstance(gp, int) or gp <= 0:
                    raise InvalidProjectionError(
                        f"Projection {i} grid_points must be positive integers, got {gp}",
                        projection=proj
                    )

        self.projections = projections

        # Validate core parameters
        if not isinstance(pop_per_grid_point, int) or pop_per_grid_point < 1:
            raise ConfigurationError(
                "pop_per_grid_point must be a positive integer",
                parameter="pop_per_grid_point",
                value=pop_per_grid_point
            )

        if not isinstance(roi_threshold, (int, float)) or roi_threshold <= 0:
            raise ConfigurationError(
                "roi_threshold must be a positive number",
                parameter="roi_threshold",
                value=roi_threshold
            )

        # Validate and process initial_points
        if initial_points is not None:
            initial_points = np.array(initial_points)
            if initial_points.ndim == 1:
                # Single point provided - reshape to (1, n_dims)
                initial_points = initial_points.reshape(1, -1)
            if initial_points.ndim != 2 or initial_points.shape[1] != self.dims:
                raise ConfigurationError(
                    f"initial_points must have shape (n_points, {self.dims}), got {initial_points.shape}",
                    parameter="initial_points",
                    value=initial_points
                )
            # Check that points are within bounds
            for i, point in enumerate(initial_points):
                for j, (val, (lb, ub)) in enumerate(zip(point, self.bounds)):
                    if not (lb <= val <= ub):
                        raise ConfigurationError(
                            f"initial_points[{i}][{j}] = {val} is outside bounds [{lb}, {ub}]",
                            parameter="initial_points",
                            value=initial_points
                        )

        # --- Defaults, overridden by advanced_config ---
        config = {
            'convergence_threshold': DEFAULT_CONVERGENCE_THRESHOLD,

            'de': {
                'convergence_window': DEFAULT_DE_CONVERGENCE_WINDOW,
                'num_generations': DEFAULT_DE_NUM_GENERATIONS,
                'allow_early_DE_exit': DEFAULT_DE_ALLOW_EARLY_DE_EXIT,
            },

            'lbfgsb': {
                'ftol': DEFAULT_LBFGSB_FTOL,
                'cell_ftol': None,
                'gradient_method': 'forward',
                'fd_step': DEFAULT_LBFGSB_FD_STEP,
                'activation_depth': 1,
            },

            'emulator': {
                'sigmas': 3.0,
                'gradients': True,
                'gradient_sigmas': 2.0,
            },

            'clustering': {
                'method': 'dbscan',
                'eps': None,
                'min_samples': None,
                'eps_multiplier': DEFAULT_CLUSTERING_EPS_MULTIPLIER,
                'projection_weight': DEFAULT_CLUSTERING_PROJECTION_WEIGHT,
            },

            'cross_projection': {
                'proximity_warm_start': True,
                'pool_seeded_initial_maxima': True,
                'eager_start': True,
            },

            'basin_detection': {
                'batch_size': DEFAULT_BASIN_BATCH_SIZE,
                'undiscovered_threshold': DEFAULT_BASIN_UNDISCOVERED_THRESHOLD,
                'min_starts': None,  # None -> max(floor, mult*n_dims), capped at n_initial_optimizations
            },

            'derived': {
                'penalty_scale': DEFAULT_DERIVED_PENALTY_SCALE,
                'recheck_max_polishes': DEFAULT_DERIVED_RECHECK_MAX_POLISHES,
            },
        }

        # Merge with advanced_config if provided
        if advanced_config:
            self._deep_update(config, advanced_config)

        if n_initial_optimizations is None:
            n_initial_optimizations = min(
                DEFAULT_BASIN_CAP_MAX,
                DEFAULT_BASIN_CAP_MULTIPLIER * self.dims,
            )

        # --- Store configuration as instance variables ---
        self.pop_per_grid_point = pop_per_grid_point
        self.roi_threshold = roi_threshold

        # Validated here; the stage runs after the projections (volume.py).
        if volume_sampling is not None:
            self.volume_sampling_config = normalize_volume_config(
                volume_sampling, self.roi_threshold)
        else:
            self.volume_sampling_config = None
        # Result dict of the last run_volume_sampling call (None until then).
        self.volume_stage_result = None
        self.max_patching_waves = max_patching_waves
        self.lbfgsb_max_iter = lbfgsb_max_iter
        self.n_initial_optimizations = n_initial_optimizations
        self.initial_points = initial_points
        self.refine_initial_points = bool(refine_initial_points)
        self.refinement_direct_eval = refinement_direct_eval
        self.use_clustering = use_clustering

        # Store advanced config values
        self.convergence_threshold = config['convergence_threshold']

        # DE configuration
        self.convergence_window = config['de']['convergence_window']
        self.de_num_generations = config['de']['num_generations']
        self.de_allow_early_DE_exit = config['de']['allow_early_DE_exit']
        # The configured value; a projection over derived quantities turns it off.
        self._cfg_allow_early_DE_exit = self.de_allow_early_DE_exit

        # L-BFGS-B configuration
        lb = config['lbfgsb']
        self.lbfgsb_ftol = lb['ftol']
        # Tolerance of the runs at grid points. The global starts use ftol.
        self.lbfgsb_cell_ftol = lb['ftol'] if lb['cell_ftol'] is None else lb['cell_ftol']
        self.lbfgsb_gradient_method = lb['gradient_method']
        fd_step = lb['fd_step']
        if not (fd_step == 'auto'
                or (isinstance(fd_step, (int, float, np.floating)) and not isinstance(fd_step, bool)
                    and 0.0 < float(fd_step) < 1.0)):
            raise ConfigurationError(
                "lbfgsb fd_step must be 'auto' or a fraction of the bound extent in (0, 1)",
                parameter="advanced_config['lbfgsb']['fd_step']", value=fd_step,
            )
        self.lbfgsb_fd_step = fd_step
        # The step the jobs use. With 'auto' it is the fallback until the
        # noise-estimate stage sets it.
        self.lbfgsb_fd_step_value = (LBFGSB_FD_STEP_FALLBACK if fd_step == 'auto'
                                     else float(fd_step))
        # Noise of the target (rms, same units as the target), from the
        # noise-estimate stage; 0 means unknown.
        self.lbfgsb_noise = 0.0
        self._noise_estimated = False
        depth = lb['activation_depth']
        if isinstance(depth, bool) or not isinstance(depth, (int, np.integer)) or depth < 1:
            raise ConfigurationError(
                "lbfgsb activation_depth must be an integer >= 1",
                parameter="advanced_config['lbfgsb']['activation_depth']", value=depth)
        self.lbfgsb_activation_depth = int(depth)
        # Curvature scales (gamma = s.y / y.y) of finished global starts (see
        # lbfgsb_scale_hint). Those of cell runs are per projection.
        self._lbfgsb_global_scales = collections.deque(maxlen=LBFGSB_SCALE_MEMORY)

        # Fixed settings, from module-level constants.
        self.global_pool_size = min(
            DEFAULT_GLOBAL_POOL_MAX,
            max(DEFAULT_GLOBAL_POOL_SIZE,
                self.dims * DEFAULT_GLOBAL_POOL_PER_DIM),
        )
        self.pbest_fraction = DEFAULT_DE_PBEST_FRACTION
        self.neighbor_pull_probability = DEFAULT_DE_NEIGHBOR_PULL_PROBABILITY
        self.activation_mix_ratios = dict(DEFAULT_ACTIVATION_MIX_RATIOS)

        # Clustering configuration
        self.clustering_method = config['clustering']['method']
        self.clustering_eps = config['clustering']['eps']
        self.clustering_min_samples = config['clustering']['min_samples']
        self.clustering_eps_multiplier = config['clustering']['eps_multiplier']
        self.clustering_projection_weight = config['clustering']['projection_weight']

        # --- Derived quantities ---
        # Derived values of evaluated points, by point.
        self._derived_cache = {}
        self._derived_cache_cap = DERIVED_CACHE_SIZE
        self.derived_mode = False
        self.derived_idx = []            # positions of the projection's quantities in derived_names
        self.derived_ranges = None
        # Best evaluation inside each cell: {grid_idx: (value, parameters, derived coordinates)}.
        self.derived_cell_best = {}
        dv = config['derived']
        if not (isinstance(dv['penalty_scale'], (int, float, np.floating))
                and not isinstance(dv['penalty_scale'], bool) and dv['penalty_scale'] > 0):
            raise ConfigurationError(
                "derived penalty_scale must be a positive number",
                parameter="advanced_config['derived']['penalty_scale']", value=dv['penalty_scale'])
        self.derived_penalty_scale = float(dv['penalty_scale'])
        self.derived_recheck_max_polishes = int(dv['recheck_max_polishes'])

        # --- File I/O setup ---
        self.samples_output_file = samples_output_file
        self.warm_start_file = warm_start_file
        # Always initialize the buffer
        self.samples_buffer = []
        self.sample_buffer_size = 1000

        # The writer picks the format from the extension and opens the file on
        # the first flush.
        if self.samples_output_file:
            # Create the directory up front so the first flush succeeds.
            samples_dir = os.path.dirname(self.samples_output_file)
            if samples_dir:
                os.makedirs(samples_dir, exist_ok=True)
            self._sample_writer = create_sample_writer(
                self.samples_output_file, column_names=self._sample_column_names())
            self._file_closed = False
        else:
            self._sample_writer = None
            self._file_closed = True

        # --- Persistent State (across projections) ---
        self.target_calls = 0
        self.target_call_errors = 0
        # Cells that took the allow_early_DE_exit path (all projections).
        self.de_cells_skipped = 0
        # grad_func counters (all projections).
        self.target_calls_saved_by_user_gradient = 0
        self.user_gradient_errors = 0
        # The emulator and the settings of its use (emulation.py); None without one.
        self.emulation = Emulation(emulator, **config['emulator']) if emulator is not None else None
        self.global_max_target_val = -np.inf
        self.global_solution_pool = []  # Min-heap of (fitness, count, entry) tuples
        self.global_pool_counter = 0  # Unique counter for tiebreaking in heap

        # Cross-projection hooks, all using global_solution_pool:
        # 1. proximity_warm_start: a cell's activation population swaps one
        #    random LHS seed for the best past evaluation closest to the cell
        #    in the projection dims.
        # 2. pool_seeded_initial_maxima: projections after the first seed
        #    `initial_maxima` from the pool and skip the global L-BFGS-B starts.
        self.proximity_warm_start = config['cross_projection']['proximity_warm_start']
        self.pool_seeded_initial_maxima = config['cross_projection']['pool_seeded_initial_maxima']
        # 3. eager_start: the next projection starts on workers the current
        #    one leaves idle (run_all_projections, master_main).
        self.eager_projection_start = bool(config['cross_projection']['eager_start'])

        # Basin-detection configuration for the initial-optimization stage.
        bd = config['basin_detection']
        self.basin_batch_size = bd['batch_size']
        self.basin_merge_tol = DEFAULT_BASIN_MERGE_TOL
        self.basin_undiscovered_threshold = bd['undiscovered_threshold']
        if bd['min_starts'] is None:
            self.basin_min_starts = min(
                self.n_initial_optimizations,
                max(DEFAULT_BASIN_MIN_STARTS_FLOOR,
                    DEFAULT_BASIN_MIN_STARTS_MULTIPLIER * self.dims),
            )
        else:
            self.basin_min_starts = int(bd['min_starts'])
        # n_optima as (min, max) bounds for basin_detection_should_stop.
        self.basin_min_optima, self.basin_max_optima = (
            self._parse_n_optima(n_optima)
        )
        # Pre-generated LHS start pool for rolling multistart (lazily filled).
        self._initial_opt_start_points = None
        self._initial_opt_lhs_idx = 0
        # (proj_coords, profiled_coords, extent) of the global pool, rebuilt
        # at most once per projection (see _sample_proximity_from_global_pool).
        self._proximity_pool_cache = None

        # --- Initial points tracking ---
        self._initial_points_evaluated = False
        self._initial_points_refined = False
        self._initial_point_values = None     # target at each initial point
        self._refine_best_before = None

        # --- Refinement State ---
        self.is_refinement_run = False
        self.grid_refinement_factor = None
        self.coarse_grid_solution = None
        self.refinement_interpolator = None
        self.cluster_labels = None
        self.cluster_info = None
        self.boundary_points = None

        # Per-projection state (reset on every new projection).
        self.projection_dims = None
        self.grid_points_per_dim = None
        self.initial_maxima = []
        # Distinct optima of the initial-optimization stage, as
        # {'point', 'point_norm', 'target_val', 'count'}; filled by
        # register_initial_optimum.
        self.initial_optima_registry = []
        self.population = {}  # {grid_idx: state_dict}
        self.pending_activation_indices = set()
        self.ahead_cells = set()     # activated ahead, not confirmed (activation_depth > 1)
        self._patching_jump_thresholds = None   # set by the first patching wave
        self.optimization_method = 'de'
        self.lbfgsb_polish = lbfgsb_polish
        self.patch_coarse_grid = True
        self.patch_refined_grid = False

        self.logger = get_logger()

        self._reset_for_new_projection(self.projections[0])

    def _resolve_dims(self, dims, context="projection"):
        """Translate a mixed list of ints/parameter names to integer indices.

        Returns None when no translation is needed (all entries already ints)
        so the caller can avoid mutating. Raises InvalidProjectionError on
        unknown names.
        """
        if not isinstance(dims, (list, tuple)):
            return None

        if not any(isinstance(d, str) for d in dims):
            return None

        if self._name_to_dim is None:
            raise InvalidProjectionError(
                f"{context} 'dims' contains parameter names but ProfileProjector "
                f"was constructed without parameter_names",
                projection={'dims': list(dims)},
            )

        resolved = []
        for d in dims:
            if isinstance(d, str):
                if d not in self._name_to_dim:
                    raise InvalidProjectionError(
                        f"{context} 'dims' references unknown parameter name "
                        f"{d!r}; known names: {self.parameter_names}",
                        projection={'dims': list(dims)},
                    )
                resolved.append(self._name_to_dim[d])
            else:
                resolved.append(d)
        return resolved

    def _resolve_periodic(self, periodic):
        """Sorted parameter indices for the ``periodic`` argument (indices or names)."""
        if periodic is None:
            return []
        if isinstance(periodic, (str, int, np.integer)) and not isinstance(periodic, bool):
            periodic = [periodic]
        if not isinstance(periodic, (list, tuple)):
            raise ConfigurationError(
                "periodic must be a list of parameter indices or names",
                parameter="periodic", value=periodic)
        dims = set()
        for entry in periodic:
            if isinstance(entry, str):
                if self._name_to_dim is None or entry not in self._name_to_dim:
                    raise ConfigurationError(
                        f"periodic names the unknown parameter {entry!r}"
                        + ("; names need parameter_names" if self._name_to_dim is None
                           else f"; known names: {self.parameter_names}"),
                        parameter="periodic", value=periodic)
                dims.add(self._name_to_dim[entry])
            elif (isinstance(entry, (int, np.integer)) and not isinstance(entry, bool)
                    and 0 <= entry < self.dims):
                dims.add(int(entry))
            else:
                raise ConfigurationError(
                    f"periodic entry {entry!r} is not a parameter index in "
                    f"0-{self.dims - 1} or a parameter name",
                    parameter="periodic", value=periodic)
        return sorted(dims)

    def _wrap_periodic(self, vec, dims):
        """``vec``, holding values of the parameters ``dims`` along its last
        axis, with the periodic ones mapped into their bounds. The input is
        returned as it is if none of them is periodic."""
        if not self._has_periodic:
            return vec
        dims = list(dims)
        mask = self._periodic_mask[dims]
        if not mask.any():
            return vec
        lo = self.bounds[dims, 0][mask]
        span = self.bounds[dims, 1][mask] - lo
        vec = np.array(vec, dtype=float)
        vec[..., mask] = lo + np.mod(vec[..., mask] - lo, span)
        return vec

    def _param_delta(self, a, b, dims):
        """``a - b`` for values of the parameters ``dims`` (last axis). For a
        periodic parameter the difference is taken the short way round."""
        delta = a - b
        if not self._has_periodic:
            return delta
        dims = list(dims)
        mask = self._periodic_mask[dims]
        if not mask.any():
            return delta
        span = self.bounds[dims, 1][mask] - self.bounds[dims, 0][mask]
        delta = np.array(delta, dtype=float)
        delta[..., mask] -= span * np.round(delta[..., mask] / span)
        return delta

    def _deep_update(self, base_dict, update_dict):
        """Recursively merge update_dict into base_dict in place."""
        for key, value in update_dict.items():
            if key in base_dict and isinstance(base_dict[key], dict) and isinstance(value, dict):
                self._deep_update(base_dict[key], value)
            else:
                base_dict[key] = value

    # Everything _reset_for_new_projection sets. With eager_start the master
    # swaps these in before it works on a projection.
    PROJECTION_STATE_ATTRS = (
        'projection_dims', 'grid_points_per_dim', 'optimization_method',
        'patch_coarse_grid', 'patch_refined_grid', 'profiled_dims', 'n_proj_dims',
        'n_prof_dims', 'direct_eval_mode', 'grid_shape', 'grid_axes',
        'initial_maxima', 'initial_optima_registry',
        '_initial_opt_start_points', '_initial_opt_lhs_idx', 'population',
        'pending_activation_indices', 'ahead_cells',
        '_lbfgsb_cell_scales', 'lbfgsb_hessian_hint', '_neighbor_cache',
        '_proximity_pool_cache', '_patching_jump_thresholds',
        'derived_mode', 'derived_idx', 'derived_ranges', 'derived_cell_best',
        'de_allow_early_DE_exit',
    )

    def capture_projection_state(self):
        """The state of the projection the sampler is working on, as a dict."""
        return {name: getattr(self, name) for name in self.PROJECTION_STATE_ATTRS}

    def restore_projection_state(self, state):
        """Make ``state`` (from capture_projection_state) the current projection."""
        for name in self.PROJECTION_STATE_ATTRS:
            setattr(self, name, state[name])

    def _reset_for_new_projection(self, projection_config):
        """Resets the state for a new projection run."""
        # For projection dicts not seen at construction.
        self.derived_mode = 'derived' in projection_config
        if self.derived_mode:
            self._check_derived_projection(projection_config, "projection")
            names = list(projection_config['derived'])
            self.derived_idx = [self.derived_names.index(n) for n in names]
            self.derived_ranges = np.asarray(projection_config['ranges'], dtype=float).reshape(len(names), 2)
        elif 'dims' in projection_config:
            resolved = self._resolve_dims(projection_config['dims'],
                                          context="projection")
            if resolved is not None:
                projection_config['dims'] = resolved
        self.derived_cell_best = {}
        # No early DE exit over derived quantities.
        self.de_allow_early_DE_exit = (False if self.derived_mode
                                       else self._cfg_allow_early_DE_exit)

        self.logger.info("=" * 80)
        if self.derived_mode:
            self.logger.info(f"--- Configuring for projection on derived quantities: {projection_config['derived']} ---")
        else:
            self.logger.info(f"--- Configuring for projection on dims: {projection_config['dims']} ---")
        self.logger.info("=" * 80)

        if self.derived_mode:
            # No parameter is fixed by the grid: all of them are profiled.
            self.projection_dims = []
            grid_points = [n + 1 for n in projection_config['grid_points']]
        else:
            # The dims are kept in ascending order internally. Each grid size
            # stays with the dim it was given for.
            order = sorted(range(len(projection_config['dims'])),
                           key=lambda i: projection_config['dims'][i])
            self.projection_dims = [projection_config['dims'][i] for i in order]
            # Add +1 to grid points to include both endpoints in linspace
            grid_points = [projection_config['grid_points'][i] + 1 for i in order]
        self.grid_points_per_dim = grid_points

        if not self.derived_mode and len(self.projection_dims) != len(self.grid_points_per_dim):
            raise ValueError("Length of projection_dims must match length of grid_points_per_dim.")
        if any(d >= self.dims for d in self.projection_dims):
            raise ValueError("projection_dims contains an index out of bounds.")

        # Read optimization method
        self.optimization_method = projection_config.get('optimization_method', 'de')

        # Validate optimization method
        valid_methods = ['de', 'lbfgsb']
        if self.optimization_method not in valid_methods:
            raise ConfigurationError(
                f"Invalid optimization_method: '{self.optimization_method}'. "
                f"Must be one of {valid_methods}",
                parameter="optimization_method",
                value=self.optimization_method
            )

        # Read patching configuration
        self.patch_coarse_grid = projection_config.get('patch_coarse_grid', True)
        self.patch_refined_grid = projection_config.get('patch_refined_grid', False)

        # Print configuration
        self.logger.info(f"  Optimization method: {self.optimization_method}")
        if self.optimization_method == 'de':
            self.logger.info(f"  L-BFGS-B polish after DE: {'Enabled' if self.lbfgsb_polish else 'Disabled'}")
        self.logger.info(f"  Patching on coarse grid: {'Enabled' if self.patch_coarse_grid else 'Disabled'}")
        if self.is_refinement_run:
            self.logger.info(f"  Patching on refined grid: {'Enabled' if self.patch_refined_grid else 'Disabled'}")

        self.profiled_dims = [d for d in range(self.dims) if d not in self.projection_dims]
        # Dimension of the grid.
        self.n_proj_dims = len(self.grid_points_per_dim)
        self.n_prof_dims = len(self.profiled_dims)

        # No profiled dimensions: evaluate the grid points directly.
        self.direct_eval_mode = (self.n_prof_dims == 0)

        if self.direct_eval_mode:
            self.logger.info("")
            self.logger.info(f"  NOTE: Grid dimensionality equals function dimensionality ({self.dims}D).")
            self.logger.info("  No profiled dimensions to optimize - will evaluate at grid points directly.")
            self.logger.info("")

        self.grid_shape = tuple(self.grid_points_per_dim)

        if self.derived_mode:
            self.grid_axes = [np.linspace(lo, hi, n) for (lo, hi), n in zip(self.derived_ranges, self.grid_points_per_dim)]
        else:
            self.grid_axes = [np.linspace(self.bounds[d, 0], self.bounds[d, 1], n) for d, n in zip(self.projection_dims, self.grid_points_per_dim)]

        # Reset state variables
        self.initial_maxima = []
        self.initial_optima_registry = []
        self._initial_opt_start_points = None
        self._initial_opt_lhs_idx = 0
        self.population = {}         # {grid_idx: state_dict}, sparse
        self.pending_activation_indices = set()
        self.ahead_cells = set()     # activated ahead, not confirmed (activation_depth > 1)
        self._patching_jump_thresholds = None   # set by the first patching wave
        # Curvature scales of finished cell runs, and the latest inverse
        # Hessian a cell run measured (for a cell without a finished neighbour).
        self._lbfgsb_cell_scales = collections.deque(maxlen=LBFGSB_SCALE_MEMORY)
        self.lbfgsb_hessian_hint = None

        # Performance optimizations: caches
        self._neighbor_cache = {}
        # projection_dims and profiled_dims have changed, so the proximity-pool snapshot is stale.
        self._proximity_pool_cache = None

        # --- Handle refinement run: Transfer coarse grid solutions to fine grid ---
        if self.is_refinement_run and self.coarse_grid_solution is not None:
            self.logger.info("--- Transferring coarse grid solutions to fine grid (for visualization) ---")
            coarse_solutions = self.coarse_grid_solution['solutions']
            n_transferred = 0

            for coarse_idx, solution in coarse_solutions.items():
                # Map coarse grid index to fine grid index
                fine_idx = self._map_coarse_to_fine_index(coarse_idx, self.grid_refinement_factor)

                # Verify the fine grid point is valid
                if not all(0 <= i < s for i, s in zip(fine_idx, self.grid_shape)):
                    self.logger.warning(f"Warning: Coarse point {coarse_idx} maps to out-of-bounds fine point {fine_idx}. Skipping.")
                    continue

                likelihood = solution['likelihood']
                profiled_params = solution['profiled_params']

                # Population entry, so plots and the exported solution include
                # the coarse grid.
                self.population[fine_idx] = {
                    'profiled_params': np.array([profiled_params]),  # Shape: (1, n_prof_dims)
                    'fitnesses': np.array([likelihood]),
                    'best_fitness': likelihood,
                    'status': 'done',  # optimised in the coarse run
                    'improvement_history': [],
                    'optimizer_state': None,
                    # Needed by export_grid_solution in direct-eval mode.
                    'full_params': solution['full_params'].copy(),
                }

                n_transferred += 1

            self.logger.info(f"Transferred {n_transferred} coarse grid solutions to fine grid (likelihood + profiled params)")
            self.logger.info("=" * 80)


    def export_grid_solution(self):
        """Export the current grid state (axes, dims, solutions, pool) as a dict."""
        solutions = {}
        for grid_idx, state in self.population.items():
            if state['status'] != 'done':
                continue
            if self.direct_eval_mode:
                solutions[grid_idx] = {
                    'profiled_params': np.empty(0),
                    'likelihood': state['best_fitness'],
                    'full_params': state['full_params'].copy()
                }
            elif self.derived_mode:
                # The best evaluation inside the cell, if there is one.
                rec = self.derived_cell_best.get(grid_idx)
                if rec is None:
                    continue
                solutions[grid_idx] = {
                    'profiled_params': rec[1].copy(),
                    'likelihood': rec[0],
                    'full_params': rec[1].copy(),
                    'derived': rec[2].copy(),
                }
            else:
                best_ind_idx = np.argmax(state['fitnesses'])
                profiled_params = state['profiled_params'][best_ind_idx]
                likelihood = state['fitnesses'][best_ind_idx]
                full_params = self._construct_params(grid_idx, profiled_params)
                solutions[grid_idx] = {
                    'profiled_params': profiled_params.copy(),
                    'likelihood': likelihood,
                    'full_params': full_params.copy()
                }

        return {
            'grid_axes': [ax.copy() for ax in self.grid_axes],
            'projection_dims': self.projection_dims.copy(),
            'profiled_dims': self.profiled_dims.copy(),
            # Names of the derived quantities the grid is laid over, or None.
            'derived': ([self.derived_names[i] for i in self.derived_idx]
                        if self.derived_mode else None),
            'solutions': solutions,
            'grid_shape': self.grid_shape,
            'global_solution_pool': [entry.copy() for fitness, count, entry in self.global_solution_pool]
        }


    def setup_refinement_run(self, coarse_solution, refinement_factor, refinement_method='linear'):
        """Configure the sampler for a refined-grid run; only 'linear' interpolation is supported."""
        from .interpolation import GridInterpolator

        self.is_refinement_run = True
        self.grid_refinement_factor = refinement_factor
        self.coarse_grid_solution = coarse_solution
        self.refinement_method = refinement_method

        # Create interpolator from coarse solution
        if refinement_method == 'linear':
            periodic_bounds = {
                i: tuple(self.bounds[dim])
                for i, dim in enumerate(coarse_solution['profiled_dims'])
                if self._periodic_mask[dim]}
            self.refinement_interpolator = GridInterpolator(coarse_solution, periodic_bounds)
        else:
            raise ValueError(f"Unknown refinement_method: '{refinement_method}'. "
                           f"Only 'linear' is supported.")

        # Restore global solution pool from coarse run
        if 'global_solution_pool' in coarse_solution:
            import heapq
            # Heap of (fitness, count, entry); the count breaks ties.
            self.global_solution_pool = [(entry['fitness'], i, entry)
                                         for i, entry in enumerate(coarse_solution['global_solution_pool'])]
            heapq.heapify(self.global_solution_pool)
            # Update counter to continue from where we left off
            self.global_pool_counter = len(self.global_solution_pool)
            self.logger.info(f"Restored {len(self.global_solution_pool)} solutions from coarse run's global pool")

        # Perform clustering if enabled and we have profiled parameters
        if self.use_clustering and len(coarse_solution['profiled_dims']) > 0:
            from .interpolation import cluster_coarse_grid_by_modes
            self.logger.info("=" * 80)
            self.logger.info("--- Clustering Coarse Grid by Modes ---")
            self.logger.info("=" * 80)

            try:
                self.cluster_labels, self.cluster_info, self.boundary_points = cluster_coarse_grid_by_modes(
                    coarse_solution,
                    method=self.clustering_method,
                    eps=self.clustering_eps,
                    min_samples=self.clustering_min_samples,
                    eps_multiplier=self.clustering_eps_multiplier,
                    include_likelihood=False,  # Don't use likelihood for clustering, only for cluster selection
                    include_projection_coords=True,  # Include spatial context
                    projection_weight=self.clustering_projection_weight
                )
            except ImportError as e:
                self.logger.warning(f"Clustering failed: {e}")
                self.logger.warning("Proceeding without clustering-based boundary detection")
                self.cluster_labels = None
                self.cluster_info = None
                self.boundary_points = None
        else:
            self.cluster_labels = None
            self.cluster_info = None
            self.boundary_points = None
            if not self.use_clustering:
                self.logger.info("Clustering disabled by configuration")
            else:
                self.logger.info("No profiled parameters - clustering not applicable")

        self.logger.info("=" * 80)
        self.logger.info("--- Refinement Run Configuration ---")
        self.logger.info(f"Refinement factor: {refinement_factor}x")
        self.logger.info(f"Refinement method: {refinement_method}")
        self.logger.info(f"Coarse grid shape: {coarse_solution['grid_shape']}")
        self.logger.info(f"Coarse grid coverage: {self.refinement_interpolator.get_coverage_fraction():.1%}")
        self.logger.info(f"Number of coarse solutions: {len(coarse_solution['solutions'])}")
        self.logger.info(f"Global solution pool size: {len(self.global_solution_pool)}")
        if self.cluster_labels is not None:
            n_clusters = len(self.cluster_info['cluster_sizes'])
            n_boundaries = len(self.boundary_points)
            self.logger.info(f"Clusters detected: {n_clusters}")
            self.logger.info(f"Boundary points: {n_boundaries}")
        self.logger.info("=" * 80)


    def _get_refined_initialization_candidates(self, grid_coords):
        """Candidate initial params for a fine grid point.

        Near cluster boundaries: multiple candidates, one per nearby cluster.
        Elsewhere: a single interpolated candidate.
        """
        # If clustering is not available or disabled, use standard interpolation
        if self.cluster_labels is None or self.cluster_info is None or self.boundary_points is None:
            profiled_params = self.refinement_interpolator.interpolate(grid_coords)
            return [{
                'profiled_params': profiled_params,
                'cluster_id': None,
                'method': 'interpolated'
            }]

        # Use cluster-based initialization
        from .interpolation import get_cluster_based_initialization

        candidates = get_cluster_based_initialization(
            grid_coords,
            self.coarse_grid_solution,
            self.cluster_labels,
            self.cluster_info,
            self.boundary_points,
            self.refinement_interpolator
        )

        # Log if multiple candidates near boundary
        if len(candidates) > 1:
            cluster_ids = [c['cluster_id'] for c in candidates if c['cluster_id'] is not None]
            self.logger.debug(f"Fine point at {grid_coords}: testing {len(candidates)} candidates "
                            f"from clusters {cluster_ids}")

        return candidates


    def _is_coarse_grid_point(self, fine_idx, refinement_factor):
        """True if a fine-grid index aligns with a coarse-grid point."""
        return all(idx % refinement_factor == 0 for idx in fine_idx)


    def _map_coarse_to_fine_index(self, coarse_idx, refinement_factor):
        """Coarse-grid index -> corresponding fine-grid index."""
        return tuple(idx * refinement_factor for idx in coarse_idx)


    def _cleanup_refinement_state(self):
        """Reset refinement state so the sampler is ready for the next projection."""
        self.is_refinement_run = False
        self.grid_refinement_factor = None
        self.coarse_grid_solution = None
        self.refinement_interpolator = None
        self.cluster_labels = None
        self.cluster_info = None
        self.boundary_points = None


    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def close(self):
        """Flush buffered samples and close the output file. Idempotent."""
        self._close_sample_file()

    def __del__(self):
        # __del__ is unreliable; use close() or the context manager.
        if getattr(self, '_file_closed', True):
            return
        import warnings
        warnings.warn(
            "ProfileProjector was not explicitly closed. "
            "Use context manager or call close() to ensure data is saved.",
            ResourceWarning,
            stacklevel=2
        )
        try:
            self._close_sample_file()
        except Exception:
            pass

    def _close_sample_file(self):
        """Close the sample output file and flush any remaining data."""
        if self._file_closed:
            return

        try:
            # Flush remaining samples, then release the writer's file.
            self._flush_samples_buffer()
            if self._sample_writer is not None:
                self._sample_writer.close()
            self._file_closed = True
            self.logger.debug(f"Closed sample file: {self.samples_output_file}")
        except Exception as e:
            # print: the logger may already be gone.
            print(f"Warning: Error closing sample file: {e}")


    def _sample_column_names(self):
        """Column labels of the sample file, for the header line of a CSV file."""
        names = list(self.parameter_names or [f"x{i}" for i in range(self.dims)])
        names += ["logL", "phase"]
        if self.derived_names:
            names += self.derived_names
        return names


    def _flush_samples_buffer(self):
        """Hand buffered samples to the format writer (crash-safe per batch)."""
        if not self._sample_writer or not self.samples_buffer or self._file_closed:
            return

        try:
            # With derived_names one further column per derived quantity.
            m = len(self.derived_names) if self.derived_names else 0
            rows = []
            for params, target_val, phase, derived in self.samples_buffer:
                row = list(params) + [target_val, float(phase)]
                if m:
                    row += list(derived) if derived is not None else [np.nan] * m
                rows.append(row)
            self._sample_writer.write_batch(np.array(rows, dtype=float))
            self.samples_buffer = []

        except (OSError, ValueError) as e:
            self.logger.warning(f"Warning: Could not write to sample file: {e}")


    def _register_target_call(self, params, target_val, phase=PHASE_UNKNOWN, derived=None):
        """Record a completed target call (master only). Global max is updated
        by jobs. ``phase`` (see :mod:`paraprof.phases`) tags the sample-log row
        with the algorithm stage that produced the point. ``derived`` holds
        the derived quantities the target returned with the value."""
        self.target_calls += 1
        d = None
        if derived is not None and self.derived_names:
            d = self._as_derived_array(derived)
            if d is not None:
                self._derived_cache[self._point_key(params)] = d
                if self.derived_mode:
                    self._note_derived_sample(params, target_val, d)
                if len(self._derived_cache) > self._derived_cache_cap:
                    self._prune_derived_cache()
        if self.samples_output_file:
            self.samples_buffer.append((params, target_val, phase, d))
            if len(self.samples_buffer) >= self.sample_buffer_size:
                self._flush_samples_buffer()

    def _get_grid_indices_from_point(self, point, grid_axes=None):
        """Closest grid indices for a point's projection coords (O(1), assumes linspace axes).
        Over derived quantities: of its derived values, None if not known."""
        if grid_axes is None:
            grid_axes = self.grid_axes

        if self.derived_mode:
            grid_coords = self._derived_coords_of(point)
            if grid_coords is None or not np.all(np.isfinite(grid_coords)):
                return None
        else:
            grid_coords = point[self.projection_dims]
        indices = []
        for i, coord in enumerate(grid_coords):
            axis = grid_axes[i]
            n_points = len(axis)
            normalized_pos = (coord - axis[0]) / (axis[-1] - axis[0])
            index = int(round(normalized_pos * (n_points - 1)))
            indices.append(int(np.clip(index, 0, n_points - 1)))
        return tuple(indices)


    # --- Projections over derived quantities ---------------------------------

    def _check_derived_projection(self, proj, label):
        """Validate a projection over derived quantities and give it empty ``dims``."""
        names = proj['derived']
        if not self.derived_names:
            raise InvalidProjectionError(
                f"{label} is over derived quantities but derived_names was not given",
                projection=proj)
        if (not isinstance(names, (list, tuple)) or len(names) == 0
                or len(set(names)) != len(names)):
            raise InvalidProjectionError(
                f"{label} 'derived' must be a non-empty list of distinct names", projection=proj)
        unknown = [n for n in names if n not in self.derived_names]
        if unknown:
            raise InvalidProjectionError(
                f"{label}: derived quantities {unknown} are not in derived_names "
                f"{self.derived_names}", projection=proj)
        ranges = proj.get('ranges')
        try:
            ranges = np.asarray(ranges, dtype=float)
        except (TypeError, ValueError):
            ranges = None
        if (ranges is None or ranges.shape != (len(names), 2)
                or not np.all(np.isfinite(ranges)) or np.any(ranges[:, 0] >= ranges[:, 1])):
            raise InvalidProjectionError(
                f"{label} over derived quantities needs 'ranges', one [lo, hi] with lo < hi "
                f"per derived quantity", projection=proj)
        grid_points = proj.get('grid_points')
        if (not isinstance(grid_points, (list, tuple)) or len(grid_points) != len(names)
                or not all(isinstance(gp, int) and not isinstance(gp, bool) and gp > 0
                           for gp in grid_points)):
            raise InvalidProjectionError(
                f"{label} 'grid_points' must hold one positive integer per derived quantity",
                projection=proj)
        factor = proj.get('grid_refinement_factor')
        if factor is not None and factor > 1:
            raise InvalidProjectionError(
                f"{label}: grid_refinement_factor is not available for a projection over "
                f"derived quantities", projection=proj)
        proj['dims'] = []

    @staticmethod
    def _point_key(params):
        return np.ascontiguousarray(params, dtype=float).tobytes()

    def _as_derived_array(self, derived):
        """A target's derived output (array-like or ``{name: value}``) as a
        float array in ``derived_names`` order; None if it cannot be read."""
        try:
            if isinstance(derived, dict):
                return np.array([float(derived[n]) for n in self.derived_names], dtype=float)
            d = np.asarray(derived, dtype=float).ravel()
            if d.shape[0] != len(self.derived_names):
                return None
            return d
        except (TypeError, ValueError, KeyError):
            return None

    def _prune_derived_cache(self):
        """Keep the derived values of the pool, the initial maxima, the cells'
        best evaluations and the current population."""
        keep = {}

        def _keep(vec):
            key = self._point_key(vec)
            d = self._derived_cache.get(key)
            if d is not None:
                keep[key] = d

        for _f, _c, entry in self.global_solution_pool:
            _keep(entry['full_params'])
        for maximum in self.initial_maxima:
            _keep(maximum['point'])
        for rec in self.derived_cell_best.values():
            _keep(rec[1])
        if not self.direct_eval_mode:
            for idx, state in self.population.items():
                for member in state['profiled_params']:
                    _keep(self._construct_params(idx, member))
        self._derived_cache = keep
        self._derived_cache_cap = max(DERIVED_CACHE_SIZE, 2 * len(keep))

    def _cached_derived_full(self, params):
        """All derived values of an evaluated point, or None if not known."""
        return self._derived_cache.get(self._point_key(params))

    def _cached_derived_coords(self, params):
        """The derived values of an evaluated point that the current
        projection is laid over, or None if not known."""
        d = self._derived_cache.get(self._point_key(params))
        return None if d is None else d[self.derived_idx]

    def _derived_coords_of(self, params):
        """As ``_cached_derived_coords``; a point never evaluated is evaluated
        here, on the master."""
        q = self._cached_derived_coords(params)
        if q is not None or self.target_func is None:
            return q
        try:
            out = self.target_func(np.asarray(params, dtype=float))
        except Exception:
            return None
        if not (isinstance(out, (tuple, list)) and len(out) == 2):
            return None
        val, derived = out
        try:
            val = float(val)
        except (TypeError, ValueError):
            return None
        self._register_target_call(np.asarray(params, dtype=float), val,
                                   phase=PHASE_UNKNOWN, derived=derived)
        return self._cached_derived_coords(params)

    def _cell_box(self, grid_idx):
        """Lower and upper corner of the cell around a grid point, in the derived quantities."""
        lo, hi = [], []
        for ax, k in zip(self.grid_axes, grid_idx):
            w = (ax[-1] - ax[0]) / max(len(ax) - 1, 1)
            lo.append(ax[k] - 0.5 * w)
            hi.append(ax[k] + 0.5 * w)
        return np.array(lo), np.array(hi)

    def _cell_of_derived(self, q):
        """The grid point whose cell holds the derived coordinates ``q``;
        None outside the grid."""
        idx = []
        for j, ax in enumerate(self.grid_axes):
            n = len(ax)
            pos = (q[j] - ax[0]) / (ax[-1] - ax[0]) * (n - 1)
            if not np.isfinite(pos):
                return None
            k = int(round(pos))
            if k < 0 or k > n - 1 or abs(pos - k) > 0.5 + 1e-9:
                return None
            idx.append(k)
        return tuple(idx)

    def _derived_cell_distance(self, q, grid_idx):
        """Squared distance of ``q`` outside the cell of ``grid_idx``, in cell
        widths per axis (zero inside)."""
        d2 = 0.0
        for j, (ax, idx) in enumerate(zip(self.grid_axes, grid_idx)):
            w = (ax[-1] - ax[0]) / max(len(ax) - 1, 1)
            if w <= 0:
                continue
            out = abs(q[j] - ax[idx]) / w - 0.5
            if out > 0:
                d2 += out * out
        return d2

    def _derived_margin_violation(self, q, grid_idx, margin):
        """How far ``q`` lies outside the cell of ``grid_idx`` shrunk by
        ``margin`` of its width, summed over the axes, in cell widths."""
        lo, hi = self._cell_box(grid_idx)
        w = hi - lo
        q = np.asarray(q, dtype=float)
        out = np.maximum(lo + margin * w - q, q - (hi - margin * w))
        return float(np.sum(np.maximum(out, 0.0) / w))

    def derived_penalised_value(self, value, q, grid_idx):
        """``value`` minus the anchoring penalty of the derived coordinates ``q``."""
        return value - (self.derived_penalty_scale * self.roi_threshold
                        * self._derived_cell_distance(q, grid_idx))

    def fitness_for_cell(self, result, grid_idx):
        """The value a job of a cell sees for an evaluation: the target value,
        minus the anchoring penalty over derived quantities."""
        v = result['target_val']
        if not self.derived_mode or grid_idx is None:
            return v
        q = self._result_coords(result)
        if q is None:
            return -np.inf
        return self.derived_penalised_value(v, q, grid_idx)

    def _result_coords(self, result):
        """The derived values of an evaluation that the projection is laid
        over; None if missing or not finite."""
        d = result.get('derived')
        d = self._as_derived_array(d) if d is not None else None
        if d is None:
            return None
        q = d[self.derived_idx]
        return q if np.all(np.isfinite(q)) else None

    def _note_derived_sample(self, params, target_val, derived):
        """Book an evaluation into its cell and update the global maximum."""
        if not np.isfinite(target_val):
            return
        if target_val > self.global_max_target_val:
            self.global_max_target_val = target_val
        q = derived[self.derived_idx]
        if not np.all(np.isfinite(q)):
            return
        idx = self._cell_of_derived(q)
        if idx is None:
            return
        cur = self.derived_cell_best.get(idx)
        if cur is None or target_val > cur[0]:
            self.derived_cell_best[idx] = (float(target_val), np.array(params, dtype=float),
                                           np.array(q, dtype=float))

    def derived_cell_value(self, grid_idx):
        """The highest target value evaluated inside the cell, ``-inf`` if
        there is none or the projection is not over derived quantities."""
        rec = self.derived_cell_best.get(grid_idx) if self.derived_mode else None
        return -np.inf if rec is None else rec[0]

    def beats_cell(self, result, fitness, grid_idx, best_fitness, cell_value, min_gain):
        """Whether a test point of ``grid_idx`` is worth an L-BFGS-B run.
        ``best_fitness`` and ``cell_value`` are those of the cell when the
        test was made.

        Over parameters: its value beats the cell's by ``min_gain``. Over
        derived quantities a point just outside the cell on the uphill side
        would pass that test without belonging to a better optimum, since the
        penalty there is weaker than a steep profile. The point is charged
        what it loses on the way into the cell: the slope of the cell's
        profile (``derived_slope``) times its distance outside. It is then
        compared with the best evaluation inside the cell."""
        if not self.derived_mode:
            return fitness > best_fitness + min_gain
        slope = self.population[grid_idx].get('derived_slope')
        q = self._result_coords(result)
        if slope is None or q is None or not np.isfinite(cell_value):
            return fitness > max(best_fitness, cell_value) + min_gain
        lo, hi = self._cell_box(grid_idx)
        w = hi - lo
        nearest = np.clip(q, lo + PROJECT_MARGIN * w, hi - PROJECT_MARGIN * w)
        loss = float(np.sum(np.maximum(slope * (q - nearest), 0.0)))
        return fitness - loss > cell_value + min_gain

    def _box_scaled_step(self, J, r):
        """The step ``dx`` with ``J dx = r`` that is shortest in units of the
        bound extents. None if the system is singular."""
        J = np.asarray(J, dtype=float)
        width = self.bounds[:, 1] - self.bounds[:, 0]
        width = np.where(np.isfinite(width) & (width > 0), width, 1.0)
        JW = J * width[None, :]
        M = JW @ JW.T
        if not np.all(np.isfinite(M)) or np.linalg.cond(M) > 1e12:
            return None
        try:
            delta = (JW.T @ np.linalg.solve(M, np.asarray(r, dtype=float))) * width
        except np.linalg.LinAlgError:
            return None
        return delta if np.all(np.isfinite(delta)) else None

    def _model_step(self, J, r, hinv):
        """The step ``dx`` with ``J dx = r`` that lowers the target least under
        a quadratic model with inverse Hessian ``hinv`` (bound-normalised
        coordinates): ``H^-1 J^T (J H^-1 J^T)^-1 r``. From a point that is
        optimal for its derived values it follows the optimum as those values
        change. None if the model cannot be used."""
        J = np.asarray(J, dtype=float)
        width = self.bounds[:, 1] - self.bounds[:, 0]
        if hinv is None or np.shape(hinv) != (self.dims, self.dims) or not np.all(np.isfinite(width)):
            return None
        JW = J * width[None, :]
        A = hinv @ JW.T
        M = JW @ A
        if not np.all(np.isfinite(M)):
            return None
        M = 0.5 * (M + M.T)
        eig = np.linalg.eigvalsh(M)
        if eig[0] <= 1e-12 * max(eig[-1], 1e-300):
            return None
        delta = (A @ np.linalg.solve(M, np.asarray(r, dtype=float))) * width
        return delta if np.all(np.isfinite(delta)) else None

    def _project_into_cell(self, x_full, q, J, grid_idx, margin=PROJECT_MARGIN, hinv=None):
        """``x_full`` moved into the cell of ``grid_idx``, shrunk by ``margin``,
        to first order with the Jacobian ``J`` of the derived coordinates.
        With ``hinv`` the step follows the quadratic model (``_model_step``).
        None if ``q`` is inside already or ``J`` cannot be used."""
        lo, hi = self._cell_box(grid_idx)
        w = hi - lo
        q = np.asarray(q, dtype=float)
        t = np.clip(q, lo + margin * w, hi - margin * w)
        if np.allclose(t, q):
            return None
        J = np.asarray(J, dtype=float)
        if J.shape != (len(q), len(x_full)) or not np.all(np.isfinite(J)):
            return None
        delta = self._model_step(J, t - q, hinv)
        if delta is None:
            delta = self._box_scaled_step(J, t - q)
        if delta is None:
            return None
        return self._ensure_bounds(np.asarray(x_full, dtype=float) + delta, range(self.dims))

    def _edge_point(self, x_full, q, J, grid_idx, margin, edge):
        """A point on a face of the cell shrunk by ``margin`` moved onto the
        face shrunk by ``edge``. None if it is on no such face."""
        lo, hi = self._cell_box(grid_idx)
        w = hi - lo
        q = np.asarray(q, dtype=float)
        tol = 1e-6
        rows, target = [], []
        for j in range(len(q)):
            if q[j] < lo[j] or q[j] > hi[j]:
                return None
            if q[j] <= lo[j] + (margin + tol) * w[j]:
                rows.append(j)
                target.append(lo[j] + edge * w[j])
            elif q[j] >= hi[j] - (margin + tol) * w[j]:
                rows.append(j)
                target.append(hi[j] - edge * w[j])
        if not rows:
            return None
        J = np.asarray(J, dtype=float)
        if J.shape != (len(q), len(x_full)) or not np.all(np.isfinite(J)):
            return None
        delta = self._box_scaled_step(J[rows], np.array(target) - q[rows])
        if delta is None:
            return None
        return self._ensure_bounds(np.asarray(x_full, dtype=float) + delta, range(self.dims))

    def _stored_jacobian_near(self, idx):
        """The Jacobian stored for cell ``idx``, else that of its highest
        neighbour that has one, else None."""
        if idx is None:
            return None
        st = self.population.get(idx)
        if st is not None and st.get('derived_jacobian') is not None:
            return st['derived_jacobian']
        best, jac = -np.inf, None
        for nb in self._get_valid_neighbors(idx):
            st = self.population.get(nb)
            if st is not None and st.get('derived_jacobian') is not None and st['best_fitness'] > best:
                best, jac = st['best_fitness'], st['derived_jacobian']
        return jac

    def _seed_for_cell(self, src_idx, vec, grid_idx):
        """A point of another cell as a start for cell ``grid_idx``. Over
        derived quantities it is moved into the cell with the Jacobian of the
        cell it comes from (``src_idx``, or the cell it lies in). Returned
        unchanged without a Jacobian, and in any other projection."""
        if not self.derived_mode or src_idx == grid_idx:
            return vec
        q = self._cached_derived_coords(vec)
        if q is None or not np.all(np.isfinite(q)):
            return vec
        if src_idx is None:
            src_idx = self._cell_of_derived(q)
            if src_idx == grid_idx:
                return vec
        jac = self._stored_jacobian_near(src_idx)
        if jac is None:
            return vec
        # The inverse Hessian of the source cell's run is used for a point
        # near the one that run ended on.
        st = self.population.get(src_idx)
        hinv = None
        if (st is not None and st.get('derived_jacobian') is not None and st.get('optimizer_state')
                and st.get('derived_point') is not None):
            apart = np.linalg.norm(self._param_delta(np.asarray(vec, dtype=float), st['derived_point'],
                                                     self.profiled_dims) / self._profiled_extent())
            if apart <= RECHECK_DISTINCT:
                hinv = st['optimizer_state'].get('Hinv')
        x = self._project_into_cell(vec, q, jac, grid_idx, margin=PROJECT_MARGIN, hinv=hinv)
        return vec if x is None else x

    def _branch_seeds_from_pool(self, grid_idx, n):
        """``n`` pool points near the cell in the derived quantities that
        differ in the parameters."""
        if n <= 0:
            return None
        cand = self._sample_proximity_from_global_pool(
            4 * n + 4, self._get_grid_coords_from_indices(grid_idx))
        if cand is None or len(cand) == 0:
            return None
        ext = self._profiled_extent()
        chosen = []
        for c in cand:
            if all(np.linalg.norm(self._param_delta(c, s, self.profiled_dims) / ext)
                   > RECHECK_DISTINCT for s in chosen):
                chosen.append(c)
            if len(chosen) == n:
                break
        return np.array(chosen) if chosen else None

    def _get_grid_coords_from_indices(self, grid_idx, grid_axes=None):
        """Projection-space coordinates at the given grid indices."""
        if grid_axes is None:
            grid_axes = self.grid_axes
        return np.array([grid_axes[i][idx] for i, idx in enumerate(grid_idx)])

    def _construct_params(self, grid_idx, profiled_params, grid_axes=None):
        """Assemble a full parameter vector from a grid index + profiled-dim values."""
        full_params = np.zeros(self.dims)
        if not self.derived_mode:    # a cell of derived quantities fixes no parameter
            full_params[self.projection_dims] = self._get_grid_coords_from_indices(grid_idx, grid_axes)
        full_params[self.profiled_dims] = profiled_params
        return full_params


    def _ensure_bounds(self, vec, dims):
        """``vec``, holding values of the parameters ``dims`` along its last
        axis, brought into their bounds: periodic entries are wrapped, the
        others clipped."""
        dims = list(dims)
        # A wrapped value lies inside the bounds; the clip keeps it.
        return np.clip(self._wrap_periodic(vec, dims), self.bounds[dims, 0], self.bounds[dims, 1])


    def _has_periodic_projection_dim(self):
        return self._has_periodic and bool(self._periodic_mask[self.projection_dims].any())

    def _grid_images(self, idx):
        """The grid points an index tuple stands for; none if it lies outside
        the grid.

        Along a periodic projection dimension the first and the last grid
        point are the same point. An index there is taken modulo the number of
        grid intervals, and the point on the bound is returned as both.
        """
        per_axis = []
        for i, size, dim in zip(idx, self.grid_shape, self.projection_dims):
            i = int(i)
            if self._periodic_mask[dim]:
                i %= size - 1
                per_axis.append((0, size - 1) if i == 0 else (i,))
            elif 0 <= i < size:
                per_axis.append((i,))
            else:
                return []
        return list(itertools.product(*per_axis))

    def _cells_at_offsets(self, grid_idx, offsets, include_center=False):
        """Distinct grid points at the given index offsets from ``grid_idx``,
        with periodic projection dimensions wrapped."""
        center = tuple(int(i) for i in grid_idx)
        cells = {}
        for offset in offsets:
            for image in self._grid_images([i + o for i, o in zip(center, offset)]):
                if include_center or image != center:
                    cells[image] = None
        return list(cells)

    def _get_valid_neighbors(self, grid_idx, include_center=False):
        """Generator yielding in-bounds neighbour indices of ``grid_idx`` (cached).

        With a periodic projection dimension the neighbours include the grid
        points across the bound, and for a point on the bound its copy on the
        other bound.
        """
        cache_key = (grid_idx, include_center)

        if cache_key in self._neighbor_cache:
            yield from self._neighbor_cache[cache_key]
            return

        if self._has_periodic_projection_dim():
            neighbors = self._cells_at_offsets(
                grid_idx, itertools.product([-1, 0, 1], repeat=self.n_proj_dims),
                include_center=include_center)
        else:
            neighbors = []
            for offset in itertools.product([-1, 0, 1], repeat=self.n_proj_dims):
                if not include_center and all(o == 0 for o in offset):
                    continue
                neighbor_idx = tuple(np.array(grid_idx) + np.array(offset))
                if all(0 <= i < s for i, s in zip(neighbor_idx, self.grid_shape)):
                    neighbors.append(neighbor_idx)

        self._neighbor_cache[cache_key] = neighbors
        yield from neighbors


    def _update_global_pool(self, full_params, fitness, grid_idx):
        """Add a solution to the capped min-heap pool of best results across projections.

        Entries hold full parameter vectors, so any projection can use them.
        The counter in (fitness, counter, entry) breaks fitness ties.
        """
        import heapq

        entry = {
            'full_params': full_params.copy(),
            'fitness': fitness,
            'grid_idx': grid_idx
        }
        if len(self.global_solution_pool) < self.global_pool_size:
            heapq.heappush(self.global_solution_pool, (fitness, self.global_pool_counter, entry))
            self.global_pool_counter += 1
        elif fitness > self.global_solution_pool[0][0]:
            heapq.heapreplace(self.global_solution_pool, (fitness, self.global_pool_counter, entry))
            self.global_pool_counter += 1


    def _sample_from_global_pool(self, n_samples):
        """Random profiled-param samples from the global pool, or None if empty."""
        if not self.global_solution_pool or n_samples == 0:
            return None
        if self.direct_eval_mode:
            return None

        n_available = len(self.global_solution_pool)
        sample_indices = np.random.choice(n_available, size=min(n_samples, n_available), replace=False)
        return np.array([self.global_solution_pool[i][2]['full_params'][self.profiled_dims]
                         for i in sample_indices])


    def _sample_proximity_from_global_pool(self, n_samples, target_proj_coords):
        """Profiled-dim seeds from the past evaluations whose projection-dim
        coordinates are closest to ``target_proj_coords``.

        Distance is Euclidean in the projection dims, normalised by their
        bounds extent. The pool is copied into arrays once per projection and
        again when it has grown by more than 5%; a stale copy still holds
        valid past evaluations.

        Returns ``None`` when the pool is empty, in direct-evaluation mode, or
        when ``n_samples <= 0``.
        """
        if not self.global_solution_pool or n_samples <= 0:
            return None
        if self.direct_eval_mode:
            return None

        cache = self._proximity_pool_cache
        n_pool = len(self.global_solution_pool)
        stale = (cache is None
                 or cache['size'] == 0
                 or n_pool > cache['size'] * 1.05
                 or n_pool < cache['size'])
        if stale:
            full = np.array([entry['full_params']
                             for _f, _c, entry in self.global_solution_pool])
            proj_dims = self.projection_dims
            profiled_dims = self.profiled_dims
            if self.derived_mode:
                # The coordinates are the derived values of the pool points;
                # points without them are left out.
                qs = [self._cached_derived_coords(fp) for fp in full]
                keep = [i for i, q in enumerate(qs) if q is not None and np.all(np.isfinite(q))]
                if not keep:
                    return None
                proj = np.array([qs[i] for i in keep])
                full = full[keep]
                extent = self.derived_ranges[:, 1] - self.derived_ranges[:, 0]
            else:
                proj = full[:, proj_dims]
                extent = self.bounds[proj_dims, 1] - self.bounds[proj_dims, 0]
            extent = np.where(extent > 0, extent, 1.0)
            cache = {
                'size': n_pool,
                'proj': proj,
                'profiled': full[:, profiled_dims],
                'extent': extent,
            }
            self._proximity_pool_cache = cache

        target = np.asarray(target_proj_coords, dtype=float)
        deltas = self._param_delta(cache['proj'], target, self.projection_dims) / cache['extent']
        dists = np.einsum('ij,ij->i', deltas, deltas)

        n_cached = len(cache['proj'])
        k = min(n_samples, n_cached)
        if k < n_cached:
            nearest = np.argpartition(dists, k - 1)[:k]
        else:
            nearest = np.arange(n_cached)

        return cache['profiled'][nearest].copy()


    def _initialize_from_global_pool(self):
        """Seed ``initial_maxima`` from ``global_solution_pool``, so the global
        L-BFGS-B starts can be skipped. In-memory analogue of
        ``_initialize_from_warm_start_file``.

        The best pool entry per grid cell becomes an initial maximum if it lies
        within ``roi_threshold`` of the global maximum.
        """
        if not self.global_solution_pool:
            return

        best_per_cell = {}
        for _f, _c, entry in self.global_solution_pool:
            params = entry['full_params']
            if not np.all((params >= self.bounds[:, 0])
                          & (params <= self.bounds[:, 1])):
                continue
            grid_idx = self._get_grid_indices_from_point(params)
            if grid_idx is None:
                continue
            cur = best_per_cell.get(grid_idx)
            if cur is None or entry['fitness'] > cur['fitness']:
                best_per_cell[grid_idx] = entry

        if not best_per_cell:
            return

        pool_max = max(e['fitness'] for e in best_per_cell.values())
        self.global_max_target_val = max(self.global_max_target_val, pool_max)
        roi_cutoff = self.global_max_target_val - self.roi_threshold

        seeded = []
        for entry in best_per_cell.values():
            if entry['fitness'] >= roi_cutoff:
                seeded.append({
                    'point': entry['full_params'].copy(),
                    'target_val': entry['fitness'],
                })

        if not seeded:
            return

        seeded.sort(key=lambda x: x['target_val'], reverse=True)
        self.initial_maxima.extend(seeded)
        self.logger.info(
            f"--- Seeded {len(seeded)} initial_maxima from in-memory pool "
            f"(pool size: {len(self.global_solution_pool)}). "
            f"New global max: {self.global_max_target_val:.4e} ---"
        )


    def _initialize_from_warm_start_file(self, warm_start_file):
        """Seed initial_maxima from a previous run's sample file (skips initial opt)."""
        if not warm_start_file or not os.path.exists(warm_start_file):
            self.logger.info("  No warm-start file found or provided. Skipping warm start.")
            return

        self.logger.info(f"--- Initializing from warm-start file: {warm_start_file} ---")
        try:
            samples = read_samples(warm_start_file)
        except Exception as e:
            self.logger.info(f"  Warning: Could not read warm-start file. Error: {e}. Skipping.")
            return
        if samples.size == 0:
            self.logger.info("  Warm-start file contained no samples. Skipping.")
            return
        # Rows are [params..., logL, phase], with the derived values as
        # further columns if the run that wrote them had derived_names.
        # params and logL are read by position and the phase column is
        # ignored, so a run's own sample log round-trips.
        m = len(self.derived_names) if self.derived_names else 0
        widths = {self.dims + 2, self.dims + 2 + m}
        if samples.shape[1] not in widths:
            self.logger.info(
                f"  Warm-start file rows have width {samples.shape[1]}, expected "
                f"{' or '.join(str(w) for w in sorted(widths))} ([params..., logL, phase"
                f"{', derived...' if m else ''}]). Skipping."
            )
            return
        has_derived = m > 0 and samples.shape[1] == self.dims + 2 + m
        if self.derived_mode and not has_derived:
            self.logger.info("  The warm-start file holds no derived values, which a projection "
                             "over derived quantities needs to place its rows. Skipping.")
            return

        best_candidates = {}
        for sample_row in samples:
            params = sample_row[:self.dims]
            target_val = sample_row[self.dims]
            if not np.all((params >= self.bounds[:, 0]) & (params <= self.bounds[:, 1])):
                continue
            if has_derived:
                d = sample_row[self.dims + 2:]
                if np.all(np.isfinite(d)):
                    self._derived_cache[self._point_key(params)] = np.array(d, dtype=float)
                elif self.derived_mode:
                    continue
            grid_idx = self._get_grid_indices_from_point(params)
            if grid_idx is None:
                continue
            if grid_idx not in best_candidates or target_val > best_candidates[grid_idx]['target_val']:
                best_candidates[grid_idx] = {'params': params, 'target_val': target_val}

        if not best_candidates:
            self.logger.info("  No valid samples found in warm-start file for the current grid.")
            return

        warm_start_max_target_val = max(c['target_val'] for c in best_candidates.values())
        self.global_max_target_val = max(self.global_max_target_val, warm_start_max_target_val)
        roi_cutoff = self.global_max_target_val - self.roi_threshold

        warm_start_maxima = [
            {'point': c['params'], 'target_val': c['target_val']}
            for c in best_candidates.values()
            if c['target_val'] >= roi_cutoff
        ]
        warm_start_maxima.sort(key=lambda x: x['target_val'], reverse=True)
        self.initial_maxima.extend(warm_start_maxima)

        self.logger.info(f"--- Loaded {len(warm_start_maxima)} warm-start maxima from file. New Global Max: {self.global_max_target_val:.4e} ---")


    # --- Job Factory Methods (Master Only) ---

    def create_initial_points_eval_job(self, next_job_id):
        """Create a single job that evaluates every user-provided initial point.

        Returns an empty job list if there are no points or they have
        already been evaluated. As a Job, the evaluations are registered and
        pooled like any other.
        """
        from .jobs.initial_points_job import InitialPointEvalJob

        if (self.initial_points is None
                or self._initial_points_evaluated
                or len(self.initial_points) == 0):
            return [], next_job_id

        self.logger.info(
            f"--- Evaluating {len(self.initial_points)} user-provided initial points ---"
        )
        job = InitialPointEvalJob(
            job_id=next_job_id,
            sampler=self,
            points=self.initial_points,
        )
        return [job], next_job_id + 1

    def _make_initial_opt_job(self, next_job_id, start_point):
        """Build a single global-optimization L-BFGS-B job from a start point."""
        return LBFGSBJob(
            job_id=next_job_id,
            job_type='INITIAL_OPTIMIZATION',
            sampler=self,
            opt_dims=tuple(range(self.dims)),  # Global optimization
            start_params=start_point,          # Full vector
            grid_idx=None,                     # No grid anchor
            start_params_full=start_point,     # Full vector
            seed_history=None,
        )

    def resolve_initial_opt_batch_size(self, n_workers):
        """Number of initial-optimization runs to keep in flight for the rolling
        multistart, given ``n_workers`` available workers.

        ``basin_detection.batch_size`` overrides this. By default it is
        ``n_workers / fd_width``, where ``fd_width`` is the number of parallel
        evaluations in one gradient (one per dim, two for central differences).
        Fewer runs in flight lose less work when the stopping rule aborts them.
        Floored at 2, capped at ``n_workers`` and ``n_initial_optimizations``."""
        cap = self.n_initial_optimizations
        if self.basin_batch_size is not None:
            return max(1, min(int(self.basin_batch_size), cap))
        fd_width = self.dims * (2 if self.lbfgsb_gradient_method == 'central' else 1)
        auto = max(2, math.ceil(n_workers / max(fd_width, 1)))
        return max(1, min(auto, max(n_workers, 1), cap))

    def init_initial_opt_lhs(self, n_points):
        """Pre-generate the LHS start-point pool (sized to the hard cap) for the
        rolling multistart. Jobs consume points from it sequentially, so any
        prefix of the design is itself space-filling."""
        n_points = max(int(n_points), 1)
        lhs = LHS(d=self.dims, seed=np.random.randint(1e6, 1e12))
        unit_samples = lhs.random(n=n_points)
        self._initial_opt_start_points = (
            self.bounds[:, 0] + unit_samples * (self.bounds[:, 1] - self.bounds[:, 0])
        )
        self._initial_opt_lhs_idx = 0

    def start_initial_point_refinement(self):
        """Queue the evaluated ``initial_points`` as the start points of the
        global L-BFGS-B stage, best first. Returns their number, or 0 if there
        is nothing to refine (option off, done already, no finite point)."""
        if (not self.refine_initial_points or self._initial_points_refined
                or not self._initial_points_evaluated):
            return 0
        self._initial_points_refined = True
        values = self._initial_point_values
        order = [i for i in np.argsort(-values) if np.isfinite(values[i])]
        if not order:
            return 0
        self._initial_opt_start_points = np.asarray(self.initial_points, dtype=float)[order]
        self._initial_opt_lhs_idx = 0
        self._refine_best_before = float(values[order[0]])
        return len(order)

    def create_one_initial_optimization_job(self, next_job_id):
        """Single global L-BFGS-B job from the next pooled LHS start point."""
        if (self._initial_opt_start_points is None
                or self._initial_opt_lhs_idx >= len(self._initial_opt_start_points)):
            # Cap normally bounds consumption; refill defensively if exhausted.
            self.init_initial_opt_lhs(max(self.n_initial_optimizations, 1))
        start_point = self._initial_opt_start_points[self._initial_opt_lhs_idx]
        self._initial_opt_lhs_idx += 1
        return self._make_initial_opt_job(next_job_id, start_point), next_job_id + 1

    def register_initial_optimum(self, point, target_val):
        """Online single-linkage clustering of a converged global-opt endpoint.

        Merges into an existing registry entry when within ``basin_merge_tol``
        (RMS bounds-normalized parameter distance), otherwise registers a new
        distinct optimum. Returns True iff a new optimum was registered.
        """
        point = np.array(point, dtype=float)  # copy: stored in the registry
        span = self.bounds[:, 1] - self.bounds[:, 0]
        span = np.where(span > 0, span, 1.0)
        xnorm = (point - self.bounds[:, 0]) / span
        sqrt_d = np.sqrt(self.dims)

        for opt in self.initial_optima_registry:
            diff = xnorm - opt['point_norm']
            if self._has_periodic:
                # One period is 1 in these coordinates.
                diff[self._periodic_mask] -= np.round(diff[self._periodic_mask])
            dist = np.linalg.norm(diff) / sqrt_d
            if dist < self.basin_merge_tol:
                opt['count'] += 1
                if target_val > opt['target_val']:
                    opt['target_val'] = float(target_val)
                    opt['point'] = point
                    opt['point_norm'] = xnorm
                return False

        self.initial_optima_registry.append({
            'point': point,
            'point_norm': xnorm,
            'target_val': float(target_val),
            'count': 1,
        })
        return True

    def basin_detection_roi_stats(self):
        """(W, N_roi): distinct ROI-competitive optima and the number of starts
        that converged into them, using the *current* global max."""
        thresh = self.global_max_target_val - self.roi_threshold
        roi = [o for o in self.initial_optima_registry if o['target_val'] >= thresh]
        W = len(roi)
        n_roi = sum(o['count'] for o in roi)
        return W, n_roi

    def basin_detection_should_stop(self, n_completed):
        """Whether the rolling multistart should stop.

        The ``n_optima`` bounds come first: stop once ``max`` distinct optima
        are found (skipping the ``basin_min_starts`` floor), never before
        ``min`` are found. Otherwise, once ``n_completed`` reaches
        ``basin_min_starts``, apply the Boender-Rinnooy Kan rule: with ``W``
        distinct ROI optima over ``N`` ROI starts, stop once ``W**2/(N-W-1)``
        falls below ``basin_undiscovered_threshold``.
        """
        n_distinct = len(self.initial_optima_registry)

        # n_optima prior takes precedence (see docstring).
        if self.basin_min_optima is not None and n_distinct < self.basin_min_optima:
            return False
        if self.basin_max_optima is not None and n_distinct >= self.basin_max_optima:
            return True

        # Otherwise the Bayesian rule, gated by the min-starts floor.
        if n_completed < self.basin_min_starts:
            return False
        W, n_roi = self.basin_detection_roi_stats()
        if W < 1:
            return False
        denom = n_roi - W - 1
        if denom <= 0:
            return False
        expected_undiscovered = (W * W) / denom
        return expected_undiscovered < self.basin_undiscovered_threshold

    @staticmethod
    def _parse_n_optima(n_optima):
        """Parse the ``n_optima`` prior into ``(min, max)`` int bounds.

        Accepts ``None`` (no prior), an ``int`` (exact: both bounds equal), or
        a dict ``{'min': int, 'max': int}`` with either key optional. Returns
        ``(None, None)`` when no prior is given.
        """
        if n_optima is None:
            return None, None

        def _check(name, val):
            if val is None:
                return None
            if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or val < 1:
                raise ConfigurationError(
                    f"n_optima {name} must be a positive integer",
                    parameter="n_optima", value=n_optima,
                )
            return int(val)

        if isinstance(n_optima, dict):
            unknown = set(n_optima) - {'min', 'max'}
            if unknown:
                raise ConfigurationError(
                    f"n_optima dict has unknown keys {sorted(unknown)}; "
                    f"only 'min' and 'max' are allowed",
                    parameter="n_optima", value=n_optima,
                )
            lo = _check('min', n_optima.get('min'))
            hi = _check('max', n_optima.get('max'))
        else:
            lo = hi = _check('value', n_optima)

        if lo is not None and hi is not None and lo > hi:
            raise ConfigurationError(
                f"n_optima min ({lo}) must not exceed max ({hi})",
                parameter="n_optima", value=n_optima,
            )
        return lo, hi

    def create_activation_jobs(self, next_job_id):
        """Generates ActivationJobs for grid points near found maxima."""
        if not self.initial_maxima:
            self.logger.warning("Warning: No initial maxima found. Cannot create activation jobs.")
            return [], next_job_id

        jobs = []
        activation_job_created_for_grid_points = set()

        # Best maximum first: a cell near two maxima is warm-started from the
        # higher one, not from whichever start finished first.
        ordered = sorted(self.initial_maxima, key=lambda m: -m['target_val'])
        for maximum in ordered:
            point = maximum['point']
            grid_idx = self._get_grid_indices_from_point(point)

            if grid_idx is None or grid_idx in activation_job_created_for_grid_points:
                continue

            for neighbor_idx in self._get_valid_neighbors(grid_idx, include_center=True):
                if (neighbor_idx in activation_job_created_for_grid_points) or \
                   (neighbor_idx in self.population):
                    continue

                job = ActivationJob(
                    job_id=next_job_id,
                    sampler=self,
                    grid_idx=neighbor_idx,
                    warm_start_params=point[self.profiled_dims] # Warm start
                )
                jobs.append(job)
                activation_job_created_for_grid_points.add(neighbor_idx)
                self.pending_activation_indices.add(neighbor_idx)
                next_job_id += 1

        self.logger.info(f"--- Generating {len(jobs)} activation jobs ---")
        return jobs, next_job_id


    def needs_noise_estimate(self):
        """True if the automatic finite-difference step has not been set yet."""
        return (self.lbfgsb_fd_step == 'auto' and not self._noise_estimated
                and self.grad_func is None)

    def create_noise_estimate_job(self, next_job_id):
        """Job that measures the noise of the target and sets the
        finite-difference step. Base points are the user's initial points if
        there are any, otherwise Latin-hypercube points."""
        from .jobs.noise_job import NoiseEstimateJob

        if self.initial_points is not None and len(self.initial_points) > 0:
            base = np.asarray(self.initial_points, dtype=float)[:NOISE_BASE_POINTS]
        else:
            lhs = LHS(d=self.dims, seed=np.random.randint(1e6, 1e12))
            unit = lhs.random(n=NOISE_BASE_POINTS)
            base = self.bounds[:, 0] + unit * (self.bounds[:, 1] - self.bounds[:, 0])
        job = NoiseEstimateJob(next_job_id, self, base, LBFGSB_FD_STEP_MIN,
                               LBFGSB_FD_STEP_MAX, LBFGSB_FD_STEP_FALLBACK)
        return [job], next_job_id + 1

    def needs_periodic_check(self):
        """True if the target has not been compared at the bounds of the
        periodic parameters yet."""
        return self._has_periodic and not self._periodic_checked

    def create_periodic_check_job(self, next_job_id):
        """Job that compares the target at the two bounds of each periodic
        parameter. Base points as for the noise estimate."""
        from .jobs.periodic_check_job import PeriodicCheckJob

        if self.initial_points is not None and len(self.initial_points) > 0:
            base = np.asarray(self.initial_points, dtype=float)[:PERIODIC_CHECK_BASE_POINTS]
        else:
            lhs = LHS(d=self.dims, seed=np.random.randint(1e6, 1e12))
            unit = lhs.random(n=PERIODIC_CHECK_BASE_POINTS)
            base = self.bounds[:, 0] + unit * (self.bounds[:, 1] - self.bounds[:, 0])
        return [PeriodicCheckJob(next_job_id, self, base)], next_job_id + 1

    def lbfgsb_hessian_step_value(self):
        """Step of the second differences of a finite-difference Hessian, as a
        fraction of the bound extent. A second difference divides the noise by
        the step squared, so the step is the fourth root of the noise where
        that is known, and tied to the gradient step otherwise."""
        if self.lbfgsb_noise > 0.0:
            step = self.lbfgsb_noise ** 0.25
        else:
            step = 4.0 * math.sqrt(self.lbfgsb_fd_step_value)
        return min(max(step, LBFGSB_HESSIAN_STEP_MIN), LBFGSB_HESSIAN_STEP_MAX)

    def _lbfgsb_scales(self, job_type):
        return (self._lbfgsb_global_scales if job_type == 'INITIAL_OPTIMIZATION'
                else self._lbfgsb_cell_scales)

    def lbfgsb_scale_hint(self, job_type):
        """Curvature scale for a run that has no curvature pairs of its own:
        the median of the scales accepted by finished runs of the same kind
        (global start or cell), or None if there are none yet."""
        scales = self._lbfgsb_scales(job_type)
        return float(np.median(scales)) if scales else None

    def note_lbfgsb_scale(self, job_type, gamma):
        """Record the last curvature scale of a finished run."""
        self._lbfgsb_scales(job_type).append(gamma)

    def _neighbor_history(self, grid_idx):
        """Curvature pairs of the best finished neighbour, or None.

        One grid step away the Hessian of the profiled block is nearly the
        same, so the pairs let a new cell start with a scaled step.
        """
        best_state = None
        best_fitness = -np.inf
        for neighbor_idx in self._get_valid_neighbors(grid_idx):
            st = self.population.get(neighbor_idx)
            if (st is not None and st['status'] == 'done'
                    and st.get('optimizer_state')
                    and (st['optimizer_state']['s']
                         or st['optimizer_state'].get('Hinv') is not None)
                    and st['best_fitness'] > best_fitness):
                best_fitness = st['best_fitness']
                best_state = st
        return None if best_state is None else best_state['optimizer_state']

    def create_lbfgsb_job_for_active_cell(self, grid_idx, next_job_id):
        """L-BFGS-B job for one active grid point of an ``'lbfgsb'``
        projection, or None if it needs none (not active, or nothing to
        profile).

        Returns ``(job_or_None, next_job_id)``.
        """
        state = self.population.get(grid_idx)
        if state is None or state['status'] != 'active':
            return None, next_job_id

        if self.direct_eval_mode or self.n_prof_dims == 0:
            state['status'] = 'done'
            return None, next_job_id

        state['status'] = 'LBFGSB_queued'
        best_ind_idx = np.argmax(state['fitnesses'])
        start_params_partial = state['profiled_params'][best_ind_idx]
        start_fitness = state['fitnesses'][best_ind_idx]
        start_params_full = self._construct_params(grid_idx, start_params_partial)

        job = LBFGSBJob(
            job_id=next_job_id,
            job_type='LBFGSB_LOOP',
            sampler=self,
            opt_dims=tuple(self.profiled_dims),
            start_params=start_params_partial,
            grid_idx=grid_idx,
            start_params_full=start_params_full,
            seed_history=self._neighbor_history(grid_idx),
            start_fitness=start_fitness,
        )
        return job, next_job_id + 1

    def create_lbfgsb_loop_jobs(self, next_job_id):
        """One L-BFGS-B job per active grid point, for the LBFGSB_LOOP stage."""
        jobs = []
        for grid_idx in list(self.population):
            job, next_job_id = self.create_lbfgsb_job_for_active_cell(grid_idx, next_job_id)
            if job is not None:
                jobs.append(job)
        return jobs, next_job_id


    def create_refinement_lbfgsb_jobs(self, next_job_id):
        """Refinement jobs for fine-grid points, starting from interpolated coarse params.

        Pre-screens coarse cells via interpolation: a cell is processed if
        any fine point within it is predicted to fall inside the ROI.
        Returns ActivationJobs when ``refinement_direct_eval`` is True,
        otherwise LBFGSBJobs.
        """
        if not self.is_refinement_run or self.refinement_interpolator is None:
            self.logger.warning("Warning: create_refinement_lbfgsb_jobs called but not in refinement mode.")
            return [], next_job_id

        jobs = []
        lbfgsb_job_created_for_grid_points = set()

        # Find all transferred coarse grid points within ROI
        roi_cutoff = self.global_max_target_val - self.roi_threshold
        transferred_points = []

        for coarse_idx, solution in self.coarse_grid_solution['solutions'].items():
            if solution['likelihood'] >= roi_cutoff:
                fine_idx = self._map_coarse_to_fine_index(coarse_idx, self.grid_refinement_factor)
                if all(0 <= i < s for i, s in zip(fine_idx, self.grid_shape)):
                    transferred_points.append(fine_idx)

        self.logger.info(f"--- Creating refinement LBFGSB jobs from {len(transferred_points)} transferred points ---")

        if not transferred_points:
            self.logger.info("--- No transferred points found. No refinement jobs created. ---")
            return jobs, next_job_id

        # Pre-screen coarse cells by the interpolated likelihood of their fine points.
        self.logger.info("--- Performing interpolation-based pre-screening of coarse cells ---")

        coarse_cells_to_process = set()
        n_cells_screened = 0
        n_cells_accepted = 0

        for coarse_idx, solution in self.coarse_grid_solution['solutions'].items():
            n_cells_screened += 1

            # Check if the coarse point itself is in ROI (fast path)
            if solution['likelihood'] >= roi_cutoff:
                coarse_cells_to_process.add(coarse_idx)
                n_cells_accepted += 1
                continue

            # Coarse point outside the ROI: check the fine points of its cell.
            fine_start = tuple(ci * self.grid_refinement_factor for ci in coarse_idx)
            fine_end = tuple((ci + 1) * self.grid_refinement_factor for ci in coarse_idx)
            fine_start = tuple(max(0, fs) for fs in fine_start)
            fine_end = tuple(min(fe, self.grid_shape[i] - 1) for i, fe in enumerate(fine_end))

            # Check all fine points in this cell
            cell_has_roi_point = False
            ranges = [range(fine_start[i], fine_end[i] + 1) for i in range(self.n_proj_dims)]

            for fine_idx in itertools.product(*ranges):
                # Skip coarse grid points (already checked above)
                if self._is_coarse_grid_point(fine_idx, self.grid_refinement_factor):
                    continue

                # Get grid coordinates and interpolate likelihood
                grid_coords = self._get_grid_coords_from_indices(fine_idx)
                try:
                    interpolated_likelihood = self.refinement_interpolator.get_interpolated_likelihood(grid_coords)

                    # Check if interpolated likelihood suggests this point is in ROI
                    if not np.isnan(interpolated_likelihood) and interpolated_likelihood >= roi_cutoff:
                        cell_has_roi_point = True
                        break
                except Exception as e:
                    # Include the cell if interpolation fails.
                    self.logger.debug(f"Interpolation failed for fine point {fine_idx}: {e}")
                    cell_has_roi_point = True
                    break

            if cell_has_roi_point:
                coarse_cells_to_process.add(coarse_idx)
                n_cells_accepted += 1

        self.logger.info(f"--- Pre-screening complete: {n_cells_accepted}/{n_cells_screened} coarse cells selected for processing ---")

        # A job for every fine point of the selected cells. Coarse point
        # (ci, cj) spans the fine cell (ci*RF, cj*RF) to ((ci+1)*RF, (cj+1)*RF).
        for coarse_idx in coarse_cells_to_process:
            fine_start = tuple(ci * self.grid_refinement_factor for ci in coarse_idx)
            fine_end = tuple((ci + 1) * self.grid_refinement_factor for ci in coarse_idx)

            # Ensure cell boundaries are within fine grid bounds
            fine_start = tuple(max(0, fs) for fs in fine_start)
            fine_end = tuple(min(fe, self.grid_shape[i] - 1) for i, fe in enumerate(fine_end))

            # Iterate through all points in this cell
            ranges = [range(fine_start[i], fine_end[i] + 1) for i in range(self.n_proj_dims)]
            for fine_idx in itertools.product(*ranges):
                # Skip coarse grid points (already transferred)
                if self._is_coarse_grid_point(fine_idx, self.grid_refinement_factor):
                    continue

                # Skip if already processed
                if fine_idx in lbfgsb_job_created_for_grid_points:
                    continue

                # No profiled parameters: one ActivationJob evaluation per
                # point. An LBFGSBJob with no opt dims would hang the master
                # (start() returns no tasks but the job stays active).
                if self.direct_eval_mode:
                    job = ActivationJob(
                        job_id=next_job_id,
                        sampler=self,
                        grid_idx=fine_idx,
                        warm_start_params=None,
                    )
                    jobs.append(job)
                    lbfgsb_job_created_for_grid_points.add(fine_idx)
                    next_job_id += 1
                    continue

                # Get candidate parameters (using clustering if available)
                grid_coords = self._get_grid_coords_from_indices(fine_idx)
                candidates = self._get_refined_initialization_candidates(grid_coords)
                if len(candidates) == 0:
                    continue

                # refinement_direct_eval with several candidates: evaluate all,
                # keep the best.
                if self.refinement_direct_eval and len(candidates) > 1:
                    # Create a special multi-candidate evaluation job
                    all_prof_params = []
                    all_full_params = []

                    for candidate in candidates:
                        prof_params = candidate['profiled_params']
                        if prof_params is None:
                            prof_params = np.array([])
                        elif np.any(np.isnan(prof_params)):
                            continue

                        full_params = self._construct_params(fine_idx, prof_params)
                        all_prof_params.append(prof_params)
                        all_full_params.append(full_params)

                    if len(all_prof_params) == 0:
                        continue

                    # Create ActivationJob that evaluates all candidates
                    job = ActivationJob(
                        job_id=next_job_id,
                        sampler=self,
                        grid_idx=fine_idx,
                        warm_start_params=all_prof_params[0],
                        mark_done=True
                    )
                    # Evaluate the candidates instead of the default population.
                    job.pop_size = len(all_prof_params)
                    job.all_profiled_params = np.array(all_prof_params)
                    job.all_full_params = all_full_params
                    job.fitnesses = np.full(len(all_prof_params), -np.inf)
                    job.evals_remaining = len(all_prof_params)

                    jobs.append(job)
                    lbfgsb_job_created_for_grid_points.add(fine_idx)
                    next_job_id += 1

                else:
                    # Single candidate or optimization mode: use first candidate
                    candidate = candidates[0]
                    start_params_partial = candidate['profiled_params']
                    if start_params_partial is None:
                        start_params_partial = np.array([])
                    elif np.any(np.isnan(start_params_partial)):
                        continue

                    # Construct full parameter vector
                    start_params_full = self._construct_params(fine_idx, start_params_partial)

                    # Create job based on refinement mode
                    if self.refinement_direct_eval:
                        # Direct evaluation mode with single candidate
                        job = ActivationJob(
                            job_id=next_job_id,
                            sampler=self,
                            grid_idx=fine_idx,
                            warm_start_params=start_params_partial,
                            mark_done=True
                        )
                        # A single evaluation.
                        job.pop_size = 1
                        job.all_profiled_params = np.array([start_params_partial])
                        job.all_full_params = [start_params_full]
                        job.fitnesses = np.full(1, -np.inf)
                        job.evals_remaining = 1
                    else:
                        # Optimization mode: create L-BFGS-B refinement job
                        job = LBFGSBJob(
                            job_id=next_job_id,
                            job_type='REFINEMENT_LBFGSB',
                            sampler=self,
                            opt_dims=tuple(self.profiled_dims),
                            start_params=start_params_partial,
                            grid_idx=fine_idx,
                            start_params_full=start_params_full,
                            seed_history=None,
                            start_fitness=-np.inf
                        )
                    jobs.append(job)
                    lbfgsb_job_created_for_grid_points.add(fine_idx)
                    next_job_id += 1

        # Count multi-candidate jobs
        n_multi_candidate = sum(1 for job in jobs if hasattr(job, 'pop_size') and job.pop_size > 1)
        n_single_candidate = len(jobs) - n_multi_candidate

        if self.direct_eval_mode:
            # In direct_eval_mode the per-point jobs only evaluate the target.
            opt_method = "direct evaluation"
        elif self.refinement_direct_eval:
            opt_method = "direct evaluation"
            if n_multi_candidate > 0:
                self.logger.info(f"--- Multi-candidate evaluations: {n_multi_candidate} grid points with multiple clusters ---")
                self.logger.info(f"--- Single-candidate evaluations: {n_single_candidate} grid points ---")
        else:
            opt_method = "LBFGSB"
        self.logger.info(f"--- Generating {len(jobs)} refinement {opt_method} jobs ---")
        return jobs, next_job_id


    def _is_de_skippable(self, grid_idx):
        """True if ``grid_idx``'s in-population neighbours agree on the profiled
        argmax, so the cell can confirm convergence on a reduced DE window.

        Uses the neighbours' stored best profiled parameters; no target
        evaluations. False with fewer than two neighbours.
        """
        if self.n_prof_dims == 0:
            return False

        # If a random or pool seed beat the neighbour warm start at activation,
        # a better inner mode is nearby: keep DE.
        if not self.population[grid_idx].get('warm_start_best', False):
            return False

        neigh_phis = [
            self._best_profiled_params(n_idx)
            for n_idx in self._get_valid_neighbors(grid_idx)
            if n_idx in self.population
        ]
        if len(neigh_phis) < 2:
            return False

        phis = np.asarray(neigh_phis)
        if self._has_periodic:
            # Values on either side of a periodic bound count as close.
            phis = phis[0] + self._param_delta(phis, phis[0], self.profiled_dims)
        extent = self._profiled_extent()
        # Normalised spread: largest per-dim deviation from the neighbour mean.
        spread = float(np.max(np.abs(phis - phis.mean(axis=0)) / extent))
        return spread < SKIP_DE_PHI_SPREAD

    def create_de_generation_jobs(self, next_job_id):
        """One DEGridPointJob per active grid point, for one generation."""
        active = [idx for idx, state in self.population.items() if state['status'] == 'active']

        if not active:
            self.logger.info("All active points have converged. Ending DE phase.")
            return [], next_job_id

        if len(self.population) < 4:
            self.logger.info("Not enough activated points (<4) to perform DE. Waiting.")
            return [], next_job_id

        # Parent pool: the best member of every activated grid point, best
        # first. Its leading pbest_fraction is the p-best archive.
        parent_pool = []
        for state in self.population.values():
            best_idx = np.argmax(state['fitnesses'])
            parent_pool.append({
                'profiled_params': state['profiled_params'][best_idx],
                'fitness': state['fitnesses'][best_idx]
            })
        parent_pool.sort(key=lambda p: p['fitness'], reverse=True)
        pbest_size = max(1, int(len(parent_pool) * self.pbest_fraction))
        pbest_archive = parent_pool[:pbest_size]

        jobs = []
        for grid_idx in active:
            state = self.population[grid_idx]
            # allow_early_DE_exit: a fresh, skip-eligible cell takes a one-
            # generation window (set here) then the polish, not the full one.
            if (self.de_allow_early_DE_exit
                    and len(state['improvement_history']) == 0
                    and state.get('conv_window') is None
                    and self._is_de_skippable(grid_idx)):
                state['conv_window'] = SKIP_DE_WINDOW
                self.de_cells_skipped += 1

            jobs.append(DEGridPointJob(
                job_id=next_job_id,
                sampler=self,
                grid_idx=grid_idx,
                parent_pool=parent_pool,
                pbest_archive=pbest_archive,
            ))
            next_job_id += 1

        return jobs, next_job_id

    def create_LBFGSB_job_for_point(self, grid_idx, next_job_id):
        """Spawn an L-BFGS-B polish job for a single converged grid point."""
        if self.direct_eval_mode or self.n_prof_dims == 0:
            state = self.population.get(grid_idx)
            if state:
                state['status'] = 'done'
            return None

        state = self.population.get(grid_idx)
        if not state or state['status'] == 'LBFGSB_queued':
            return None

        state['status'] = 'LBFGSB_queued'
        best_ind_idx = np.argmax(state['fitnesses'])
        start_params_partial = state['profiled_params'][best_ind_idx]
        start_fitness = state['fitnesses'][best_ind_idx]
        start_params_full = self._construct_params(grid_idx, start_params_partial)
        seed_history = state.get('optimizer_state')

        job = LBFGSBJob(
            job_id=next_job_id,
            job_type='LBFGSB',
            sampler=self,
            opt_dims=tuple(self.profiled_dims),
            start_params=start_params_partial,
            grid_idx=grid_idx,
            start_params_full=start_params_full,
            seed_history=seed_history,
            start_fitness=start_fitness,
        )
        return (job, next_job_id + 1)

    def confirm_ahead_cells(self, grid_idx):
        """Called when ``grid_idx`` has a new value. If it lies inside the
        region of interest, it and its neighbours stop being cells activated
        ahead. Returns the cells this changed."""
        state = self.population.get(grid_idx)
        if state is None or state['best_fitness'] <= self.global_max_target_val - self.roi_threshold:
            return []
        confirmed = [c for c in self._get_valid_neighbors(grid_idx, include_center=True)
                     if c in self.ahead_cells]
        self.ahead_cells.difference_update(confirmed)
        return confirmed

    def drop_ahead_cells(self):
        """Remove the cells activated ahead that were never confirmed.
        Returns how many there were."""
        n = len(self.ahead_cells)
        for idx in self.ahead_cells:
            self.population.pop(idx, None)
            self.pending_activation_indices.discard(idx)
        self.ahead_cells = set()
        return n

    def _cells_within(self, grid_idx, depth):
        """In-bounds cells at Chebyshev distance 1..depth from ``grid_idx``,
        nearest first."""
        if self._has_periodic_projection_dim():
            # The zero offset is the copy of a point on a periodic bound.
            offsets = [(0,) * self.n_proj_dims] + _offsets_within(self.n_proj_dims, depth)
            return self._cells_at_offsets(grid_idx, offsets)
        cells = []
        for offset in _offsets_within(self.n_proj_dims, depth):
            idx = tuple(int(i + o) for i, o in zip(grid_idx, offset))
            if all(0 <= i < s for i, s in zip(idx, self.grid_shape)):
                cells.append(idx)
        return cells

    def create_dynamic_activation_jobs(self, next_job_id, around=None, depth=1):
        """ActivationJobs for un-activated neighbors of high-likelihood grid points.

        `around` limits the search to the given grid points (used when a
        single cell has just finished); by default every cell is considered.
        `depth` is the Chebyshev distance up to which cells are activated: 1
        is the neighbours. A cell further out has no activated neighbour to
        start from and takes the profiled parameters of the cell that
        activates it.
        """
        new_jobs = []
        roi_cutoff = self.global_max_target_val - self.roi_threshold

        # Iterate over a copy as population might be modified
        candidates = self.population.keys() if around is None else [
            idx for idx in around if idx in self.population]
        active_points_in_roi = [
            idx for idx in candidates
            if self.population[idx]['best_fitness'] > roi_cutoff
        ]

        for grid_idx in active_points_in_roi:
            targets = (self._get_valid_neighbors(grid_idx) if depth <= 1
                       else self._cells_within(grid_idx, depth))
            for neighbor_idx in targets:
                if neighbor_idx not in self.population and neighbor_idx not in self.pending_activation_indices:

                    # Warm start from the best activated cell next to the new one.
                    best_warm_start_params = None
                    best_warm_start_fitness = -np.inf

                    for potential_source_idx in self._get_valid_neighbors(neighbor_idx, include_center=True):
                        if potential_source_idx in self.population:
                            source_state = self.population[potential_source_idx]
                            if source_state['best_fitness'] > best_warm_start_fitness:
                                best_warm_start_fitness = source_state['best_fitness']
                                source_best_idx = np.argmax(source_state['fitnesses'])
                                best_warm_start_params = source_state['profiled_params'][source_best_idx]

                    if best_warm_start_params is None:
                        origin = self.population[grid_idx]
                        best_warm_start_params = origin['profiled_params'][np.argmax(origin['fitnesses'])]

                    # Not a neighbour of a cell known to be inside the region
                    # of interest: activated ahead.
                    if best_warm_start_fitness <= roi_cutoff:
                        self.ahead_cells.add(neighbor_idx)

                    job = ActivationJob(
                        job_id=next_job_id,
                        sampler=self,
                        grid_idx=neighbor_idx,
                        warm_start_params=best_warm_start_params
                    )
                    new_jobs.append(job)
                    self.pending_activation_indices.add(neighbor_idx)
                    next_job_id += 1

        return new_jobs, next_job_id

    def _best_profiled_params(self, grid_idx):
        """Return the best-fitness profiled-params vector at a grid cell."""
        state = self.population[grid_idx]
        return state['profiled_params'][int(np.argmax(state['fitnesses']))]

    def _stray_best(self, grid_idx, min_gain):
        """Derived projection: ``(value, point)`` of the best evaluation
        inside the cell if it is not the point the cell's own jobs ended on
        and no run has started from it. None otherwise.

        Every evaluation is booked into the cell it falls in, so a cell's
        value can come from a job of another cell. Nothing has then been
        optimised from that point, and the neighbours are handed the point
        the cell's own jobs ended on."""
        if not self.derived_mode:
            return None
        rec = self.derived_cell_best.get(grid_idx)
        state = self.population[grid_idx]
        if rec is None or rec[0] <= state.get('stray_best_tried', -np.inf) + min_gain:
            return None
        own = state['profiled_params'][int(np.argmax(state['fitnesses']))]
        point = rec[1][self.profiled_dims]
        apart = np.linalg.norm(self._param_delta(point, own, self.profiled_dims)
                               / self._profiled_extent())
        return (rec[0], point) if apart > RECHECK_DISTINCT else None

    def _profiled_extent(self):
        """Per-profiled-dim bounds extent (positive, floored to 1.0)."""
        ext = self.bounds[self.profiled_dims, 1] - self.bounds[self.profiled_dims, 0]
        return np.where(ext > 0, ext, 1.0)

    def _jump_thresholds(self):
        """Per profiled parameter, the difference between two neighbouring
        grid points above which they count as holding different optima, as a
        fraction of the bound extent. Taken from the differences over all
        pairs of neighbours with one inside the region of interest: median
        + ``PATCHING_JUMP_K`` MAD, at least ``PATCHING_JUMP_FLOOR``. None if
        there is no such pair.
        """
        roi_cutoff = self.global_max_target_val - self.roi_threshold
        extent = self._profiled_extent()
        diffs = []
        for idx, state in self.population.items():
            own = self._best_profiled_params(idx)
            for n in self._get_valid_neighbors(idx):
                # each pair once
                if n not in self.population or tuple(n) <= tuple(idx):
                    continue
                if max(state['best_fitness'], self.population[n]['best_fitness']) < roi_cutoff:
                    continue
                delta = self._param_delta(self._best_profiled_params(n), own, self.profiled_dims)
                diffs.append(np.abs(delta) / extent)
        if not diffs:
            return None
        diffs = np.array(diffs)
        med = np.median(diffs, axis=0)
        mad = np.median(np.abs(diffs - med), axis=0)
        return np.maximum(med + PATCHING_JUMP_K * 1.4826 * mad, PATCHING_JUMP_FLOOR)

    def _is_jump(self, idx_a, idx_b, thresholds, steps=1):
        """True if the profiled parameters of two grid points differ by more
        than ``thresholds`` in some parameter. For grid points ``steps`` grid
        steps apart the thresholds are multiplied by ``steps``: that far the
        parameters of one optimum can differ by as much."""
        delta = self._param_delta(self._best_profiled_params(idx_a),
                                  self._best_profiled_params(idx_b), self.profiled_dims)
        return bool(np.any(np.abs(delta) / self._profiled_extent() > steps * thresholds))

    def _patching_sources(self, grid_idx, thresholds, within):
        """Grid points whose profiled parameters are tested at ``grid_idx``.

        ``within`` holds the grid points to choose from, as
        ``{grid point: grid steps from grid_idx}``.

        The highest of those one step away, if it is higher than the grid
        point: this catches a grid point whose own optimisation ended early.
        And one grid point for each different optimum held across a jump,
        whatever its value: at the border between two optima the highest
        neighbour is the uphill one, which mostly holds the same optimum as
        the grid point.
        """
        def value(n):
            return self.population[n]['best_fitness']

        chosen = []
        neighbors = [n for n, steps in within.items() if steps == 1]
        if neighbors:
            top = max(neighbors, key=value)
            if value(top) > value(grid_idx):
                chosen.append(top)
        if thresholds is not None:
            # Across a jump, nearest first: fewer steps, then along an axis
            # before the diagonal, then by value.
            across = [n for n, steps in within.items()
                      if self._is_jump(n, grid_idx, thresholds, steps)]
            across.sort(key=lambda n: (within[n], sum(a != b for a, b in zip(n, grid_idx)),
                                       -value(n)))
            for n in across:
                # One per optimum. Two neighbours of the grid point are
                # compared as neighbours, so that every test made without
                # the look-ahead is still made. Otherwise the two are at
                # most the sum of their steps apart.
                if all(self._is_jump(n, c, thresholds,
                                     1 if within[n] == within[c] == 1 else within[n] + within[c])
                       for c in chosen):
                    chosen.append(n)
        return chosen

    def patching_look_ahead(self):
        """How many grid steps from an updated grid point its parameters are
        tested in the patching waves after the first."""
        return PATCHING_LOOK_AHEAD.get(self.n_proj_dims, PATCHING_LOOK_AHEAD_DEFAULT)

    def patching_wave_cap(self):
        """Largest number of patching waves: ``max_patching_waves`` if set,
        else the largest number of grid points along a projection dimension."""
        if self.max_patching_waves is not None:
            return self.max_patching_waves
        return max(self.grid_shape)

    def cells_activated_since(self, before):
        """The grid points activated since ``before`` (a set of grid points)
        was taken, and their activated neighbours."""
        cells = {}
        for idx in self.population:
            if idx not in before:
                cells[idx] = None
                for n in self._get_valid_neighbors(idx):
                    if n in self.population:
                        cells[n] = None
        return set(cells)

    def create_patching_wave_jobs(self, wave_number, updated_points_last_wave, next_job_id,
                                  only=None):
        """Patching test jobs for one wave.

        Each job evaluates the profiled parameters of another grid point at a
        grid point (see ``_patching_sources`` for the ones chosen).
        Wave 0: every grid point inside the region of interest, and those
        outside it with most of their neighbours inside or with a neighbour
        inside across a jump. Each is tested with the parameters of its
        neighbours.
        Wave 1+: the grid points up to ``patching_look_ahead()`` steps from
        one updated in the previous wave, tested with the parameters of the
        updated ones. Beyond one step only across a jump: the look-ahead is
        there to move the border between two optima faster than one grid
        point per wave.

        ``only`` restricts wave 0 to the given grid points.
        """
        from .jobs.patching_test_job import PatchingTestJob

        # The thresholds of the first wave serve the later ones.
        if wave_number == 0 or self._patching_jump_thresholds is None:
            self._patching_jump_thresholds = self._jump_thresholds()
        thresholds = self._patching_jump_thresholds

        # {grid point to test: {grid point to take parameters from: steps apart}}
        tests = {}
        if wave_number == 0:
            roi_cutoff = self.global_max_target_val - self.roi_threshold
            for idx, state in self.population.items():
                if only is not None and idx not in only:
                    continue
                neighbors = [n for n in self._get_valid_neighbors(idx) if n in self.population]
                if state['best_fitness'] < roi_cutoff:
                    inside = [n for n in neighbors
                              if self.population[n]['best_fitness'] >= roi_cutoff]
                    if not inside:
                        continue
                    if not (len(inside) / len(neighbors) > 0.5
                            or (thresholds is not None
                                and any(self._is_jump(n, idx, thresholds) for n in inside))):
                        continue
                tests[idx] = dict.fromkeys(neighbors, 1)
        else:
            look_ahead = self.patching_look_ahead()
            for updated_idx in updated_points_last_wave:
                for steps in range(1, look_ahead + 1):
                    for idx in self._cells_within(updated_idx, steps):
                        if idx in self.population:
                            # the first time a grid point turns up is the nearest
                            tests.setdefault(idx, {}).setdefault(updated_idx, steps)

        jobs = []
        if wave_number == 0 and self.derived_mode:
            # A cell whose value another job found is optimised from that point.
            min_gain = max(self.lbfgsb_cell_ftol, 4.0 * self.lbfgsb_noise)
            roi_cutoff = self.global_max_target_val - self.roi_threshold
            for grid_idx in self.population:
                if only is not None and grid_idx not in only:
                    continue
                stray = self._stray_best(grid_idx, min_gain)
                if stray is not None and stray[0] >= roi_cutoff:
                    self.population[grid_idx]['stray_best_tried'] = stray[0]
                    jobs.append(PatchingTestJob(next_job_id, self, grid_idx, np.array(stray[1]),
                                                wave_number, known_fitness=stray[0]))
                    next_job_id += 1
        for grid_idx, within in tests.items():
            for source_idx in self._patching_sources(grid_idx, thresholds, within):
                jobs.append(PatchingTestJob(
                    job_id=next_job_id,
                    sampler=self,
                    grid_idx=grid_idx,
                    test_profiled_params=np.array(self._seed_for_cell(
                        source_idx, self._best_profiled_params(source_idx), grid_idx)),
                    wave_number=wave_number,
                ))
                next_job_id += 1

        self.logger.info(f"--- Patching Wave {wave_number}: {len(jobs)} tests at "
                         f"{len(tests)} grid points ---")
        return jobs, next_job_id

    # --- Recheck of a projection over derived quantities ---------------------

    def derived_recheck_min_gain(self):
        """Gain over a cell's value above which the recheck polishes a seed."""
        return max(RECHECK_MIN_GAIN, 4.0 * self.lbfgsb_noise)

    def _derived_recheck_cells(self, wave_number, updated_points_last_wave, only=None):
        """Cells a recheck wave looks at. Wave 0: every cell inside the
        region of interest, highest first (those in ``only``, if given).
        Later waves: the neighbours of the cells the previous wave updated.

        A cell can hold several optima. A run of cells that follow the lower
        one shows no jump between neighbours for patching to find."""
        if wave_number > 0:
            cells = {}
            for updated_idx in updated_points_last_wave or []:
                for n in self._get_valid_neighbors(updated_idx):
                    if n in self.population:
                        cells[n] = None
            return list(cells)
        roi_cutoff = self.global_max_target_val - self.roi_threshold
        return sorted((idx for idx, st in self.population.items()
                       if st['best_fitness'] >= roi_cutoff and (only is None or idx in only)),
                      key=lambda i: -self.population[i]['best_fitness'])

    def _derived_recheck_seeds(self, grid_idx):
        """Candidate points for cell ``grid_idx``, each moved into the cell:
        its own, those of its highest neighbours and of the highest cells up
        to ``RECHECK_RING`` grid steps away, and pool points near the cell."""
        extent = self._profiled_extent()
        seeds = []

        def _add(vec):
            v = np.asarray(vec, dtype=float)
            if not np.all(np.isfinite(v)):
                return
            for existing in seeds:
                if np.linalg.norm(self._param_delta(v, existing, self.profiled_dims)
                                  / extent) < RECHECK_SAME_SEED:
                    return
            seeds.append(v.copy())

        def _highest(cells, k):
            cells = sorted((n for n in cells if n in self.population),
                           key=lambda n: -self.population[n]['best_fitness'])
            for n in cells[:k]:
                _add(self._seed_for_cell(n, self._best_profiled_params(n), grid_idx))

        _add(self._best_profiled_params(grid_idx))
        neighbors = set(self._get_valid_neighbors(grid_idx))
        _highest(neighbors, RECHECK_NEIGHBOUR_SEEDS)
        _highest([c for c in self._cells_within(grid_idx, RECHECK_RING) if c not in neighbors],
                 RECHECK_RING_SEEDS)
        pool_seeds = self._sample_proximity_from_global_pool(
            RECHECK_POOL_SEEDS, self._get_grid_coords_from_indices(grid_idx))
        if pool_seeds is not None:
            for seed in pool_seeds:
                _add(self._seed_for_cell(None, seed, grid_idx))
        return seeds

    def create_derived_recheck_jobs(self, wave_number, updated_points_last_wave, next_job_id,
                                    only=None):
        """Recheck jobs for one wave (see ``_derived_recheck_cells``)."""
        from .jobs.derived_recheck_job import DerivedRecheckJob

        jobs = []
        for grid_idx in self._derived_recheck_cells(wave_number, updated_points_last_wave, only):
            seeds = self._derived_recheck_seeds(grid_idx)
            if len(seeds) <= 1:
                continue          # only the cell's own point: nothing to test
            jobs.append(DerivedRecheckJob(
                job_id=next_job_id,
                sampler=self,
                grid_idx=grid_idx,
                candidate_seeds=seeds,
                wave_number=wave_number,
            ))
            next_job_id += 1
        self.logger.info(f"--- Recheck Wave {wave_number}: {len(jobs)} grid points ---")
        return jobs, next_job_id
