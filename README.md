# paraprof

[![Python Version](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**paraprof** is an MPI-parallelised algorithm for computing profile likelihood projections – or more generally for mapping out low-dimensional projections of a target function by optimizing over the remaining dimensions.

First an initial global optimization identifies promising starting points. These starting points are used to activate initial grid points in the user-selected projection space. At each active grid point the remaining parameters are profiled (optimized) out using differential evolution (DE) and/or L-BFGS-B. If the optimized target value for a grid point meets the user-set threshold, the neighboring grid points are activated. This way the set of optimized grid points dynamically expands to cover the full region of interest, e.g. the high-likelihood region. Information from already converged grid points is communicated to neighboring grid points for faster convergence.


<p align="center">
  <img src="examples/example_plots/animation/paraprof_rosenbrock_himmelblau_4D.gif" alt="ParaProf scanning the 4D Rosenbrock and 4D Himmelblau log-likelihoods" width="600"/>
</p>

## Installation

```bash
pip install git+https://github.com/anderkve/paraprof.git
```

Optional extras: `pip install -e ".[viz]"`, `".[dev]"`, or `".[all]"`.

Requires Python 3.10+, NumPy, SciPy, and mpi4py (with an MPI implementation like OpenMPI or MPICH). Matplotlib and scikit-learn are optional.


## Example output

Below are 1D and 2D projections of three 4D test functions used as example log-likelihood functions. Dimensions not shown on the axes are profiled out. The white star marks the best-fit point; the contours are 68% and 95% confidence regions (assuming Wilks' theorem). Plots come from `examples/run_showcase_scan.py` followed by `examples/make_showcase_plots.py`.

<p align="center">
  <img src="examples/example_plots/showcase/himmelblau_4d_1d.png" alt="Himmelblau 4D 1D profile for x0" width="300"/>
  <img src="examples/example_plots/showcase/himmelblau_4d_2d_a.png" alt="Himmelblau 4D 2D profile for (x0, x1)" width="240"/>
  <img src="examples/example_plots/showcase/himmelblau_4d_2d_b.png" alt="Himmelblau 4D 2D profile for (x0, x2)" width="240"/>
</p>

Himmelblau 4D: 264,617 target-function evaluations across all three projections.

<p align="center">
  <img src="examples/example_plots/showcase/rosenbrock_4d_1d.png" alt="Rosenbrock 4D 1D profile for x0" width="300"/>
  <img src="examples/example_plots/showcase/rosenbrock_4d_2d_a.png" alt="Rosenbrock 4D 2D profile for (x0, x1)" width="240"/>
  <img src="examples/example_plots/showcase/rosenbrock_4d_2d_b.png" alt="Rosenbrock 4D 2D profile for (x1, x3)" width="240"/>
</p>

Rosenbrock 4D: 63,904 evaluations.

<p align="center">
  <img src="examples/example_plots/showcase/levy_4d_1d.png" alt="Levy 4D 1D profile for x0" width="300"/>
  <img src="examples/example_plots/showcase/levy_4d_2d_a.png" alt="Levy 4D 2D profile for (x0, x1)" width="240"/>
  <img src="examples/example_plots/showcase/levy_4d_2d_b.png" alt="Levy 4D 2D profile for (x0, x3)" width="240"/>
</p>

Levy 4D: 117,757 evaluations. The last dimension uses `sin(2π·w₃)` rather than `sin(π·w + 1)`, so the (x₀, x₃) projection has denser horizontal ridges than (x₀, x₁).


## Quick start

```python
from mpi4py import MPI
from paraprof import (
    ProfileProjector, run_all_projections, terminate_workers, worker_main,
    get_test_function,
)

comm = MPI.COMM_WORLD
myrank = comm.Get_rank()

log_likelihood, bounds, _ = get_test_function("himmelblau_4d")
projections = [
    {'dims': [0, 1], 'grid_points': [50, 50]},
]

if myrank == 0:
    with ProfileProjector(
        target_func=log_likelihood,
        bounds=bounds,
        projections=projections,
        roi_threshold=4.0,
        pop_per_grid_point=3,
    ) as sampler:
        comm.bcast(sampler.target_func, root=0)
        results = run_all_projections(
            comm=comm, sampler=sampler, projections=projections,
            save_plots=True,
        )
    terminate_workers(comm, myrank)
else:
    worker_main(comm, myrank)
```

Run with `mpiexec -n 4 python your_script.py`.

More examples live in `examples/`. The `*_advanced.py` scripts show the full `advanced_config` layout.

## How it works

Rank 0 is the master: it owns the grid, hands out optimization jobs, and tracks which cells are active. Ranks 1+ are stateless workers that evaluate `target_func` on demand.

A scan proceeds roughly as follows:

1. Lay a regular grid over the projection dimensions; the rest are profiled at each grid point.
2. Estimate the numerical noise of the target and choose the finite-difference step of the L-BFGS-B gradient from it (once per scan; skipped when the step is given or a gradient function is supplied).
3. Run global L-BFGS-B starts to find initial maxima. This is a rolling Latin-hypercube multistart with basin detection: each converged optimum is clustered online into a registry of distinct optima, and a Bayesian stopping rule (Boender–Rinnooy Kan, restricted to region-of-interest optima) halts the stage once the expected number of undiscovered ROI optima drops below a threshold, aborting any still-running optimizations. `n_initial_optimizations` is the upper bound. Later projections are seeded from a pool built up by earlier projections, which often skips the global step.
4. Anchor a DE population (or an initial point for L-BFGS-B optimization) at each promising cell. One population slot is filled with the highest-fitness past evaluation nearest the cell (proximity warm-start), so later projections inherit useful starting points.
5. Optimize the profiled parameters at each active cell. L-BFGS-B cells also reuse the best already-converged neighbour's quasi-Newton history and its best profiled parameters as an alternative start, propagating local curvature outward.
6. Activate the neighbours of high-likelihood cells, expanding the active set into the region of interest.
7. Patching: evaluate at each cell the best profiled parameters of its highest neighbour, and of every neighbour that holds a different optimum, and polish any improvement. Two neighbouring cells hold different optima if a profiled parameter jumps between them: its difference is far above what is usual between neighbours on this grid. Improved cells pass their parameters on in the next wave, to their neighbours and, across a jump, to cells further away: up to 6 steps in a 1D projection, 3 in 2D and 2 beyond. The border between two optima moves by up to that many cells per wave, until each cell holds the higher one.
8. Optionally refine the grid: interpolate the coarse grid to warm-start a finer one.

With several projections, the next one starts while the current one is still running, on workers the current one leaves idle. This happens once a tenth of the workers is idle and the newest projection has finished its first cell optimisation or DE generation. Earlier projections are served first. Projections with `grid_refinement_factor` or without profiled parameters are not overlapped. While projections overlap, log lines are prefixed with the projection number (`[P2]`), and the call count in a projection's `metrics` is that of the whole scan when the projection ended; `sampler.target_calls` holds the total. Set `cross_projection.eager_start` to `False` to run the projections one after another.

Key code paths: `ProfileProjector` (`sampler.py`) holds state and configuration, `master_main()` (`master.py`) is the state machine, `worker_main()` (`worker.py`) is the evaluation loop, and `jobs/` contains the asynchronous optimization jobs.

## Configuration

Common constructor arguments:

- `roi_threshold` — region-of-interest cutoff in log-likelihood; cells with `logL > global_max - roi_threshold` are inside the ROI. Default 4.0.
- `pop_per_grid_point` — DE population size per cell. Default 3.
- `n_initial_optimizations` — cap on global L-BFGS-B starts before grid optimization. Default `min(400, 50 * n_dims)`. The Bayesian stopping rule sets the actual spend, so this can be set generously. With `basin_detection.undiscovered_threshold = 0` it is a fixed count, so set it explicitly.
- `max_patching_waves` — cap on patching waves. Default: the largest number of grid points along a projection dimension, so patching ends when a wave updates nothing. A lower cap can leave the border between two optima short of where it belongs.
- `lbfgsb_max_iter`, `lbfgsb_polish` — L-BFGS-B iteration cap and whether to polish DE results. Defaults 50 and `True`.
- `n_optima` — prior on how many optima the target has globally; use only when sure it has one or a few. Stops the initial multistart as soon as that many distinct optima are found (skipping the `min_starts` floor, so `n_optima=1` stops after the first converged start), or keeps it running until at least that many are found. Pass an `int` (exact) or `{'min': int, 'max': int}`.
- `initial_points` — explicit starting points to activate; useful when you already know where the good regions are. They replace the global L-BFGS-B starts and are evaluated, not optimised.
- `periodic` — parameters whose bounds span exactly one period (indices, or names with `parameter_names`), e.g. an angle on `[0, 2π]`. See [Periodic parameters](#periodic-parameters).
- `derived_names` — names of the derived quantities the target returns with the log-likelihood. Needed for a projection over such quantities. See [Projections over derived quantities](#projections-over-derived-quantities).
- `refine_initial_points` — run one L-BFGS-B optimisation over all parameters from every entry of `initial_points` before the grid points are activated. Default `False`. Without it the best initial point stands as the maximum unless a grid point exceeds it, so set it when the points are near the maximum but not known to be at it.
- `use_clustering` — detect multiple modes during refinement. Default `True`.
- `refinement_direct_eval` — skip optimization in the refinement run and just evaluate the interpolated point. Default `False`.
- `samples_output_file` — path to log every evaluation as `[params…, logL, phase]`; the `phase` column tags which algorithm stage produced each point (see [Sample file formats](#sample-file-formats)). The format is chosen from the extension: `.csv` for plain text or `.h5`/`.hdf5` for HDF5 binary (needs the optional `h5py` dependency).
- `warm_start_file` — sample file read at the start of each projection to pre-populate `initial_maxima`. Any supported format is accepted (the extension selects the reader). Set this equal to `samples_output_file` to feed a run's samples into the next one.
- `grad_func` — analytic gradient (see below).

### Periodic parameters

To tell paraprof that a parameter should be treated as periodic, list it in the `periodic` option. In this case the provided parameter bounds should span exactly one period.

```python
sampler = ProfileProjector(
    target_func=log_likelihood,
    bounds=[(0.0, 2 * np.pi), (0.0, 1.0), (-1.0, 1.0)],
    parameter_names=['delta', 'theta', 'nuisance'],
    periodic=['delta'],        # or by index: periodic=[0]
    projections=[{'dims': ['delta', 'theta'], 'grid_points': [50, 50]}],
)
```

### Projections over derived quantities

A projection can be laid over quantities that the target computes from the parameters, such as masses or cross sections, instead of over parameters. The target then returns these values with the log-likelihood. The projection names them and gives the range each grid axis covers:

```python
def target(p):
    logL = ...
    return logL, {'m_gluino': m_gl(p), 'm_lsp': m_lsp(p)}   # or an array in the order of derived_names

sampler = ProfileProjector(
    target_func=target, bounds=bounds, derived_names=['m_gluino', 'm_lsp'],
    projections=[
        {'dims': [0, 1], 'grid_points': [50, 50]},
        {'derived': ['m_gluino', 'm_lsp'], 'ranges': [[500, 3000], [0, 1500]],
         'grid_points': [50, 50]},
    ])
```

In such a projection every parameter is profiled. A grid point stands for the cell around it, one grid spacing wide. Its value is the highest log-likelihood among the evaluations whose derived values fell inside the cell. No parameter can be fixed to put a point into a cell, so the stages of a scan work as follows.

- DE and L-BFGS-B at a cell see `logL - penalty_scale * roi_threshold * d^2`, where `d` is the distance of the point's derived values outside the cell, in cell widths. The penalty steers the search and does not enter the reported value.
- The finite-difference gradient of an L-BFGS-B run also gives the Jacobian of the derived quantities. Each step is the minimiser of the quadratic model with the faces of the cell that the step would cross as linear constraints. The line search runs on a merit function that adds the distance outside the cell. A run that converges on a face of the cell ends with one evaluation just inside it. These runs take their gradient by finite differences even if a `grad_func` is given, which the global starts still use.
- A point passed to a cell from elsewhere (a neighbour's optimum, a pool point, a patching test) is first moved into the cell, with the Jacobian of the cell it comes from.
- After patching, a recheck stage evaluates at every cell inside the region of interest the points of cells up to three grid steps away and of the pool, moved into the cell, and optimises from one that beats the cell's value. A cell is a slab of the parameter space and can hold several optima. A run of cells that all follow the lower one shows no jump between neighbours, which is what patching looks for.
- Patching or the recheck can lift a cell into the region of interest whose own optimisation ended below it. Its neighbours are then activated, and the optimisation, patching and the recheck run again for them, at most three times.
- The early DE exit is off.

A cell without a value has no evaluation inside it: either the derived quantities cannot take those values within the bounds, or the scan did not reach the cell. The result does not tell the two apart. In the exported solution a cell holds the derived values of its point under `'derived'`, and `full_params` is the whole point.

The settings are in `advanced_config['derived']`. `penalty_scale` (default 0.3) is the penalty for a point one cell width outside the cell, in units of `roi_threshold`. `recheck_max_polishes` (default 0) makes the recheck also optimise from that many points of other optima within 1.0 of a cell's value. With 2, the first case of the table below ended with 99 % of the cells within 0.01 of the reference where the default gives 96 %, at four times the evaluations.

Limits. A projection over derived quantities costs more than one over parameters, because every cell is an optimisation over all parameters with a constraint. It cannot be combined with `grid_refinement_factor`, and it is not overlapped with other projections (`cross_projection.eager_start`). Where the gradients of two derived quantities are parallel the constraints on a step are dependent, and the run takes the unconstrained step with the merit function instead. The GAMBIT plugin does not pass derived quantities.

Measured on the 4D Himmelblau function, on 51 x 51 grid points, with the maximum over each cell from a constrained optimisation as reference (two or three seeds per case):

| Derived quantities | Cells inside the region of interest within 0.1 of the reference | Evaluations after the global starts |
|---|---|---|
| `x0 + x2`, `x1 + x3` | 99.8 to 99.9 % | 53k |
| `x0 * x2`, `x1 * x3` | 100 % | 137k |
| `sin(x0) + x1 * x3 / 2`, `exp(x2 / 4) - x1^2 / 10` | 99.1 to 99.5 % | 228k |
| radius and angle of `(x0, x1)` | 99.7 to 99.9 % | 118k |
| `x0 * x1 - x2 * x3`, `(x0^2 + x1^2 - x2^2 - x3^2) / 4` | 96.2 to 96.5 % | 203k |
| 1D profiles over single quantities of the above | 100 % | 2k to 5k |

A projection over the parameters `x0` and `x1` on the same grid takes about 10k evaluations after the global starts. In the fifth case the cells that miss end 0.1 to 0.5 short.

A cell gets its optima from the global starts, from its neighbours and from the pool. Where the cells hold several optima of nearly equal height, a stretch of cells can end in a lower one that none of these sources replaces. On a toy neutrino oscillation likelihood with nine parameters, two 2D projections over predictions of the fit ended with 94 and 99 % of the cells within 0.1 of the best value known per cell, after 680k and 280k evaluations. Of four 1D profiles two reached 92 and 100 %, and two 67 and 87 %.

### User-supplied gradients

By default L-BFGS-B uses finite differences, which costs 2N (central difference) or N (forward difference) extra calls per gradient. If you have an analytic gradient, pass it via `grad_func`:

```python
def target(p):
    return -float(np.sum(p**2))         # log-likelihood, maximized

def grad(p):
    return -2.0 * np.asarray(p)         # ∇target_func

sampler = ProfileProjector(target_func=target, grad_func=grad, ...)
```

`grad_func` returns the gradient of the function being maximized; ParaProf negates internally. Getting the sign wrong sends L-BFGS-B uphill.

You can return either a length-`n_dims` array or a `{dim_index: value}` dict for partial gradients. Entries that are `NaN`/`±inf` (or dims missing from the dict) fall back to finite differences using `lbfgsb.gradient_method`.

Only the L-BFGS-B paths use the gradient; DE is gradient-free. `sampler.target_calls_saved_by_user_gradient` and `sampler.user_gradient_errors` track usage and fallbacks.

### Sample file formats

Each evaluated point is one row of the sample file: `[params…, logL, phase]` — the `n_dims` parameter values, the target value, and an integer phase tag for the algorithm stage that produced the point. With `derived_names` the derived values follow as further columns, `[params…, logL, phase, derived…]`, NaN where an evaluation returned none. The whole run logs to one file; filtering on the phase column recovers any subset (e.g. the volume-sampling points). The format follows the `samples_output_file` extension:

| Extension        | Format      | Notes                                                                 |
|------------------|-------------|-----------------------------------------------------------------------|
| `.csv` (default) | plain text  | Headerless, `%.10e` columns. No extra dependencies.                   |
| `.h5` / `.hdf5`  | HDF5 binary | ~Half the size and faster I/O. Requires `h5py` (`pip install paraprof[hdf5]`). |

Phase values (`paraprof.PHASE_*`, with descriptions in `paraprof.PHASE_LEGEND`):

| Phase | Constant | Meaning |
|-------|----------|---------|
| `0` | `PHASE_INITIAL` | initial optimization (global maxima / basin detection) |
| `1` | `PHASE_SCAN` | projection-grid scan (activation, DE, grid polish) |
| `2` | `PHASE_REFINE` | grid refinement, patching, and the recheck of a projection over derived quantities |
| `4` | `PHASE_VOLUME` | volume sampling (ensemble of MCMC walkers) |

Phase `3` was the suspect-cell recheck, a stage that no longer exists; sample files of earlier versions can hold it.

Both formats round-trip through `warm_start_file`, so a run can append to and re-read its own file (the warm-start reader reads params and logL by position and ignores the phase column). They differ in crash safety: CSV re-opens per flush, so a crash loses at most the un-flushed buffer, while HDF5 keeps the file open and can truncate the final chunk on a hard kill — prefer CSV if that matters more than file size.

To pool several independent runs (or convert between formats), use `combine_samples`. It streams chunk by chunk and may mix formats:

```python
import glob
import numpy as np
from paraprof import combine_samples, read_samples, write_samples, PHASE_VOLUME

combine_samples(glob.glob("run_*/samples.*"), "all_samples.h5")

samples = read_samples("all_samples.h5")   # (n_samples, n_dims + 2) array
n_dims = samples.shape[1] - 2                # less the number of derived quantities, if any
params, target, phase = samples[:, :n_dims], samples[:, n_dims], samples[:, -1]

write_samples(samples[target > target.max() - 4.0], "roi.csv")        # filter by logL
volume_samples = samples[phase == PHASE_VOLUME]                        # filter by phase
```

`read_samples`/`write_samples` are the one-shot load/save pair (`write_samples` refuses to clobber an existing file unless `overwrite=True`). For very large files, iterate with `paraprof.sample_io.iter_sample_batches(path)` instead of loading the whole array.

### Volume sampling

A profile-likelihood scan samples only the low-dimensional profile *surfaces* — a vanishingly thin slice of the full good-fit volume. To also get points throughout the region of interest (or just outside it, to see *why* nearby regions fail), enable the volume-sampling stage that runs after the projections:

```python
sampler = ProfileProjector(
    ...,
    samples_output_file="samples.csv",   # walkers warm-start from these
    volume_sampling={
        'n_walkers': 1000,      # ensemble size
        'n_steps': 30,          # steps per walker
        'output_file': "volume_samples.csv",
        # 'roi_threshold': 25.0,  # widen the stage's ROI to also sample
        #                         # just outside the good-fit region
    },
)
```

The stage fills the region of interest `{logL > global_max − roi_threshold}` with samples spread through the volume and across fit quality (not piled up near the threshold). It runs an affine-invariant ensemble of MCMC walkers (Goodman–Weare stretch move), each pinned to a target logL level so the ensemble spans the full range. Walkers are seeded inside the converged profile grids — which bound logL from above — and warm-started from the logged scan samples. See `examples/run_volume_sampling.py`.

Every evaluation streams into the main sample log under `PHASE_VOLUME`. The stage also writes:

- `output_file` (`.csv`/`.h5`) — the in-ROI samples, one row `[params..., logL]` each.
- `summary_file` (JSON) — walker/step/evaluation counts, in-ROI fraction, mean acceptance, and the logL histogram.
- `sampler.volume_stage_result` — the same in memory, plus the `samples` array.

Useful knobs:

- `n_walkers` — ensemble size; the output sample count scales with it. Default 1000.
- `n_steps` — steps per walker; longer chains mix better. Default 30.
- `eval_budget` — cap on total evaluations. Default `n_walkers·(n_steps+1)`.
- `sigma_frac` — how tightly each walker is held to its logL level, as a fraction of `roi_threshold`; smaller sharpens the logL spread but lowers acceptance. Default 0.1.
- `roi_threshold` — the stage's own ROI cutoff in logL; larger reaches just outside the good-fit region. Defaults to the projection's value.
- `partner_level_window` — restrict a walker's stretch-move partners to those near its logL level. Default `None`.
- `warm_start` — seed walkers from logged scan samples rather than fresh draws. Default `True`.

Plot with `plot_volume_samples(sampler.volume_stage_result, dims=(0, 1), filename=..., grid_solution=...)` to scatter the samples (coloured by logL) over a 2D profile map.

The samples are MCMC draws, so they are autocorrelated — read them as well-spread coverage, not an i.i.d. draw. The top of the logL range can be under-filled (raise `n_steps`/`n_walkers`), islands the scan missed can stay missed, and in high dimensions they are representatives rather than a dense filling.

### Advanced configuration

Pass an `advanced_config` dict to set these:

| Key                                | Default                        | What it does                                                     |
|------------------------------------|--------------------------------|------------------------------------------------------------------|
| `convergence_threshold`            | `1e-6`                         | DE per-cell convergence cutoff                                   |
| `de.convergence_window`            | `3`                            | Generations of no-improvement before DE declares convergence     |
| `de.allow_early_DE_exit`           | `True`                         | Cells whose neighbours agree on the profiled argmax run one DE generation, then the L-BFGS-B polish (see below). Set `False` for multimodal-inner targets |
| `de.num_generations`               | `100000`                       | Hard cap on DE generations                                       |
| `lbfgsb.ftol`                      | `1e-9`                         | L-BFGS-B function tolerance. For a profile likelihood `1e-4` is far below what a contour shows and saves iterations |
| `lbfgsb.gradient_method`           | `'forward'`                    | `'forward'` or `'central'` (~50% more calls)                     |
| `lbfgsb.fd_step`                   | `'auto'`                       | Finite-difference step as a fraction of the bound extent. `'auto'` sets it from a noise estimate of the target |
| `lbfgsb.activation_depth` | `1` | How many cells ahead a cell inside the region of interest activates while workers are idle. Above 1 the extra cells get only idle workers and are dropped if they stay outside the region of interest, so the result holds the same cells. Can shorten the wall time on many workers at the cost of more evaluations |
| `clustering.*`                     | auto-DBSCAN                    | Mode detection during refinement                                 |
| `cross_projection.proximity_warm_start`       | `True`             | Swap one LHS seed for the best nearby past evaluation. |
| `cross_projection.pool_seeded_initial_maxima` | `True`             | Seed `initial_maxima` from the pool on later projections and skip the global L-BFGS-B starts. |
| `cross_projection.eager_start`                | `True`             | Start the next projection while the current one runs, on workers it leaves idle. Work is handed out in the order the projections were started. Not for projections with `grid_refinement_factor`. Set `False` to run the projections one after another. |
| `basin_detection.batch_size`                  | `None`             | Optimizations kept in flight at once in the rolling multistart. `None` = FD-aware auto (≈ `n_workers` / per-gradient finite-difference fan-out, floored at 2). |
| `basin_detection.undiscovered_threshold`      | `0.5`              | Stop once the expected number of undiscovered ROI optima falls below this. Higher = stops sooner; `0` disables early stopping (the stage then runs the full `n_initial_optimizations`). |
| `basin_detection.min_starts`                  | `None`             | Minimum starts before the stopping rule may fire. `None` = `max(10, 3·n_dims)` (capped at `n_initial_optimizations`). |
| `derived.penalty_scale`                       | `0.3`              | Projections over derived quantities: penalty for a point one cell width outside its cell, in units of `roi_threshold`. |
| `derived.recheck_max_polishes`                | `0`                | Projections over derived quantities: further points of other optima that the recheck optimises from, per cell. |

**L-BFGS-B on a target with numerical noise.** A likelihood that contains an iterative solver, a tabulated input or an ill-conditioned linear solve returns values that scatter between neighbouring points. A finite-difference step sized for double precision then measures that scatter instead of the slope. With `lbfgsb.fd_step='auto'` paraprof estimates the noise before the first optimisation (the ECNoise procedure of Moré and Wild, about 60 evaluations) and logs it together with the step it chooses:

```
--- Noise of the target: 1.07e-09; curvature scale: 3.35e+02; finite-difference step: 3.0e-06 of the bound extent ---
```

A noise level far above `1e-12` is worth a look at the target: it also limits how far any optimiser can converge.

**L-BFGS-B on many workers.** One L-BFGS-B iteration is a gradient (one evaluation per parameter, in parallel) and a line search. The trial steps of the line search form a fixed ladder, and the step accepted is the first one that passes the Armijo test, so the ladder can be evaluated ahead of time. When workers are idle the master hands them later rungs and the gradient probes of the first rung; if that rung is accepted, the next iteration starts without waiting. A run over at most 12 parameters also measures its Hessian in the same parallel step, takes Newton steps, and passes the Hessian on to neighbouring cells. In `'lbfgsb'` projections cells are activated and optimised as results arrive rather than wave by wave. `tools/bench_scheduling.py` measures the effect for a given number of workers without MPI, on virtual workers (`tools/virtual_pool.py`).

**Early exit from the DE search (`de.allow_early_DE_exit`).** A cell normally runs at least `de.convergence_window` DE generations to confirm convergence. With `de.allow_early_DE_exit=True` (the default), a newly activated cell whose in-population neighbours agree on the profiled argmax, and whose neighbour warm-start was the best activation seed, runs one DE generation and then goes to the L-BFGS-B polish. A cell that improves in that generation keeps evolving. The default suits targets where the profiled-out dimensions enter smoothly (e.g. Gaussian-constrained nuisances). Set it to `False` when the inner problem is multimodal (e.g. Rastrigin-4D): one DE generation then under-explores the modes.

See the `ProfileProjector` docstring for the full structure. Some internal settings (`pbest_fraction`, `neighbor_pull_probability`, `global_pool_size`, the patching jump threshold, `activation.mix_ratios`) are module-level constants in `sampler.py` and not user-tunable.

### Projection options

Each projection is a dict. Required: `dims` (parameter indices) and `grid_points` (resolution per dimension). A projection over derived quantities has `derived` (names) and `ranges` (one `[lo, hi]` per name) instead of `dims`. Optional: `optimization_method` (`'de'` or `'lbfgsb'`, default `'de'`), `patch_coarse_grid` (default `True`), `patch_refined_grid` (default `False`), `grid_refinement_factor` (integer > 1 to enable refinement), and `refinement_method` (default `'linear'`).

## Visualization

With `save_plots=True`, paraprof writes 1D line plots, 2D heatmaps with contours, and pairwise 2D slices for higher-dimensional projections (either the max slice or marginalized). It also writes plots of the optimal profiled-parameter values across the projection grid, which is useful for seeing what the profiling actually did.

Override the defaults with a `plot_settings` dict:

```python
plot_settings = {
    'dpi': 300,
    'filetype': 'png',
    'slice_mode': 'max',  # or 'all' for marginalization (3D+)
    'vmin': -4.0,
    'vmax': 0.0,
    'plot_profiled_params': True,
    'output_dir': '.',  # created automatically if missing
}
```

## Testing

```bash
pytest tests/ -v
pytest tests/ -v --cov=src/paraprof --cov-report=term-missing
```

## Project structure

```
paraprof/
├── src/paraprof/
│   ├── sampler.py            # ProfileProjector (state + config)
│   ├── master.py             # Master event loop
│   ├── worker.py             # Worker event loop
│   ├── jobs/                 # Optimization jobs (LBFGSB, DE, activation, patching, noise estimate, derived recheck)
│   ├── interpolation.py      # Grid interpolation + clustering for refinement
│   ├── visualization.py      # Plot helpers
│   ├── nuisance_wrapper.py   # Wrap test functions with nuisance parameters
│   ├── test_functions.py     # Himmelblau, Rosenbrock, Rastrigin, etc.
│   ├── exceptions.py
│   └── logger.py
├── tests/
├── tools/                    # virtual_pool.py (master on virtual workers), bench_scheduling.py, octant_lab.py
└── examples/                 # `*_advanced.py` exercises advanced_config
```

## License

MIT — see [LICENSE](LICENSE).

## Citation

```bibtex
@software{paraprof2025,
  title = {paraprof},
  author = {Kvellestad, Anders},
  year = {2025},
  url = {https://github.com/anderkve/paraprof}
}
```

Maintainer: Anders Kvellestad.
