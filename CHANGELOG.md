# Changelog

All notable changes to ParaProf will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- **CSV sample files have a header line.** A CSV sample file now starts with
  `#` followed by the comma-separated column labels, e.g.
  `# x0, x1, logL, phase`. Parameter columns take `parameter_names` when
  given, and `derived_names` follow at the end. The volume-sampling output
  file gets `# x0, ..., logL`. `read_samples` and the warm-start reader skip
  the line, and files without one still read. `write_samples` and
  `create_sample_writer` take `column_names`; `combine_samples` carries the
  header of its first input over. New helper `read_column_names`. Appending
  to an existing file adds no header. HDF5 files are unchanged.
- **Activation after patching.** Patching can lift a grid point into the
  region of interest after the optimisation loop has ended, and the
  neighbours of such a grid point were never activated. They are now (new
  stage `POST_PATCH_ACTIVATION`), and the optimisation and patching run again
  for the grid points this adds and their neighbours, at most three times.
  Projections over derived quantities already did this after their recheck.
  On a five-parameter neutrino toy, a 101-point profile lacked 21 of the 66
  grid points inside the region of interest on one seed in six with `'de'`,
  and 5 to 21 on three seeds with `'lbfgsb'`; another profile lacked 1 to 6
  of 28 on two and three seeds. On `octant_6d`, projection on s13 with 200
  grid points, one of 64 was missing on most seeds. None is missing now. A
  round cost 90 to 1500 target calls where it added grid points, and costs
  nothing where there are none to add. No grid point ends lower. On the 2D
  projections of Himmelblau, Rosenbrock, Levy, Rastrigin and `octant_6d` no
  grid point inside the region of interest was missing before, and the
  number of target calls changes by under 0.5 %.
- **Patching looks ahead.** After its first wave, patching tests the
  parameters of an updated grid point not only at its neighbours but, across
  a jump, up to 6 grid steps away in a 1D projection, 3 in 2D and 2 beyond.
  The border between two optima then moves by several grid points per wave
  instead of one. With one grid point per wave a long border move kept only
  the two or so grid points at the border busy, wave after wave. On
  `octant_6d`, projection on s13 with 200 grid points, patching took 29 waves
  and now takes 7; the wall time on 128 virtual workers fell from 281 to 135
  evaluation times and on 1024 from 255 to 104, for 2 to 3 % more target
  calls. A scan of that projection and two 40 x 40 ones took 254 evaluation
  times on 1024 workers and now takes 103. Projections whose patching ended
  after two or three waves are unchanged apart from up to 1 % more target
  calls. For a given grid a wave still makes every test it made before. Grid
  values on Himmelblau, Rosenbrock, Levy and Rastrigin did not change;
  Rastrigin with `'de'` took 2 to 3 % more target calls.
- **Patching tests the parameters of neighbours that hold a different
  optimum.** A wave used to evaluate, at each grid point, the parameters of its
  highest neighbour only, and only if that neighbour was higher. Where the best
  optimum of a profiled parameter changes across the grid, the highest
  neighbour is the uphill one and mostly holds the same optimum as the grid
  point, so the border between the two optima stayed where the scan had put
  it. Patching now also tests one neighbour for each different optimum held
  across a jump in the profiled parameters, whatever that neighbour's value. A
  jump is a difference in some profiled parameter above the median plus three
  MAD of its differences over all pairs of neighbours. Waves after the first
  test the neighbours of the updated grid points with the parameters of those
  grid points only. A test is taken if it gains more than the L-BFGS-B
  convergence tolerance (`lbfgsb.ftol`, or four times the noise); without
  this, optima of equal height were swapped back and forth. On `octant_6d`,
  projection (delta, m32) with 40 x 40 grid points: of 25 grid points in the
  wrong optimum before patching, 9 were left after patching and 0 to 4 after
  the suspect recheck; now 0 are left after patching, at the same number of
  target calls.
- **`max_patching_waves` defaults to the largest number of grid points along a
  projection dimension** (was 10). The border between two optima moves by one
  grid point per wave, and patching ends when a wave updates nothing. With
  the cap of 10 a 200-point projection of `octant_6d` ended with 13 grid
  points up to 0.86 too low.
- **L-BFGS-B runs work in bound-normalised coordinates and choose their
  finite-difference step from the noise of the target.** The step was
  `max(|x| * 1e-8, 1e-10)` in parameter units, which suits a target accurate to
  double precision. On a target with numerical noise of `1e-7` the gradient was
  noise, the line search ran its full ladder of 34 trial steps one evaluation
  at a time, and the run ended as a failure. The step is now a fraction of each
  parameter's bound extent, `advanced_config['lbfgsb']['fd_step']`: `'auto'`
  (default) sets it from a noise estimate made once before the first
  optimisation (new `NOISE_ESTIMATE` stage, about 60 evaluations, logged), a
  number fixes it. Probes step into the box at a bound instead of being
  clipped onto the point they start from.
- **A run that ends because no trial step improves keeps its result.** Such a
  run used to write nothing back: its best accepted point was dropped, the
  global maximum could stay below a point the scan had evaluated, and a cell of
  an `'lbfgsb'` projection stayed in status `LBFGSB_queued`, outside
  `export_grid_solution`. The best accepted point is now written back however
  the run ends, and the run counts as converged.
- **Line search.** The first trial step is scaled: from curvature pairs or the
  Hessian of a finished neighbour, from the curvature scale of earlier runs, or
  else capped at a tenth of the bound extent. It used to be the raw
  gradient, thousands of box widths long in a unit hypercube. The ladder starts
  where the clipped trial point starts to move and ends when the displacement
  drops below the finite-difference step, so no point is evaluated twice. A run
  remembers the step length its last line search accepted. The value at the
  start point of a cell run is known and is no longer evaluated again.
- **`'lbfgsb'` projections activate and optimise cells as results arrive**
  instead of wave by wave. While workers are idle, a cell whose activation
  samples put it inside the region of interest activates its neighbours
  before its own optimisation ends.
- Cells near several initial maxima are seeded from the highest one, not from
  the one whose run finished first.
- `roi_threshold` docstring: a depth in the units of the target (log L), not
  in chi-squared.
- GAMBIT plugin: `initial_points` are given in physical coordinates, each
  point as a mapping `{parameter name: value}`, and are mapped to the unit
  hypercube with ScannerBit's inverse prior transform. A point written as a
  list is rejected. Lists used to be passed on as unit-hypercube coordinates,
  although the plugin's docstring said physical coordinates.
- **DE scale factor F is drawn around 0.7 instead of 0.5.** Each trial vector
  still draws its own F (Cauchy, scale 0.1) and CR (normal around 0.5, scale
  0.1). On four 4D test functions (24 seeds, one 2D projection) the calls
  after the initial optimisation changed by +1 %, -2 %, -4 % and -5 %
  (Himmelblau, Rosenbrock, Rastrigin, Levy; only the last is significant),
  with no measurable change in the profile values.
- A grid point that needs no further optimisation has the status `'done'`.
  The two former names, `'converged'` and `'optimized'`, were never told
  apart.

### Removed
- **Suspect-cell recheck**: the stage after patching, the `suspect_recheck`
  keys of `advanced_config`, `SuspectRecheckJob` and `PHASE_SUSPECT`. The
  stage re-optimised grid points whose profiled parameters were far from the
  median of their neighbours, from seeds two or three grid steps away and
  from the pool. It was added for what patching could not repair while
  patching looked at the highest neighbour only. With patching testing
  neighbours across a jump it no longer changed a result: 42 scans
  (`octant_6d`, Himmelblau, Rosenbrock, Levy and Rastrigin; `'lbfgsb'` and
  `'de'`; one to four projections) ended with the same value at each of
  about 11 500 grid points inside the region of interest with the stage on
  and off, and the stage took 0 to 3 % of the target calls. The
  `suspect_recheck` keys are ignored if still given. Phase `3` is no longer
  written to the sample file; `PHASE_VOLUME` is still `4`.
- **DE F/CR adaptation memory** (`advanced_config['memory_size']`). One of
  its `25 * max(grid_points)` slots was written per generation, and a scan
  takes some tens of generations, so at most a few percent of the trial
  vectors used an adapted value. Freezing the memory changed neither the
  number of calls nor the profile values in the comparison above.
- `advanced_config['de']['max_num_to_evolve']` and the priority scores that
  chose which grid points to evolve under that cap. Every active grid point
  is evolved in every generation, as it was with the default `None`.
- Both keys are ignored if still given, like any unknown `advanced_config`
  key.
- `ProfileProjector.profile_likelihood_grid`. It mirrored
  `population[grid_idx]['best_fitness']`; read that instead.
- The `plot_settings` argument of `master_main`, which was not used. Plots
  take their settings from `run_projection`, `run_all_projections` and
  `run_scan` as before.
- Code that could not be reached: the `POST_ACTIVATION_LBFGSB` stage, the
  refinement variant of the activation stage, and the `rand/1` and
  `current-to-rand/1` DE mutations.

### Fixed
- A `warm_start_file` was not read by the first projection of a scan run
  through `run_scan` or `run_all_projections`, which made its global starts
  regardless. Every projection reads it now.
- A projection over all parameters (no profiled parameters) raised
  `AttributeError` in `ActivationJob.on_finish`, for both optimisation methods.
- `grid_points` were paired with the wrong parameters when `dims` was not given
  in ascending order: the dims were sorted, the grid sizes were not.
- The list of non-blocking sends in the master grew by one entry per
  evaluation for the whole scan. Completed sends are now dropped as it goes.

### Added
- **Emulators.** `ProfileProjector(emulator=...)` takes an object that learns
  the target during the scan: `learn(x, value)` and
  `predict(x) -> (mean, sigma)`, and optionally
  `learn_gradient(x, dims, gradient, sigma)` and
  `predict_gradient(x, dims) -> (mean, sigma)`. It lives in the master, which
  passes it every evaluation that returns except the finite-difference
  probes. The settings are in `advanced_config['emulator']`.
  - An evaluation whose only use is a comparison is not made if the
    prediction is `sigmas` (3) standard deviations below the value to beat: a
    DE trial against the member it was made from, a patching test, the
    neighbour test of an L-BFGS-B polish. The job gets `-inf`. Activation
    points predicted that far below the warm start are not evaluated.
  - In an L-BFGS-B run, predicted gradient components replace finite
    differences while the gain their uncertainty could hide, `s^T |H| s / 2`
    with `s` `gradient_sigmas` (2) standard deviations and `H` the run's
    inverse Hessian, is below the function tolerance or a quarter of the gain
    the step promises. Otherwise the component that hides most is measured,
    and so on. Measured components go to `learn_gradient`. A run does not
    end on the emulator's word alone: a global start ends on a measured
    gradient, and a cell run ends on predicted components only if the
    expected gain is below the tolerance with the uncertainty added. After
    two failed trial steps along a gradient with predicted components the
    gradient is measured, and the curvature pair of the last step is made
    again from it.

  The sample file, the solution pool and the grid values hold true
  evaluations only, and an emulator that returns `sigma = inf` leaves a scan
  unchanged. `examples/streamgp_emulator.py` is an emulator made of StreamGP
  learners (pygptreeo repository), one for the target and one per parameter
  for its derivative. With it, on virtual workers, a 2D projection took 34 to
  55 % of the target calls of the same scan without an emulator on targets
  with 4, 6 and 10 parameters, and scans of three to five projections 36 to
  50 % (`lbfgsb.cell_ftol = 1e-4`, 3 seeds). At the default tolerance three
  scans took 41 to 45 %. The share of grid points more than 1e-3 below a
  polished reference did not change beyond the scatter between seeds: on a
  10-parameter fit 0.7 % against 1.1 % with `'de'`, 0.1 % against none with
  `'lbfgsb'` and 3.2 % against 2.9 % with five projections, and on Rosenbrock
  6 against 3 of 840 grid points over 20 seeds. At the default tolerance a
  cell run can still end on predicted components: the grid points of the
  10-parameter fit with `'lbfgsb'` were then within 5e-6 for 99 % and 2e-4 at
  worst, against 1e-9 and 8e-7 without the emulator. The emulator took 5 to
  10 ms of master time per target call. With numerical noise of rms 1e-5 in
  the target, 63 to 73 % of the gradient components were still predicted. At
  1e-3 it was 13 to 18 %, and the scans took 68 % (`octant_6d`) and 102 %
  (the 10-parameter fit, where the global starts dominate) of the target
  calls. Not used in the cell jobs of a projection over derived quantities.
  The GAMBIT plugin has no option for it.
- **A function tolerance for the L-BFGS-B runs at grid points.**
  `advanced_config['lbfgsb']['cell_ftol']` replaces `lbfgsb.ftol` in the runs
  at grid points: the polish after DE, the `'lbfgsb'` loop, and the runs
  started by patching, by refinement and by the recheck of a derived
  projection. The global starts keep `ftol`. The default `None` uses `ftol`
  everywhere, as before. The end points of the global starts are merged into
  distinct optima by their distance, and the stopping rule counts those. With
  a loose `ftol` the end points of one optimum can lie too far apart to
  merge. With `ftol = 1e-4`, which the README suggested, the global starts
  took 52,000 to 53,000 target calls on Rosenbrock in 4 parameters, against
  7,300 to 15,800 at the default, and 121,000 to 129,000 against 12,000 to
  16,400 on a 10-parameter fit (3 seeds). On five other targets they took 14
  to 43 % fewer. With `cell_ftol = 1e-4` and `ftol` at its default the global
  starts are unchanged, and the target calls after them fell by 39 to 45 % on
  the 10-parameter fit, 24 % on `octant_6d`, 16 % on Rosenbrock and 9 % on
  Levy, in one 2D projection each; on Himmelblau and two 6-parameter fits
  they changed by at most 1 %. The looser tolerance costs accuracy. In single
  projections no grid point ended more than 1e-3 below its value at the
  default, except on the 10-parameter fit with `'de'`, where 0 to 2 % did.
  With five projections of that fit 2 to 4 % did (2 seeds), the largest loss
  1e-2. With `cell_ftol = 1e-6` and one projection none did, and the target
  calls after the global starts fell by 24 to 37 %. On Rosenbrock with three
  projections, 4, 14 and 15 of the 67 grid points of the (x1, x3) projection
  ended 0.2 to 0.5 below a polished reference, in the other branch of x0,
  against 0, 12 and 11 at the default. The README now suggests `cell_ftol`
  where it suggested `ftol`.
- **Projections over derived quantities.** A target may return
  `(logL, derived)`, with `derived` an array or a `{name: value}` dict, and
  `ProfileProjector(derived_names=[...])` declares the names. A projection
  `{'derived': [names], 'ranges': [[lo, hi], ...], 'grid_points': [...]}` lays
  the grid over those quantities, with every parameter profiled. The value of
  a grid point is the highest target value among the evaluations whose derived
  values fell inside the cell around it.
  - The jobs of a cell see the target minus a penalty for the distance of the
    derived values outside the cell. An L-BFGS-B run takes the Jacobian of the
    derived quantities from its gradient probes and constrains its steps to
    the cell; it does not use `grad_func`.
  - A point handed to a cell from another one is first moved into it. Near
    the end point of the run it comes from, the step is the one that lowers
    the target least under that run's inverse Hessian,
    `H^-1 J^T (J H^-1 J^T)^-1 dq`, which follows the optimum as the derived
    values change. Elsewhere it is the shortest step in units of the bound
    extents. On a five-parameter neutrino toy the shortest step alone cost
    about 3 in log-likelihood per cell, and a cell that had settled on a
    lower optimum then survived patching.
  - After patching, a recheck evaluates at every cell inside the region of
    interest the points of nearby cells and of the pool, and optimises from
    one that beats the cell. This stage exists for these projections only.
  - A test point of patching or the recheck that lies outside the cell is
    charged the slope of the cell's profile times its distance outside, and
    is compared with the best evaluation inside the cell. Without the charge
    a point just outside on the uphill side beats the cell and starts a run
    that gains nothing.
  - A cell whose best evaluation was made by a job of another cell is
    optimised from that point in the first patching wave.
  - Not overlapped with other projections (`cross_projection.eager_start`),
    and not combined with `grid_refinement_factor`.
  - The sample file gains the derived values as further columns,
    `[params..., logL, phase, derived...]`.
  - Settings: `advanced_config['derived']` with `penalty_scale` (0.3) and
    `recheck_max_polishes` (0).
  - On 4D Himmelblau over `(x0 + x2, x1 + x3)`, 51 x 51 grid points, 99.8 to
    99.9 % of the cells inside the region of interest end within 0.1 of the
    maximum over the cell, after 62k evaluations following the global starts.
    A projection over `(x0, x1)` takes about 10k.
- `run_scan` terminates the workers before it re-raises an exception of the
  master, so the MPI job no longer hangs in that case.
- Test function `octant_6d`: a six-parameter mock of a neutrino oscillation
  fit in which one parameter (`s23`) has two optima, and which of them is
  higher changes across the projections that profile it.
  `tools/octant_lab.py` runs one projection of it on virtual workers, compares
  the result with a reference profile computed separately for each optimum,
  and lists what patching tried at the grid points that end in the wrong
  optimum.
- **Periodic parameters** (`periodic`, a list of parameter indices or names).
  For a parameter whose bounds span one period, the lower and the upper bound
  are the same point. Without the option a region of interest that runs
  through such a bound was found only on the side the scan started from,
  unless a global start happened to end on the other side: cells are activated
  from their grid neighbours, and the first and the last grid point were not
  neighbours. On a test target seeded with its best-fit point the scan held
  121 of 178 cells of the region of interest; with `periodic` it holds all
  178. As a profiled parameter, a periodic one is wrapped at its bounds
  instead of clipped (L-BFGS-B, differential evolution, activation samples,
  volume-sampling walkers), and differences between two values are taken the
  short way round (curvature pairs, mutation vectors, suspect-cell detection,
  merging of initial optima, interpolation in grid refinement). A run used to
  stop at the bound when the optimum lay just beyond it; on a test target that
  left 7 to 14 of 425 cells up to 0.16 below the profile after patching, and
  none with `periodic`. Both grid points on the bound are still evaluated, so
  the exported grid keeps its shape. Before the scan the target is compared at
  the two bounds of each periodic parameter (new `PERIODIC_CHECK` stage, 6
  evaluations per parameter) and a difference is logged as a warning. Scans
  without `periodic` are unchanged.
- GAMBIT plugin: `periodic`, a list of parameter names with or without the
  model prefix. The prior range of such a parameter must be one period.
- **Evaluations ahead of time on idle workers.** The trial steps of a line
  search form a fixed ladder and the step accepted is the first that passes
  the Armijo test, so later rungs can be evaluated before earlier ones return;
  so can the gradient at the first rung. The master offers idle workers to
  running jobs for this (`LBFGSBJob.speculate`). The accepted step does not
  depend on it.
- **Finite-difference Hessian.** A run over at most 12 parameters and without
  a user gradient measures its Hessian together with its gradient, uses the
  inverse as the initial matrix of the L-BFGS recursion, and stops when the
  decrease its quadratic model predicts is below the function tolerance. A
  cell takes the Hessian of a finished neighbour. Parameters held by a bound
  are left out of the Newton step.
- **Projections started on idle workers** (`cross_projection.eager_start`,
  default `True`). The next projection starts while the current one runs,
  when a tenth of the workers is idle and the projection started before it has
  finished its first cell optimisation or DE generation. It takes its initial
  maxima from the pool. Work is handed out in the order the projections were
  started, so a later one only gets workers the earlier ones have no use for.
  `'lbfgsb'` and `'de'` projections can overlap; projections with
  `grid_refinement_factor` and those without profiled parameters are not
  overlapped. While projections overlap, log lines are prefixed with the
  projection number, and the call counts in a projection's `metrics` are those
  of the whole scan when that projection ended, so the last entry of the
  result list need not hold the total (`sampler.target_calls` does). Set
  `eager_start` to `False` to run the projections one after another. The
  master keeps one stage machine and one set of queues per
  projection and swaps the projection state of the sampler
  (`ProfileProjector.PROJECTION_STATE_ATTRS`). Measured on virtual workers
  (6-parameter Gaussian, three 25 x 25 planes, one seed), wall time in
  evaluation-times, sequential against eager: 3 818 and 3 815 on 3 workers,
  148 and 134 on 100, 75 and 59 on 300, 55 and 31 on 1000, with the same cells
  in every projection. On 100 workers the first projection ends 5 % later
  than it would alone; on 1000 it is not held back. A projection that starts
  early is seeded from a smaller pool, so on a target with several optima
  single cells can end at a different optimum than in a sequential run.
  Counting region-of-interest cells left more than `1e-3` below the best
  value any run found (virtual workers, three 20 x 20 planes, 60 and 300
  workers, 24 to 64 seeds): on 4-D Himmelblau and Rosenbrock, and on 4-D Levy
  at the default budgets, eager start was not worse beyond the scatter
  between seeds. On Levy with reduced budgets (`n_initial_optimizations=40`,
  `max_patching_waves=5`, `lbfgsb_max_iter=20`) it left 7 of 175 cells below
  with `'de'`, against 6 for a sequential run, and 34 to 41 with `'lbfgsb'`,
  against 30.
- `lbfgsb.activation_depth` (default 1): how many cells ahead a cell inside
  the region of interest activates while workers are idle. Cells further out
  than a neighbour get workers only when nothing else is queued (a quarter of
  the pool is kept free for other work) and become ordinary cells when they
  or a neighbour turn out to lie inside the region of interest. The rest are
  dropped, so the result holds the same cells as with depth 1. Measured on
  virtual workers (6-parameter Gaussian, 25 x 25 grid, six seeds), depth 2
  against depth 1: wall time -12 % and evaluations +46 % on 1000 workers,
  -5 % and +17 % on 300, +5 % and +9 % on 100.
- `refine_initial_points` (default `False`): one L-BFGS-B run over all
  parameters from every entry of `initial_points`, before grid points are
  activated. `initial_points` are evaluated and not optimised, so a point
  slightly off the maximum leaves the reported maximum, and the level the
  region of interest is measured from, below the true one unless a grid point
  exceeds it. The GAMBIT plugin forwards the option.
- `tools/virtual_pool.py` runs the master against any number of virtual
  workers in one process, with a simulated clock, and
  `tools/bench_scheduling.py` uses it to report evaluations, wall time in
  units of one evaluation, busy workers and accuracy for a given worker count.
- **Sample log gained a `phase` column.** Rows in `samples_output_file` are now
  `[params…, logL, phase]`, where `phase` is an integer tagging the algorithm
  stage that produced the point (`paraprof.PHASE_*`, described in
  `PHASE_LEGEND`): initial optimization, scan, refinement, suspect recheck, and
  volume sampling. Filtering on this column recovers any subset from the single
  file. Sample rows are now `n_dims + 2` columns throughout: the warm-start
  reader reads params/logL by position and ignores the trailing phase column,
  so a run's log round-trips.

### Added
- **Volume-sampling stage** (`docs/volume_sampling_plan.md`) — an optional
  post-projection stage that populates the ROI
  `{logL > global_max - roi_threshold}` with a sample set that balances
  space-filling and lnL-filling. The stage's `roi_threshold` defaults to the
  projection's but can be set larger to also explore the shell outside the
  good-fit region. Enabled by the new `ProfileProjector` argument
  `volume_sampling` (a config dict, validated at construction) and run
  automatically by `run_all_projections`; also exposed standalone as
  `run_volume_sampling`.
  - Uses an **affine-invariant ensemble of umbrella walkers**: `n_walkers`
    walkers each carry a continuous *home level* spanning the band uniformly
    in ΔlnL and target a log-Gaussian in logL around it (width
    `sigma_frac·roi_threshold`), so the ensemble tiles the lnL range. Walkers
    are moved with the Goodman–Weare stretch move (`n_steps` red/black sweeps,
    partners pooled across the whole ensemble — `partner_level_window`
    optionally localizes them), which handles curved/stretched geometries with
    no step, gradient, or covariance tuning. They are seeded inside the
    `ProjectionEnvelope` and warm-started (`warm_start`) from logged scan
    samples near each level. `eval_budget` optionally caps the total work.
  - Outputs: the in-band sample file (`output_file`, csv/h5; rows
    `[params..., logL]`) and a JSON summary (`summary_file`) with the
    walker/step/evaluation counts, in-band fraction, mean acceptance,
    global-max drift, and the logL histogram of the in-band samples. Results
    also land on `sampler.volume_stage_result`; every stage evaluation flows to
    `samples_output_file` under `PHASE_VOLUME`. The stage skips itself when a
    projection grids the full parameter space.
  - Extras: `plot_volume_samples`, `examples/run_volume_sampling.py`.

- **Early exit from the DE search on smooth cells** (`advanced_config['de']['allow_early_DE_exit']`,
  **on by default**). Every active grid cell normally spends at least
  `de.convergence_window` DE generations confirming convergence. When a fresh
  cell's in-population neighbours agree on the profiled argmax (and the neighbour
  warm-start was the best activation seed), the local argmax field is smooth, so
  the cell runs a **single** DE generation then goes straight to the L-BFGS-B
  polish. That generation still runs, so the exit is *measured*: a cell that
  improves keeps going. A replicate study
  (`examples/run_allow_early_de_exit_replicate_study.py`, 6–8 seeds per mode,
  scoring ROI quality with a noise-robust one-sided deficit metric) shows a
  robust win with no measurable quality cost on unimodal-inner targets —
  Himmelblau-4D −13.7% and Rosenbrock-4D −10.9% target calls (both Mann–Whitney
  *p* < 0.01), ROI deficit indistinguishable from baseline. Set
  `allow_early_DE_exit=False` for a genuinely multimodal-inner target
  (Rastrigin-4D: deficit up, coverage 68%→59%, *p* ≤ 0.02), where one DE
  generation under-explores the modes. Reuses existing data only (no new
  evaluations); adds the `sampler.de_cells_skipped` diagnostic counter.

- **`n_optima` prior** — optional `ProfileProjector` argument giving the number
  of optima the target has *globally*; use only when confident it has one or a
  few. It steers the initial-optimization basin-detection stage: a known
  **maximum** stops the rolling multistart once that many distinct optima are
  found — the global maximum is then necessarily among them, so the
  `basin_detection.min_starts` floor is skipped (`n_optima=1` stops after the
  first converged start) — while a known **minimum** keeps the stage running
  until at least that many are found. Pass an `int` (exact) or
  `{'min': int, 'max': int}`. On genuinely multimodal targets, where the
  Bayesian rule needs ~`W²` repeat hits to enumerate `W` modes and so runs to
  the `n_initial_optimizations` cap, this saves substantially (Himmelblau-4D,
  16 modes: ~62% fewer target calls, all modes found, identical global
  maximum); on unimodal targets at adequate convergence the rule already stops
  early, so the prior is a no-op there.
- **Pluggable sample file formats with an HDF5 binary option.** Sample I/O now
  goes through a format layer (`paraprof.sample_io`) that dispatches on the
  file extension: `.csv` (text, default) or `.h5`/`.hdf5` (HDF5 binary, ~half
  the size and faster, via the optional `h5py` extra — `pip install
  paraprof[hdf5]`). Both `samples_output_file` and `warm_start_file` accept any
  supported format. New public helpers: `read_samples`/`write_samples`
  (one-shot load/save), `combine_samples` (stream-merges files, mixing
  formats), and `create_sample_writer`.
- **Basin detection for the initial-optimization stage**, on by default.
  Replaces the fixed all-at-once batch of Latin-hypercube global L-BFGS-B
  starts with a *rolling* multistart: each converged optimum is clustered
  online into a registry of distinct optima, and a Boender-Rinnooy Kan Bayesian
  stopping rule (restricted to ROI-competitive optima) halts the stage once the
  expected number of undiscovered ROI optima falls below
  `basin_detection.undiscovered_threshold`, aborting any still-running
  optimizations at that point. `n_initial_optimizations` is now an upper bound
  rather than a fixed count. Knobs under `advanced_config['basin_detection']`:
  `undiscovered_threshold` (set to `0` to disable early stopping), `min_starts`,
  and `batch_size` (`None` = FD-aware auto: ≈ `n_workers` / the per-gradient
  finite-difference fan-out). The clustering tolerance is a fixed internal
  constant, not user-tunable. New sampler state `initial_optima_registry` plus
  the `register_initial_optimum`, `basin_detection_roi_stats`,
  `basin_detection_should_stop`, and `resolve_initial_opt_batch_size` helpers.
- **Convergence-gated basin registration.** Only initial-optimization runs that
  actually converge (terminate on the L-BFGS-B function tolerance, not by
  exhausting `lbfgsb_max_iter`) are counted as distinct optima for the stopping
  rule. A truncated descent still updates the global maximum, the solution
  pool, and `initial_maxima` — it just doesn't mint a spurious basin. This
  restores the Boender-Rinnooy Kan rule's precondition (local searches run to
  convergence); without it, a stiff target under a too-small `lbfgsb_max_iter`
  registered many pseudo-optima strewn along a valley (Rosenbrock-4D: 29 for a
  one-optimum function), inflating `W` so the rule ran to the cap. Gating
  collapses that to the true count (Rosenbrock 29→1, Himmelblau-4D 17→16) with
  no change to adequate-budget behaviour or grid quality, and makes `n_optima`
  wait for a genuinely converged optimum. Always on; no knob.

### Changed
- **Updated default settings.** `roi_threshold` now defaults to `4.0` (was
  `3.0`); `de.allow_early_DE_exit` now defaults to `True` (was off);
  `suspect_recheck.max_waves` now defaults to `10` (was `3`); and
  `suspect_recheck.polish_threshold` now defaults to `1e-3` (was `1e-4`).
- The default `n_initial_optimizations` is now a generous safe ceiling,
  `min(400, 50 * n_dims)`, since the stopping rule controls the actual spend. An
  explicit `n_initial_optimizations` overrides the default.
- **User-supplied gradient support** via the new `grad_func` constructor
  argument on `ProfileProjector`. When provided, the L-BFGS-B paths
  request `grad_func(params)` from workers alongside the target evaluation
  and skip the finite-difference evaluations the user covered. Partial
  gradients are supported: return a length-`n_dims` array with `NaN` for
  unknown components, or a `{dim_index: value}` dict for known components.
  Any uncovered dim still falls back to the configured
  `lbfgsb.gradient_method` (forward or central FD). DE paths are
  unchanged. New counters: `sampler.target_calls_saved_by_user_gradient`
  (FD calls avoided) and `sampler.user_gradient_errors` (grad_func
  failures that triggered FD fallback); both appear in the end-of-run
  summary. Sign convention: `grad_func` returns the gradient of the
  function being MAXIMIZED. The MPI broadcast format for `run_scan` is
  now a `(target_func, grad_func)` tuple; the worker still accepts the
  legacy bare-callable form so manual broadcasts continue to work.
- **Suspect-cell recheck** pass, on by default. Runs after standard patching
  to catch grid cells (including contiguous strips) that converged to a
  wrong optimum in the profiled dimensions but slipped past the
  fitness-only patching filter. Flags cells whose profiled-parameter
  vector is far (robust MAD threshold) from its neighbour-median, then
  re-evaluates each flagged cell against a small, diverse set of seeds
  (non-suspect neighbours, an extended Chebyshev-radius ring, and
  proximity samples from the cross-projection global pool); seeds that
  beat the cell by more than a tolerance trigger an L-BFGS-B polish.
  Subsequent waves propagate from updated cells the same way patching
  does, so a fix at the boundary of a stuck strip carries inward.
  Configurable via the new ``suspect_recheck`` sub-dict of
  ``advanced_config`` (see ``ProfileProjector`` docstring); also exposed
  as ``sampler.suspect_recheck_enabled`` etc. The whole pass is a no-op
  on perfectly-smooth surfaces.
- **Cross-projection knowledge transfer** for multi-projection scans, on by
  default. When `run_all_projections` runs more than one projection, the
  later projections automatically reuse evaluations from the earlier ones
  via two surgical hooks on the existing in-memory `global_solution_pool`:
  - On every projection after the first, `initial_maxima` are seeded from
    the pool (mapped onto the new projection's grid, best per cell, ROI
    filtered); when this fires the master skips the
    `n_initial_optimizations` global L-BFGS-B starts that would otherwise
    rediscover known maxima.
  - At every grid-cell activation, one random LHS slot in the population
    is replaced with the highest-fitness past evaluation whose
    projection-dim coordinates are closest to the cell.
  Both hooks are no-ops on the first projection and when the pool is
  empty. They are toggleable via the new ``cross_projection`` sub-dict
  of ``advanced_config``::

      ProfileProjector(..., advanced_config={
          'cross_projection': {
              'proximity_warm_start': False,        # disable per-cell hook
              'pool_seeded_initial_maxima': False,  # disable initial_maxima seeding
          },
      })

  and surface as ``sampler.proximity_warm_start`` /
  ``sampler.pool_seeded_initial_maxima`` instance attributes after
  construction (used by the benchmark for A/B testing).
  Benchmarks (`examples/run_proximity_warm_start_benchmark*.py`) on the
  full 6-projection 50x50 scans of Himmelblau-4D and Rosenbrock-4D show
  ~10% and ~50% reductions in target-function calls, respectively;
  Rosenbrock-6D (15 projections) drops 64%, Rastrigin-4D drops 70%.
- `global_pool_size` now auto-scales with target dimensionality:
  `clip(n_dims * DEFAULT_GLOBAL_POOL_PER_DIM, DEFAULT_GLOBAL_POOL_SIZE,
  DEFAULT_GLOBAL_POOL_MAX)`. The 4-D default is unchanged (10 000
  entries); higher-D scans get a proportionally larger pool so that the
  cross-projection knowledge accumulated by the hooks above isn't evicted
  in scans with many projections (`C(n_dims, 2)` grows quadratically in
  `n_dims`). The cap at `DEFAULT_GLOBAL_POOL_MAX` (100 000 entries)
  bounds master-side memory and the per-projection proximity-cache
  rebuild cost at very high `n_dims`.
- `ProfileProjector(warm_start_file=...)` — dedicated path for reading
  warm-start samples, separate from `samples_output_file`. Previously, the
  master would implicitly warm-start from `samples_output_file`; that
  coupling is gone. To preserve the old behaviour, set
  `warm_start_file=samples_output_file`.
- `InitialPointEvalJob` (`paraprof.jobs.InitialPointEvalJob`) — user-supplied
  `initial_points` are now evaluated through the standard master/result loop
  instead of a hand-rolled send/recv block. They are recorded in
  `samples_output_file` and `global_solution_pool` like every other
  evaluation. A new `INITIAL_POINTS_EVAL` stage runs before
  `INITIAL_OPTIMIZATION`.
- Simplified example scripts `examples/run_himmelblau_4d_simple.py` and
  `examples/run_rosenbrock_4d_simple.py` showing the trimmed user API.
- New module-level constants in `sampler.py` for the DE/activation/patching
  knobs that benchmarking showed do not affect ROI grid quality.
- **Host-framework integration API** for embedding paraprof inside an
  external master/worker MPI loop (e.g. as a ScannerBit plugin):
  - `worker_main(comm, myrank, target_func=None)` accepts a pre-supplied
    target function instead of waiting on `comm.bcast`. Useful when the
    target function is a bound method that cannot be pickled.
  - `ProfileProjector(parameter_names=...)` enables projection `dims` to
    be specified by parameter name (string), in addition to integer index.
  - New `paraprof.run_scan(comm, sampler, projections, ...,
    broadcast_target_func=True)` convenience helper that bundles the
    target-function broadcast, `run_all_projections`, and `terminate_workers`
    into a single master-side call.
- `GAMBIT_plugin/gambit_paraprof.py`: ScannerBit plugin that exposes
  paraprof as a scanner inside GAMBIT, plus `GAMBIT_plugin/README.md` and
  a `paraprof_example.yaml` snippet.

### Changed
- **Trimmed the user-tunable surface by roughly 2/3.** After the cleanup
  the constructor exposes 8 core kwargs and `advanced_config` exposes
  ~7 keys across 4 sub-dicts (was ~30 keys across 8 sub-dicts).
- `lbfgsb_polish` constructor argument now stored as `self.lbfgsb_polish`
  (was inconsistently stored as `self.lbfgsb_refinement`).
- README updated: corrected per-projection key names, added an
  `advanced_config` reference table, refreshed the Quick Start example
  to use the context-manager pattern, refreshed the Project Structure
  layout, and pointed users at the new `_simple` example scripts.

### Removed
- **CMA-ES optimization path.** Benchmarking showed it took ~21x more
  target evaluations than DE/L-BFGS-B for the same answer on the test
  suite. Deleted `jobs/cmaes_job.py`, the `CMAES_LOOP` master stage, the
  `create_cmaes_generation_jobs` sampler method, all `cmaes_*`
  attributes, and the `cmaes` advanced_config sub-dict.
  `optimization_method` is now restricted to `{'de', 'lbfgsb'}`.
- **Coordinate-descent refinement path.** It only saved a handful of
  calls vs L-BFGS-B refinement and added another job class. Deleted
  `jobs/cd_job.py`, the `use_cd_refinement` constructor argument, the
  `cd_*` attributes, and the `cd` advanced_config sub-dict. Refinement
  now always uses L-BFGS-B.
- **GP emulator pre-screening.** Off by default; the path was slow on
  the small benchmark and 16 of 17 emulator tests were failing on main.
  Deleted `emulator_utils.py`, the `use_emulator` constructor argument,
  all `emulator_*` attributes, the `emulator` advanced_config sub-dict,
  the per-grid-point and global eval caches that only fed the GP, and
  the worker-side pre-screening block. `pyproject.toml`'s optional
  `[emulator]` extra was renamed to `[clustering]` (scikit-learn is
  still optionally used by refinement clustering).
- **Six low-signal advanced_config knobs hidden** (moved to module-level
  constants, defaults unchanged): `de.mutation_strategy`,
  `de.pbest_fraction`, `de.neighbor_pull_probability`, `global_pool_size`,
  `patching.n_neighbors`, `activation.mix_ratios`. Gold-standard grid
  comparisons on Rosenbrock-4D showed each had no measurable effect on
  ROI grid quality.
- Stale `test_cd_refinement.py` at the repo root (it imported the
  pre-rename class `GridAnchoredDESampler` and was non-functional).
- Stale tests covering the removed features: `test_de_prescreening.py`,
  `test_emulator_utils.py`, `test_emulator_refinement.py`, and a
  `test_mutation_strategy_validation` test that tested a non-existent
  constructor kwarg.

### Fixed
- 1-D profile plots: confidence-level lines were drawn at ΔlogL = -1.0
  ("68% CL") and -4.0 ("95% CL"). Those deltas don't match the Wilks
  1-DOF mapping; the correct values are -0.5 and -1.92. Updated the
  defaults so the labels match the geometry. The 2-D contour defaults
  ([-1, -3]) were already correct for 2 DOF and are unchanged.
- `DEGridPointJob` could hang the master if `parent_pool` was below the
  three-parent minimum (or below two in the `current-to-pbest/1` branch):
  the per-individual `continue` did not decrement `evals_remaining`, so
  the job never marked itself finished. The upstream guard in
  `create_de_generation_jobs` made this practically unreachable, but the
  job is now defensively safe on its own.
- Initial-point evaluations no longer bypass `_register_target_call` /
  `_update_global_pool`, so they now appear in `samples_output_file` and
  in the global solution pool. The stray `sampler.global_best_params`
  assignment (never initialised, never read) was removed in the same
  refactor.
- `ConfigurationError`, `InvalidBoundsError`, and `InvalidProjectionError`
  were imported only inside `__init__` but referenced from
  `_reset_for_new_projection`; promoted to module scope. Without this
  fix, passing an unknown `optimization_method` raised `NameError`
  instead of `ConfigurationError`.
- `__del__` now guards against partially-initialised objects, removing
  a noisy `AttributeError: '_file_closed'` that surfaced as an unraisable
  exception in pytest output.
- README documented several per-projection keys that did not exist in
  the code (`enable_refinement`, `refinement_factor`, `patching_coarse`,
  `patching_refined`, `lbfgsb_refinement`); replaced with the actual keys.

## [1.0.0] - 2025-11-11

### Added
- Initial release of ParaProf
- Grid-Anchored Differential Evolution sampler
- MPI-based parallel execution
- Support for 1D, 2D, and N-D profile likelihood projections
- Automatic grid refinement with interpolation
- Multiple DE mutation strategies
- L-BFGS-B local optimization
- Patching algorithm for gradient-based refinement
- Comprehensive benchmark test functions
- Visualization tools for profile likelihood plots
- Direct evaluation mode for full-dimensional grids
- Warm-start capability across projections
- Global solution pool for cross-projection knowledge transfer

[Unreleased]: https://github.com/anderkve/paraprof/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/anderkve/paraprof/releases/tag/v1.0.0
