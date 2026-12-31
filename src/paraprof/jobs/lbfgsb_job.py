"""L-BFGS-B optimization job for asynchronous gradient-based optimization."""
import collections

import numpy as np

from ..derived_constants import PROJECT_MARGIN, EDGE_MARGIN
from ..emulation import trusted_components
from .base import Job

ARMIJO_C1 = 1e-4
# First trial displacement of a line search without curvature information and
# longest trial displacement, as fractions of the bound extent.
FIRST_STEP = 0.1
MAX_STEP = 0.5
# Ratio between consecutive trial steps of the backtracking ladder, and the
# cap on its rungs (see _start_line_search).
LADDER_FACTOR = 0.5
MAX_LADDER_RUNGS = 60
# Rungs beyond the one being decided that idle workers may evaluate early.
LOOKAHEAD = 8

# A finite-difference Hessian costs n(n+3)/2 evaluations; it is measured for
# runs over at most this many parameters.
HESSIAN_MAX_DIMS = 12
# A Hessian is measured again, at most HESSIAN_MAX_REFRESH times per run, when
# the line search cut the step HESSIAN_REFRESH_RUNG times, the run is further
# than HESSIAN_REFRESH_DISTANCE (fraction of the bound extent) from where the
# Hessian was measured, and the step gained more than HESSIAN_REFRESH_GAIN
# tolerances. Near the end of a run the evaluations would not be repaid.
HESSIAN_REFRESH_RUNG = 2
HESSIAN_REFRESH_DISTANCE = 0.05
HESSIAN_REFRESH_GAIN = 100.0
HESSIAN_MAX_REFRESH = 3
# Eigenvalues of the finite-difference Hessian are kept at least this fraction
# of the largest one in magnitude, and made positive.
HESSIAN_EIG_FLOOR = 1e-4

GRID_JOB_TYPES = ('LBFGSB', 'LBFGSB_LOOP', 'PATCHING_LBFGSB', 'DERIVED_RECHECK_LBFGSB')

# Trial steps along a gradient with predicted components before the gradient
# is measured.
MAX_RUNGS_PREDICTED = 2


class LBFGSBJob(Job):
    """Self-contained async L-BFGS-B run (initial eval, gradient, line search, history).

    Works in bound-normalised coordinates z = (x - lower) / (upper - lower):
    gradients, curvature pairs and step lengths refer to z.

    A periodic parameter (``ProfileProjector(periodic=...)``) has no bounds
    to stop at. A trial point that leaves its range is wrapped to the other
    side when it is evaluated or accepted; the step is measured before that.

    The line search tries a fixed ladder of steps alpha_0 * factor**j and
    accepts the first rung that passes the Armijo test, so the master may
    evaluate later rungs early (see `speculate`) without changing the result.

    With `hessian` the run also measures a finite-difference Hessian with the
    gradient (n(n+3)/2 evaluations) and starts the L-BFGS recursion from its
    inverse. A cell takes the Hessian of a finished neighbour instead.

    For grid-anchored LBFGSB jobs the run starts with a neighbor-test
    step: if a finished neighbor has better fitness at our cell, we
    adopt its params and seed the (s, y) history from its optimizer state.

    A cell run of a projection over derived quantities sees the target minus
    the anchoring penalty. Its gradient probes also give the Jacobian of the
    derived quantities, and each step is constrained to the cell
    (``_constrained_direction``), with a merit function in the line search.
    """
    def __init__(self, job_id, job_type, sampler, opt_dims, start_params,
                 grid_idx, start_params_full, seed_history=None, start_fitness=-np.inf):

        super().__init__(job_id, job_type, sampler)

        # The end points of the global starts are compared to count the
        # optima, so those runs keep their own tolerance.
        self.lbfgsb_ftol = (sampler.lbfgsb_ftol if job_type == 'INITIAL_OPTIMIZATION'
                            else sampler.lbfgsb_cell_ftol)
        self.lbfgsb_max_iter = sampler.lbfgsb_max_iter
        self.lbfgsb_gradient_method = sampler.lbfgsb_gradient_method
        if self.lbfgsb_gradient_method not in ("central", "forward"):
            raise Exception(f"Gradient method {self.lbfgsb_gradient_method} not implemented.")
        # Finite-difference step, as a fraction of each parameter's bound
        # extent. A trial step shorter than this cannot be told from its start.
        self.fd_step = sampler.lbfgsb_fd_step_value
        # An accepted step that changes f by less than a few times the noise
        # of the target (0 if unknown) is as converged as the run can get.
        self.ftol_eff = max(self.lbfgsb_ftol, 4.0 * sampler.lbfgsb_noise)

        self.grid_idx = grid_idx
        # Cell run of a projection over derived quantities. It needs the
        # finite-difference probes for the Jacobian, so it ignores grad_func.
        self._derived = bool(sampler.derived_mode and grid_idx is not None)
        # When True we piggyback compute_gradient=True on value-evaluating tasks.
        self.has_user_grad = sampler.grad_func is not None and not self._derived
        # An emulator (emulation.py) learns the gradients this run measures
        # and may predict components of a gradient in place of probes.
        emulation = sampler.emulation
        self._emulation = (emulation if emulation is not None and emulation.gradients
                           and not self._derived and not self.has_user_grad else None)
        self._g_predicted = False    # the current gradient has predicted components
        self._measure_all = False    # the next gradient is measured in full
        # (s, g_old, pair kept) of the step to the current point, if its
        # curvature pair came from a gradient with predicted components.
        self._predicted_pair = None
        self.opt_dims = opt_dims
        self.n_opt_dims = len(opt_dims)

        b = np.asarray(sampler.bounds, dtype=float)[list(opt_dims)]
        self._lo = b[:, 0]
        self._hi = b[:, 1]
        self._scale = self._hi - self._lo
        self._periodic = sampler._periodic_mask[list(opt_dims)]
        self._any_periodic = bool(self._periodic.any())

        # start_params are the partial parameters corresponding to opt_dims;
        # start_params_full is the full vector for the initial eval.
        self.start_params_partial = np.asarray(start_params, dtype=float)
        self.start_params_full = start_params_full
        self.start_fitness = start_fitness
        self.improvement = 0.0

        if self.type == 'LBFGSB':
            self.status = 'NEEDS_NEIGHBOR_TEST'
            self.fallback_params = self.start_params_partial
        else:
            self.status = 'NEEDS_INITIAL_F'

        self.current_params = self.start_params_partial
        self.current_fitness = -np.inf   # likelihood (maximize)
        self.current_objective = np.inf  # objective = -likelihood (minimize)
        self.current_gradient = None     # d objective / d z

        # Derived projection: the derived values at the current point and
        # the objective there without the anchoring penalty.
        self._current_derived = None
        self._current_raw = None
        if self._derived and start_params_full is not None:
            self._current_derived = sampler._cached_derived_full(start_params_full)
        # (Jacobian of the derived quantities in z, their values) at the last gradient.
        self._jac = None
        # Weight of the distance outside the cell in the merit function.
        self._merit_mu = None

        # Curvature pairs, in normalised coordinates.
        self.s_hist = collections.deque(maxlen=10)
        self.y_hist = collections.deque(maxlen=10)
        self.use_hessian = 0 < self.n_opt_dims <= HESSIAN_MAX_DIMS and not self.has_user_grad
        self.hessian_step = sampler.lbfgsb_hessian_step_value()
        # Inverse Hessian of the objective in z, from a neighbour, from the
        # sampler's hint, or measured by the run. None: not known. The array
        # is shared between jobs and never modified in place.
        self.Hinv = None
        self._hessian_z = None           # where this run measured its Hessian
        self._hessian_refreshes = 0
        # Cap on the trial displacement of the next line search (set in _accept).
        self._trust = None
        if seed_history:
            self._seed_curvature(seed_history)
        if self.use_hessian and self.Hinv is None and self.type != 'INITIAL_OPTIMIZATION':
            hint = sampler.lbfgsb_hessian_hint
            if hint is not None and hint.shape == (self.n_opt_dims, self.n_opt_dims):
                self.Hinv = hint
        self.last_gamma = None

        self.iteration = 0
        # True if the run ended at a stationary point within its resolution
        # (function tolerance met, or no trial step down to the finite-difference
        # step improves), not by running out of iterations.
        self.converged = False

        self.pending_s_k = None
        self.pending_g_old = None

        self.neighbor_params_to_test = None

        # Gradient evaluations by id. A gradient may be requested for a point
        # whose value is still in flight (see speculate).
        self._grads = {}
        self._next_gid = 0
        self._gid = None       # gradient the run is waiting for
        self._ls = None        # state of the current line search

    def _get_partial_params_from_full(self, full_params):
        """Slice a full parameter vector down to opt_dims."""
        return np.asarray(full_params, dtype=float)[list(self.opt_dims)]

    def _into_bounds(self, x):
        """``x`` (opt-dim slice) clipped to the bounds; periodic parameters are wrapped."""
        if self._any_periodic:
            x = np.where(self._periodic, self._lo + np.mod(x - self._lo, self._scale), x)
        return np.clip(x, self._lo, self._hi)

    def _construct_full_params_for_task(self, partial_params_to_eval):
        """Full bounded parameter vector for a worker task (global or grid-anchored)."""
        bounded = self._into_bounds(partial_params_to_eval)
        if self.grid_idx is None:
            return bounded
        return self.sampler._construct_params(self.grid_idx, bounded)

    def _value(self, result):
        """The value this run maximises for an evaluation."""
        if not self._derived:
            return result['target_val']
        return self.sampler.fitness_for_cell(result, self.grid_idx)

    def _coords(self, derived):
        """The projection's derived quantities in ``derived``; None if missing or not finite."""
        if derived is None:
            return None
        d = self.sampler._as_derived_array(derived)
        if d is None:
            return None
        q = d[self.sampler.derived_idx]
        return q if np.all(np.isfinite(q)) else None

    def _ctx(self, sub_type, **extra):
        return {'type': self.type, 'job_id': self.id, 'sub_type': sub_type, **extra}

    def _seed_curvature(self, state):
        """Take the curvature of another run's ``optimizer_state``."""
        hinv = state.get('Hinv')
        if self.use_hessian and hinv is not None:
            # The Hessian carries the curvature; the pairs were built on the
            # other run's start and are not reused with it.
            self.Hinv = hinv
        else:
            self.s_hist.extend(state['s'])
            self.y_hist.extend(state['y'])

    def start(self):
        """Return the first task(s) for this job."""
        tasks = self._start()
        if not tasks and self._is_finished and self.n_opt_dims > 0:
            # A predicted gradient ended the run at its start point. The
            # master finalises a job when a result of it arrives, so one task
            # goes out that the master answers itself.
            self._is_finished = False
            return [{'params': self.start_params_full,
                     'context': self._ctx('LBFGS_LOCAL', local=True)}]
        return tasks

    def _start(self):
        if self.n_opt_dims == 0:
            self.sampler.logger.warning(
                f"LBFGSBJob {self.id} ({self.type}) created with zero opt_dims; "
                "finishing immediately. This usually indicates the caller should "
                "be using a direct evaluation path instead."
            )
            self.success = False
            self._is_finished = True
            return []

        if self.status == 'NEEDS_NEIGHBOR_TEST':
            best_neighbor_state = None
            best_neighbor_idx = None
            best_neighbor_fitness = -np.inf

            for neighbor_idx in self.sampler._get_valid_neighbors(self.grid_idx):
                if neighbor_idx in self.sampler.population:
                    neighbor_state = self.sampler.population[neighbor_idx]
                    # Neighbour must be done and have an optimizer state
                    if (neighbor_state['status'] == 'done') and \
                       (neighbor_state.get('optimizer_state') is not None):

                        if neighbor_state['best_fitness'] > best_neighbor_fitness:
                            best_neighbor_fitness = neighbor_state['best_fitness']
                            best_neighbor_state = neighbor_state
                            best_neighbor_idx = neighbor_idx

            if best_neighbor_state:
                # Seed the history
                self.s_hist.clear()
                self.y_hist.clear()
                self._seed_curvature(best_neighbor_state['optimizer_state'])

                # Neighbour's best params to test
                neighbor_best_idx = np.argmax(best_neighbor_state['fitnesses'])
                self.neighbor_params_to_test = self.sampler._seed_for_cell(
                    best_neighbor_idx, best_neighbor_state['profiled_params'][neighbor_best_idx],
                    self.grid_idx)

                # Evaluate the neighbour's best params at this cell.
                full_params_test = self.sampler._construct_params(self.grid_idx, self.neighbor_params_to_test)

                context = self._ctx('LBFGS_NEIGHBOR_TEST', compute_gradient=self.has_user_grad)
                if not self._derived and not self.has_user_grad:
                    # the value only counts if it beats the cell's own start
                    context['beat'] = float(self.start_fitness)
                return [{'params': full_params_test, 'context': context}]

            # No valid neighbor found, skip test and just evaluate our own params
            self.status = 'NEEDS_INITIAL_F'

        if self.status == 'NEEDS_INITIAL_F':
            # A cell job knows the value at its start point. Evaluate it again
            # only to collect a user gradient or missing derived values there.
            if (np.isfinite(self.start_fitness) and not self.has_user_grad
                    and not (self._derived and self._coords(self._current_derived) is None)):
                self._set_current(self.start_params_partial, self.start_fitness,
                                  derived=self._current_derived)
                return self._begin_gradient(self._new_gid())
            return [{'params': self.start_params_full,
                     'context': self._ctx('LBFGS_INITIAL_F',
                                          compute_gradient=self.has_user_grad)}]

        # Should not be reached
        return []

    def _set_current(self, params_partial, fitness, derived=None, raw=None):
        """``derived`` and ``raw`` (the target value) are used in a derived
        projection only."""
        self.current_params = self._into_bounds(params_partial)
        self.current_fitness = fitness
        self.current_objective = -fitness
        if self._derived:
            self._current_derived = derived
            q = self._coords(derived)
            if raw is None and q is not None and np.isfinite(fitness):
                raw = fitness - self.sampler.derived_penalised_value(0.0, q, self.grid_idx)
            self._current_raw = None if raw is None else -raw

    def process_result(self, result):
        """Main dispatcher for L-BFGS-B state machine."""
        context = result['context']
        sub_type = context.get('sub_type', 'NONE')

        if sub_type == 'LBFGS_LOCAL':
            self._is_finished = True
            return []

        if sub_type == 'LBFGS_NEIGHBOR_TEST':
            neighbor_fitness = self._value(result)
            if neighbor_fitness > self.start_fitness:
                self._set_current(self.neighbor_params_to_test, neighbor_fitness,
                                  derived=result.get('derived'), raw=result['target_val'])
                user_grad = result.get('user_gradient')
            else:
                # Fall back to our own params; discard the gradient since it
                # was computed at the neighbor's params, not ours.
                self._set_current(self.fallback_params, self.start_fitness,
                                  derived=self._current_derived)
                user_grad = None
            if not np.isfinite(self.current_fitness):
                return self._finish(success=False)
            return self._begin_gradient(self._new_gid(), user_grad_full=user_grad)

        if sub_type == 'LBFGS_INITIAL_F':
            self._set_current(self._get_partial_params_from_full(result['params']),
                              self._value(result),
                              derived=result.get('derived'), raw=result['target_val'])
            if not np.isfinite(self.current_fitness):
                # Nothing to climb from an invalid point.
                return self._finish(success=False)
            return self._begin_gradient(self._new_gid(),
                                        user_grad_full=result.get('user_gradient'))

        if sub_type in ('LBFGS_GRADIENT', 'LBFGS_HESSIAN'):
            return self._process_gradient_result(result)

        if sub_type == 'LBFGS_LINE_SEARCH':
            return self._process_line_search_result(result)

        return []

    def _new_gid(self):
        gid = self._next_gid
        self._next_gid += 1
        return gid

    def _user_grad_opt(self, user_grad_full):
        """Slice the user gradient (of target_func) to opt_dims and flip the
        sign for the objective. NaN entries stay NaN (need FD)."""
        if user_grad_full is None:
            return np.full(self.n_opt_dims, np.nan)
        sliced = np.asarray(user_grad_full, dtype=float)[list(self.opt_dims)]
        return np.where(np.isfinite(sliced), -sliced, np.nan)

    def _make_gradient(self, gid, x, user_grad_full=None):
        """Plan the probes of the gradient at x (opt-dim slice).

        A probe steps into the box: a forward step that would leave it is
        replaced by a backward one, so a parameter on its upper bound still
        gets a derivative and no probe coincides with x. A periodic parameter
        has room on both sides.
        """
        h = self.fd_step * self._scale
        ug = self._user_grad_opt(user_grad_full)
        if self._emulation is not None:
            ug = self._predicted_gradient(x)
        probes = {}
        per_dim_cost = 2 if self.lbfgsb_gradient_method == "central" else 1
        for i in range(self.n_opt_dims):
            if np.isfinite(ug[i]):
                if self._emulation is None:
                    self.sampler.target_calls_saved_by_user_gradient += per_dim_cost
                continue
            up_ok = self._periodic[i] or x[i] + h[i] <= self._hi[i]
            dn_ok = self._periodic[i] or x[i] - h[i] >= self._lo[i]
            if self.lbfgsb_gradient_method == "central" and up_ok and dn_ok:
                signs = (1, -1)
            elif up_ok or not dn_ok:
                signs = (1,)
            else:
                signs = (-1,)
            for sign in signs:
                probes[(i, sign)] = None
        # Derived projections: 'dq' and 'q0' are the derived values at the
        # probes and at x, 'f_raw' the objective at x without the penalty.
        self._grads[gid] = {'x': x, 'h': h, 'user': ug, 'probes': probes,
                            'sent': set(), 'f': None, 'hess': None,
                            'dq': {}, 'q0': None, 'f_raw': None}

    def _curvature(self):
        """The inverse Hessian of the objective in z that the next step would
        use, as a matrix. None if the run has no curvature yet."""
        columns = [self._two_loop(e) for e in np.eye(self.n_opt_dims)]
        if columns[0] is None:
            return None
        H = -np.column_stack(columns)
        return 0.5 * (H + H.T)

    def _predicted_gradient(self, x):
        """Per optimised parameter: the emulator's derivative of the objective
        where it may stand in for a finite difference (``trusted_components``),
        NaN where the derivative is measured."""
        nan = np.full(self.n_opt_dims, np.nan)
        if self._measure_all:
            self._measure_all = False
            return nan
        H = self._curvature()
        if H is None:
            return nan
        mean, sigma = self._emulation.predict_gradient(
            self._construct_full_params_for_task(x), self.opt_dims)
        g = -mean * self._scale
        s = self._emulation.gradient_sigmas * sigma * self._scale
        # A global start ends on a measured gradient (see _end).
        use = trusted_components(g, s, H, self.ftol_eff,
                                 may_end=self.type != 'INITIAL_OPTIMIZATION')
        return np.where(use, g / self._scale, np.nan)

    def _gradient_noise(self):
        """Standard deviation of a finite-difference derivative by each
        optimised parameter from the noise of the target (0 if not known)."""
        factor = np.sqrt(0.5) if self.lbfgsb_gradient_method == 'central' else np.sqrt(2.0)
        return factor * self.sampler.lbfgsb_noise / (self.fd_step * self._scale)

    def _remeasure(self):
        """Measure the whole gradient at the current point and go on from there."""
        if self._predicted_pair is not None:
            # The measured gradient makes the curvature pair of the last step anew.
            self.pending_s_k, self.pending_g_old, kept = self._predicted_pair
            if kept:
                self.s_hist.pop()
                self.y_hist.pop()
        self._measure_all = True
        return self._begin_gradient(self._new_gid())

    def _end(self, converged, bounded=False):
        """End the run, unless only the emulator says so.

        With predicted components in the gradient the run goes on from a
        measured gradient instead. The exception is a cell run that ends
        because the expected gain is below the tolerance (``bounded``):
        ``trusted_components`` has bounded that gain. The end points of the
        global starts are compared with each other, so those always end on a
        measured gradient.
        """
        if self._g_predicted and not (bounded and self.type != 'INITIAL_OPTIMIZATION'):
            return self._remeasure()
        return self._finish(converged=converged)

    def _add_hessian_probes(self, gid):
        """Plan the second-difference probes of the Hessian at the point of gradient gid.

        Per dimension two points, x + s h e_i and x - s h e_i (or x + 2 s h e_i
        where x - s h e_i would leave the box), and per pair one point,
        x + s_i h e_i + s_j h e_j. The sign s_i points into the box.
        """
        g = self._grads[gid]
        x = g['x']
        n = self.n_opt_dims
        h = self.hessian_step * self._scale
        sign = np.where(self._periodic | (x + h <= self._hi), 1.0, -1.0)
        offsets = {}
        for i in range(n):
            e = np.zeros(n)
            e[i] = sign[i] * h[i]
            offsets[('d', i, 1)] = e
            far = x[i] - sign[i] * h[i]
            central = self._periodic[i] or self._lo[i] <= far <= self._hi[i]
            offsets[('d', i, -1 if central else 2)] = (-e if central else 2 * e)
        for i in range(n):
            for j in range(i + 1, n):
                e = np.zeros(n)
                e[i] = sign[i] * h[i]
                e[j] = sign[j] * h[j]
                offsets[('m', i, j)] = e
        g['hess'] = {'sign': sign, 'offsets': offsets, 'vals': dict.fromkeys(offsets)}

    def _hessian_task(self, gid, key):
        g = self._grads[gid]
        return {'params': self._construct_full_params_for_task(g['x'] + g['hess']['offsets'][key]),
                'context': self._ctx('LBFGS_HESSIAN', hkey=key, gid=gid)}

    def _assemble_hessian(self, g):
        """Inverse of the finite-difference Hessian (normalised coordinates),
        with its eigenvalues made positive; None if a probe was invalid."""
        hs = g['hess']
        n = self.n_opt_dims
        # Derived projection: Hessian of the target without the penalty,
        # which has a kink at the faces of the cell.
        f0 = g['f_raw'] if self._derived else g['f']
        v = hs['vals']
        if f0 is None:
            return None
        if not all(np.isfinite(val) for val in v.values()):
            return None
        hz = self.hessian_step            # the step in normalised units
        H = np.zeros((n, n))
        for i in range(n):
            f1 = v[('d', i, 1)]
            if ('d', i, -1) in v:
                H[i, i] = (f1 - 2.0 * f0 + v[('d', i, -1)]) / hz ** 2
            else:
                H[i, i] = (v[('d', i, 2)] - 2.0 * f1 + f0) / hz ** 2
        for i in range(n):
            for j in range(i + 1, n):
                mixed = (v[('m', i, j)] - v[('d', i, 1)] - v[('d', j, 1)] + f0) / hz ** 2
                H[i, j] = H[j, i] = hs['sign'][i] * hs['sign'][j] * mixed
        w, V = np.linalg.eigh(H)
        wmax = float(np.max(np.abs(w)))
        if not np.isfinite(wmax) or wmax == 0.0:
            return None
        w = np.maximum(np.abs(w), HESSIAN_EIG_FLOOR * wmax)
        return (V / w) @ V.T

    def _probe_task(self, gid, key):
        g = self._grads[gid]
        i, sign = key
        x_step = g['x'].copy()
        x_step[i] += sign * g['h'][i]
        g['sent'].add(key)
        return {'params': self._construct_full_params_for_task(x_step),
                'context': self._ctx('LBFGS_GRADIENT', dim=i, sign=sign, gid=gid)}

    def _begin_gradient(self, gid, user_grad_full=None, measure_hessian=False):
        """Wait for the gradient at the current point; returns the probes not yet sent."""
        if gid not in self._grads:
            self._make_gradient(gid, self.current_params, user_grad_full)
        g = self._grads[gid]
        g['f'] = self.current_objective
        g['f_raw'] = self._current_raw
        g['q0'] = self._current_derived
        self._gid = gid
        self._ls = None
        self.status = 'NEEDS_GRADIENT'
        # Drop gradients requested for trial points that were not accepted.
        for other in [k for k in self._grads if k != gid]:
            del self._grads[other]
        tasks = [self._probe_task(gid, key) for key in g['probes'] if key not in g['sent']]
        if self.use_hessian and (self.Hinv is None or measure_hessian):
            self._add_hessian_probes(gid)
            tasks += [self._hessian_task(gid, key) for key in g['hess']['vals']]
        if self._gradient_complete(g):
            return self._finalize_gradient_and_line_search()
        return tasks

    @staticmethod
    def _gradient_complete(g):
        return (all(v is not None for v in g['probes'].values())
                and (g['hess'] is None or all(v is not None for v in g['hess']['vals'].values())))

    def _process_gradient_result(self, result):
        """Processes a returned likelihood evaluation for a gradient or Hessian calculation."""
        context = result['context']
        g = self._grads.get(context['gid'])
        if g is None:
            return []          # probe of a trial point that was not accepted
        if context['sub_type'] == 'LBFGS_HESSIAN':
            g['hess']['vals'][context['hkey']] = -result['target_val']
        else:
            key = (context['dim'], context['sign'])
            g['probes'][key] = -self._value(result)  # objective
            if self._derived:
                g['dq'][key] = result.get('derived')
        if (self.status == 'NEEDS_GRADIENT' and context['gid'] == self._gid
                and self._gradient_complete(g)):
            return self._finalize_gradient_and_line_search()
        return []

    def _assemble_gradient(self, g):
        """Gradient of the objective with respect to z."""
        grad = np.zeros(self.n_opt_dims)
        f0 = g['f']
        for i in range(self.n_opt_dims):
            if np.isfinite(g['user'][i]):
                grad[i] = g['user'][i]
                continue
            fp = g['probes'].get((i, 1))
            fm = g['probes'].get((i, -1))
            h = g['h'][i]
            if fp is not None and fm is not None:
                grad[i] = (fp - fm) / (2 * h)
            elif fp is not None:
                grad[i] = (fp - f0) / h
            else:
                grad[i] = (f0 - fm) / h
        # A probe on an invalid point (objective +inf) says nothing about the slope.
        grad = np.where(np.isfinite(grad), grad, 0.0)
        return grad * self._scale

    def _assemble_jacobian(self, g):
        """``(J, q0)``: the Jacobian of the derived quantities in z from the
        gradient probes, and their values at its point. None if one is missing."""
        q0 = self._coords(g['q0'])
        if q0 is None:
            return None
        J = np.zeros((len(q0), self.n_opt_dims))
        for i in range(self.n_opt_dims):
            qp = self._coords(g['dq'].get((i, 1)))
            qm = self._coords(g['dq'].get((i, -1)))
            h = g['h'][i]
            if qp is not None and qm is not None:
                J[:, i] = (qp - qm) / (2 * h)
            elif qp is not None:
                J[:, i] = (qp - q0) / h
            elif qm is not None:
                J[:, i] = (q0 - qm) / h
            else:
                return None
        J = J * self._scale[None, :]
        return (J, q0) if np.all(np.isfinite(J)) else None

    def _finalize_gradient_and_line_search(self):
        """Assemble grad (user-supplied + FD), update history, start the line search."""
        store = self._grads[self._gid]
        g_new = self._assemble_gradient(store)
        self.current_gradient = g_new
        if self._emulation is not None:
            measured = ~np.isfinite(store['user'])
            self._g_predicted = not measured.all()
            self._emulation.gradient_components_predicted += int((~measured).sum())
            if measured.any():
                dims = [d for d, m in zip(self.opt_dims, measured) if m]
                self._emulation.learn_gradient(
                    self._construct_full_params_for_task(store['x']), dims,
                    (-g_new / self._scale)[measured], self._gradient_noise()[measured])
        if self._derived:
            self._jac = self._assemble_jacobian(store)

        if store['hess'] is not None:
            hinv = self._assemble_hessian(store)
            if hinv is not None:
                # A measured Hessian replaces what the run had, pairs included.
                self.Hinv = hinv
                self._hessian_z = (store['x'] - self._lo) / self._scale
                self.s_hist.clear()
                self.y_hist.clear()
                self.pending_s_k = None
                self.pending_g_old = None

        self._predicted_pair = None
        if self.pending_s_k is not None:
            s_k = self.pending_s_k
            y_k = g_new - self.pending_g_old
            # Relative curvature condition: y.s must be a non-negligible
            # fraction of |y| |s|.
            ys = float(np.dot(y_k, s_k))
            yn = float(np.linalg.norm(y_k))
            sn = float(np.linalg.norm(s_k))
            kept = ys > 1e-10 * max(yn * sn, 1e-30)
            if kept:
                self.s_hist.append(s_k)
                self.y_hist.append(y_k)
                self.last_gamma = ys / max(yn * yn, 1e-300)
            if self._g_predicted:
                self._predicted_pair = (s_k, self.pending_g_old, kept)
            self.pending_s_k = None
            self.pending_g_old = None

        return self._start_line_search()

    def _two_loop(self, grad):
        """L-BFGS direction -H grad, or None without usable curvature pairs.

        Pairs failing the curvature condition are skipped so a degenerate dot
        product can't produce inf/nan rho.
        """
        usable_pairs = []
        for s, y in zip(self.s_hist, self.y_hist):
            ys = float(np.dot(y, s))
            if ys > 1e-30:
                usable_pairs.append((s, y, ys))
        if not usable_pairs and self.Hinv is None:
            return None

        q = grad
        a = []
        for s, y, ys in reversed(usable_pairs):
            alpha = np.dot(s, q) / ys
            q = q - alpha * y
            a.append(alpha)

        if self.Hinv is not None:
            z = self.Hinv @ q
        else:
            s_last, y_last, _ = usable_pairs[-1]
            yy = float(np.dot(y_last, y_last))
            gamma = float(np.dot(s_last, y_last)) / yy if yy > 1e-30 else 1.0
            z = gamma * q

        for (s, y, ys), alpha in zip(usable_pairs, reversed(a)):
            beta = np.dot(y, z) / ys
            z = z + s * (alpha - beta)
        return -z

    def _bounded_newton(self, g, z):
        """Newton step in the subspace of the parameters that are free to move.

        A parameter on a bound whose gradient pushes it outward is held, and
        the step of the others is taken with the Hessian restricted to them,
        (H_FF)^-1 = Hinv_FF - Hinv_FA (Hinv_AA)^-1 Hinv_AF. Projecting the
        unconstrained step instead would leave the free parameters with a step
        computed as if the held ones could move. Returns None when no
        parameter is held or no Hessian is known.
        """
        if self.Hinv is None:
            return None
        held = (((z <= 0.0) & (g > 0.0)) | ((z >= 1.0) & (g < 0.0))) & ~self._periodic
        if not held.any():
            return None
        free = ~held
        d = np.zeros(self.n_opt_dims)
        if not free.any():
            return d
        Hi = self.Hinv
        reduced = Hi[np.ix_(free, free)] - Hi[np.ix_(free, held)] @ np.linalg.solve(
            Hi[np.ix_(held, held)], Hi[np.ix_(held, free)])
        d[free] = -reduced @ g[free]
        return d

    def _project(self, d, z):
        """Zero the components that push a parameter sitting on a bound outward."""
        d = d.copy()
        d[(z <= 0.0) & (d < 0.0) & ~self._periodic] = 0.0
        d[(z >= 1.0) & (d > 0.0) & ~self._periodic] = 0.0
        return d

    def _inverse_hessian(self, g, z, plain=False):
        """``(apply, scaled)``: ``apply(v)`` is the inverse Hessian of the model
        times ``v``, as ``_bounded_newton`` and ``_two_loop`` use it. ``plain``:
        a multiple of the identity. ``scaled`` as in ``_start_line_search``."""
        n = self.n_opt_dims
        held = (((z <= 0.0) & (g > 0.0)) | ((z >= 1.0) & (g < 0.0))) & ~self._periodic
        free = ~held
        has_pairs = any(float(np.dot(y, s_)) > 1e-30 for s_, y in zip(self.s_hist, self.y_hist))
        if not plain and self.Hinv is not None and held.any():
            if not free.any():
                return (lambda v: np.zeros(n)), True
            Hi = self.Hinv
            reduced = Hi[np.ix_(free, free)] - Hi[np.ix_(free, held)] @ np.linalg.solve(
                Hi[np.ix_(held, held)], Hi[np.ix_(held, free)])

            def apply(v):
                out = np.zeros(n)
                out[free] = reduced @ np.asarray(v, dtype=float)[free]
                return out
            return apply, True
        if not plain and (self.Hinv is not None or has_pairs):
            def apply(v):
                out = -self._two_loop(np.where(held, 0.0, v))
                out[held] = 0.0
                return out
            return apply, True
        gamma = self.sampler.lbfgsb_scale_hint(self.type)

        def apply(v):
            return np.where(held, 0.0, (gamma if gamma else 1.0) * np.asarray(v, dtype=float))
        return apply, bool(gamma)

    def _constrained_direction(self, g, z, plain=False):
        """``(d, scaled)``: the step of a cell of derived quantities.

        The faces of the cell that the step would cross, moved
        ``PROJECT_MARGIN`` inward, are linear constraints ``J_a d = r_a``. The
        step minimises the quadratic model subject to them:
        ``d = d_free - H^-1 J_a^T (J_a H^-1 J_a^T)^-1 (J_a d_free - r_a)``.
        Returns the free step if the constraints are dependent.
        """
        J, q0 = self._jac
        apply, scaled = self._inverse_hessian(g, z, plain)
        d_free = -apply(g)
        lo, hi = self.sampler._cell_box(self.grid_idx)
        w = hi - lo
        lo_m, hi_m = lo + PROJECT_MARGIN * w, hi - PROJECT_MARGIN * w
        tol = 1e-9 * w
        active = {}
        d = d_free
        for _ in range(len(q0)):
            q_pred = q0 + J @ d
            added = False
            for j in range(len(q0)):
                if j in active:
                    continue
                if q_pred[j] < lo_m[j] - tol[j]:
                    active[j] = lo_m[j]
                    added = True
                elif q_pred[j] > hi_m[j] + tol[j]:
                    active[j] = hi_m[j]
                    added = True
            if not added:
                break
            rows = sorted(active)
            Ja = J[rows]
            r = np.array([active[j] for j in rows]) - q0[rows]
            HJ = np.column_stack([apply(Ja[k]) for k in range(len(rows))])
            M = Ja @ HJ
            if not np.all(np.isfinite(M)) or np.linalg.cond(M) > 1e12:
                return d_free, scaled
            try:
                lam = np.linalg.solve(M, Ja @ d_free - r)
            except np.linalg.LinAlgError:
                return d_free, scaled
            d_new = d_free - HJ @ lam
            if not np.all(np.isfinite(d_new)):
                return d_free, scaled
            d = d_new
        return d, scaled

    def _merit_slope(self, g, d):
        """``(violation, slope)``: the distance of the current point outside
        the cell, and the slope along ``d`` of the merit function, objective
        + mu * violation. mu is raised if the slope would not be negative."""
        sampler = self.sampler
        viol = sampler._derived_margin_violation(self._jac[1], self.grid_idx, PROJECT_MARGIN)
        if self._merit_mu is None:
            self._merit_mu = sampler.derived_penalty_scale * sampler.roi_threshold
        gd = float(np.dot(g, d))
        if viol > 0 and gd - self._merit_mu * viol > -1e-12:
            self._merit_mu += 2.0 * max(gd, 0.0) / viol
        return viol, gd - self._merit_mu * viol

    def _start_line_search(self):
        """Choose the direction and the ladder of trial steps; return the first rung."""
        g = self.current_gradient
        x0 = self.current_params
        z0 = (x0 - self._lo) / self._scale

        # Derived projection: constrained step, judged on the merit function.
        merit = None
        if self._derived and self._jac is not None:
            d, scaled = self._constrained_direction(g, z0)
            d = self._project(d, z0)
            viol, slope = self._merit_slope(g, d)
            if scaled and slope >= 0.0 and np.any(d):
                # not a descent direction of the merit function: fall back
                d, scaled = self._constrained_direction(g, z0, plain=True)
                d = self._project(d, z0)
                viol, slope = self._merit_slope(g, d)
            merit = (viol, self._merit_mu)
        else:
            d = self._bounded_newton(g, z0)
            if d is None:
                d = self._two_loop(g)
            scaled = d is not None
            if scaled:
                d = self._project(d, z0)
                if float(np.dot(g, d)) >= 0.0:
                    scaled = False            # not a descent direction: fall back
            if not scaled:
                # No usable curvature: steepest descent, with the length scale of
                # earlier runs of this kind if the sampler has one.
                gamma = self.sampler.lbfgsb_scale_hint(self.type)
                d = self._project(-(gamma if gamma else 1.0) * g, z0)
                scaled = bool(gamma)
            slope = float(np.dot(g, d))

        # ``slope``: g.d, or the same for the merit function.
        gd = slope
        dmax = float(np.max(np.abs(d)))
        if dmax == 0.0 or gd >= 0.0:
            # Every component of the gradient is held by a bound: stationary.
            return self._end(converged=True)
        if self.Hinv is not None and scaled and -0.5 * gd < self.ftol_eff:
            # -g.d/2 is the decrease the quadratic model expects from a Newton
            # step. Below the function tolerance there is nothing left to gain.
            return self._end(converged=True, bounded=True)

        alpha0 = 1.0 if scaled else FIRST_STEP / dmax
        if merit is not None:
            # The constraints are met at the full step, not beyond it.
            alpha0 = min(alpha0, 1.0)
        alpha0 = min(alpha0, MAX_STEP / dmax)
        # A line search that had to cut its step says how far the model can be
        # trusted here; the next one starts from that length, not from the top.
        if self._trust is not None:
            alpha0 = min(alpha0, self._trust / dmax)
        # Beyond alpha_cap every parameter that moves sits on its bound and
        # the clipped trial point no longer changes.
        with np.errstate(divide='ignore', invalid='ignore'):
            room = np.where(d > 0, (1.0 - z0) / d, np.where(d < 0, -z0 / d, 0.0))
        if self._any_periodic:
            # A periodic parameter that moves never reaches a bound.
            room = np.where(self._periodic & (d != 0), np.inf, room)
        alpha_cap = float(np.max(room))
        if alpha_cap > 0.0:
            alpha0 = min(alpha0, alpha_cap)

        # The ladder ends when the trial displacement falls below what a
        # finite difference resolves.
        alphas = []
        alpha = alpha0
        while len(alphas) < MAX_LADDER_RUNGS:
            alphas.append(alpha)
            alpha *= LADDER_FACTOR
            if alpha * dmax < self.fd_step:
                break

        self._ls = {
            'x0': x0, 'z0': z0, 'f0': self.current_objective,
            'g': g, 'd': d, 'alphas': alphas, 'vals': {}, 'ugrad': {}, 'sent': set(),
            'decided': 0, 'scaled': scaled, 'probe_gid': None,
            # Derived projection: (violation at x0, mu) or None, and per rung
            # the derived values, the violation and the target value.
            'merit': merit, 'derived': {}, 'viol': {}, 'raw': {},
        }
        self.status = 'NEEDS_LINE_SEARCH'
        return [self._rung_task(0)]

    def _rung_point(self, j):
        """Trial point of rung j. A periodic parameter is not stopped at its
        bound and may lie outside its range here (see _into_bounds)."""
        ls = self._ls
        z_free = ls['z0'] + ls['alphas'][j] * ls['d']
        z = np.clip(z_free, 0.0, 1.0)
        x = np.clip(self._lo + z * self._scale, self._lo, self._hi)
        if self._any_periodic:
            x = np.where(self._periodic, self._lo + z_free * self._scale, x)
        return x

    def _rung_task(self, j):
        """Task for rung j of the current ladder.

        Piggyback grad_func on every attempt; rejected steps waste a
        grad call but accepted ones save an FD round.
        """
        ls = self._ls
        ls['sent'].add(j)
        return {'params': self._construct_full_params_for_task(self._rung_point(j)),
                'context': self._ctx('LBFGS_LINE_SEARCH', rung=j, lid=self.iteration,
                                     compute_gradient=self.has_user_grad)}

    def _process_line_search_result(self, result):
        """Record a rung; accept the first rung that passes, in ladder order."""
        ctx = result['context']
        ls = self._ls
        if ls is None or ctx['lid'] != self.iteration:
            return []          # rung of an earlier line search
        j = ctx['rung']
        ls['vals'][j] = -self._value(result)
        ls['ugrad'][j] = result.get('user_gradient')
        if self._derived:
            ls['derived'][j] = result.get('derived')
            ls['raw'][j] = result['target_val']
            q = self._coords(result.get('derived'))
            ls['viol'][j] = (np.inf if q is None else self.sampler._derived_margin_violation(
                q, self.grid_idx, PROJECT_MARGIN))
        return self._advance_line_search()

    def _advance_line_search(self):
        ls = self._ls
        while ls['decided'] in ls['vals']:
            j = ls['decided']
            f_new = ls['vals'][j]
            x_new = self._rung_point(j)
            dz = (x_new - ls['x0']) / self._scale
            # Armijo condition, on the displacement actually made after clipping.
            if ls['merit'] is not None:
                # A step of length alpha removes that fraction of the violation.
                viol, mu = ls['merit']
                passed = (f_new + mu * ls['viol'][j] <= ls['f0'] + mu * viol + ARMIJO_C1 * (
                    float(np.dot(ls['g'], dz)) - mu * min(ls['alphas'][j], 1.0) * viol))
            else:
                passed = f_new <= ls['f0'] + ARMIJO_C1 * float(np.dot(ls['g'], dz))
            if np.any(dz != 0.0) and passed:
                return self._accept(j, x_new, f_new, dz)
            ls['decided'] += 1
            if ls['probe_gid'] is not None:
                # The probes sent ahead were for rung 0.
                del self._grads[ls['probe_gid']]
                ls['probe_gid'] = None

        j = ls['decided']
        if self._g_predicted and j >= min(MAX_RUNGS_PREDICTED, len(ls['alphas'])):
            # The step along a gradient with predicted components does not improve.
            return self._remeasure()
        if j >= len(ls['alphas']):
            # No rung improves on the current point: stationary within the resolution.
            return self._finish(converged=True)
        if j not in ls['sent']:
            return [self._rung_task(j)]
        return []

    def _accept(self, j, x_new, f_new, dz):
        ls = self._ls
        f_old = ls['f0']
        g_old = ls['g']
        self.iteration += 1
        # dz is the step as it was taken; from here on the point is in range.
        x_new = self._into_bounds(x_new)
        self.current_params = x_new
        self.current_fitness = -f_new
        self.current_objective = f_new
        if self._derived:
            self._current_derived = ls['derived'][j]
            self._current_raw = -ls['raw'][j]

        # The change the step made: of the merit function if it ran on that.
        change = np.abs(f_old - f_new)
        if ls['merit'] is not None:
            viol, mu = ls['merit']
            change = np.abs(f_old + mu * viol - f_new - mu * ls['viol'][j])
        reached_ftol = change < self.ftol_eff
        if self.iteration >= self.lbfgsb_max_iter:
            # Converged only via the tolerance, not by running out of iterations.
            return self._finish(converged=bool(reached_ftol))

        # Stash s_k and g_old so history is updated only after the next
        # gradient eval lands.
        self.pending_s_k = dz
        self.pending_g_old = g_old
        self._predicted_pair = None      # the pair of the step before this one stands
        if reached_ftol:
            return self._end(converged=True)

        self._trust = max(2.0 * float(np.max(np.abs(dz))), 4.0 * self.fd_step)

        # The Hessian in use is poor here (see HESSIAN_REFRESH_*): measure it again.
        measure_hessian = False
        if (self.use_hessian and j >= HESSIAN_REFRESH_RUNG
                and self._hessian_refreshes < HESSIAN_MAX_REFRESH
                and np.abs(f_old - f_new) > HESSIAN_REFRESH_GAIN * self.ftol_eff):
            z_new = (x_new - self._lo) / self._scale
            if self._hessian_z is not None:
                moved = z_new - self._hessian_z
                if self._any_periodic:
                    moved = np.where(self._periodic, moved - np.round(moved), moved)
            measure_hessian = (
                self._hessian_z is None
                or float(np.max(np.abs(moved))) > HESSIAN_REFRESH_DISTANCE)
            if measure_hessian:
                self._hessian_refreshes += 1

        if ls['probe_gid'] is not None:
            gid = ls['probe_gid']           # probes sent ahead for this point
        else:
            gid = self._new_gid()
            self._make_gradient(gid, x_new, ls['ugrad'][j])
        return self._begin_gradient(gid, measure_hessian=measure_hessian)

    @property
    def wants_speculation(self):
        return self._ls is not None

    def speculate(self):
        """One task for a worker that would otherwise idle, or None.

        Either a later rung of the ladder, whose value is then there if the
        rungs before it are rejected, or a gradient probe at rung 0, so the
        next iteration can start at once if rung 0 is accepted. Probes come
        first for a step from curvature information, rungs otherwise.
        Neither changes which rung is accepted.
        """
        if not self.wants_speculation or self._g_predicted:
            return None
        ls = self._ls
        order = ('probe', 'rung') if ls['scaled'] else ('rung', 'probe')
        for kind in order:
            if kind == 'rung':
                # A step from curvature information rarely needs more than one
                # or two cuts; the whole ladder is only worth sending ahead
                # for a step of unknown length.
                ahead = min(LOOKAHEAD, 2) if ls['scaled'] else LOOKAHEAD
                stop = min(len(ls['alphas']), ls['decided'] + 1 + ahead)
                for j in range(ls['decided'], stop):
                    if j not in ls['sent']:
                        return self._rung_task(j)
            elif ls['decided'] == 0 and not self.has_user_grad:
                if ls['probe_gid'] is None:
                    ls['probe_gid'] = self._new_gid()
                    self._make_gradient(ls['probe_gid'], self._into_bounds(self._rung_point(0)))
                g = self._grads[ls['probe_gid']]
                for key in g['probes']:
                    if key not in g['sent']:
                        return self._probe_task(ls['probe_gid'], key)
        return None

    def _finish(self, converged=False, success=True):
        self.status = 'FINISHED'
        self._is_finished = True
        self.success = success
        self.converged = converged
        self._ls = None
        self._grads = {}
        return []

    def _profile_slope(self):
        """Slope of the profile with respect to the derived quantities at the
        last gradient: the multipliers ``m`` in ``grad logL = J^T m``, which
        holds at a point that is optimal for its derived values. The run's
        gradient is that of the penalised value, so the slope of the penalty
        is added back. None without a gradient."""
        sampler = self.sampler
        Jz, q0 = self._jac
        g = self.current_gradient
        if g is None:
            return None
        m, *_ = np.linalg.lstsq(Jz.T, -g, rcond=None)
        lo, hi = sampler._cell_box(self.grid_idx)
        w = hi - lo
        outside = np.maximum(q0 - hi, 0.0) - np.maximum(lo - q0, 0.0)
        m = m + sampler.derived_penalty_scale * sampler.roi_threshold * 2.0 * outside / w ** 2
        return m if np.all(np.isfinite(m)) else None

    def _derived_finish(self, state, next_job_id):
        """End of a cell run of a derived projection: store the Jacobian with
        the cell, and ask for one evaluation at the end point moved back into
        the cell, or onto the face it converged on. Returns
        ``(job, next_job_id)`` or None."""
        sampler = self.sampler
        q = self._coords(self._current_derived)
        if self._jac is None or q is None:
            return None
        from .derived_snap_job import DerivedSnapJob
        J = self._jac[0] / self._scale[None, :]
        state['derived_jacobian'] = J
        state['derived_point'] = np.array(self.current_params, dtype=float)
        state['derived_slope'] = self._profile_slope()
        x_full = self._construct_full_params_for_task(self.current_params)
        point = sampler._project_into_cell(x_full, q, J, self.grid_idx, margin=PROJECT_MARGIN)
        if point is None and self.converged:
            point = sampler._edge_point(x_full, q, J, self.grid_idx, PROJECT_MARGIN, EDGE_MARGIN)
        if point is None:
            return None
        return DerivedSnapJob(next_job_id, sampler, self.grid_idx, point), next_job_id + 1

    def on_finish(self, next_job_id):
        """Finalize the job and write the result back to the sampler state.

        The best accepted iterate is written back however the run ended.
        """
        sampler = self.sampler
        usable = np.isfinite(self.current_fitness)
        if usable:
            self.improvement = self.current_fitness - self.start_fitness
        if self.last_gamma is not None:
            sampler.note_lbfgsb_scale(self.type, self.last_gamma)

        if self.type == 'INITIAL_OPTIMIZATION':
            if not usable:
                return None
            final_params = self._construct_full_params_for_task(self.current_params)
            final_target_val = self.current_fitness

            sampler.initial_maxima.append({'point': final_params, 'target_val': final_target_val})
            if final_target_val > sampler.global_max_target_val:
                sampler.global_max_target_val = final_target_val

            sampler._update_global_pool(final_params, final_target_val, grid_idx=None)

            # Only converged endpoints enter the basin registry of the stopping
            # rule; a truncated descent is not a basin minimum.
            if self.converged:
                sampler.register_initial_optimum(final_params, final_target_val)

        elif self.type in GRID_JOB_TYPES:
            grid_idx = self.grid_idx
            if grid_idx in sampler.population:
                state = sampler.population[grid_idx]
                state['optimizer_state'] = {'s': list(self.s_hist), 'y': list(self.y_hist),
                                            'Hinv': self.Hinv}
                if self._hessian_z is not None:
                    sampler.lbfgsb_hessian_hint = self.Hinv
                # A run that could not start (invalid start point) ends here
                # too: the cell keeps its value, and patching may improve it.
                state['status'] = 'done'

                if usable and self.current_fitness > state['best_fitness']:
                    state['best_fitness'] = self.current_fitness
                    best_idx = np.argmax(state['fitnesses'])
                    state['profiled_params'][best_idx] = self.current_params
                    state['fitnesses'][best_idx] = self.current_fitness

                    if self.current_fitness > sampler.global_max_target_val:
                        sampler.global_max_target_val = self.current_fitness

                    full_params = sampler._construct_params(self.grid_idx, self.current_params)
                    sampler._update_global_pool(full_params, self.current_fitness, self.grid_idx)

                if usable and self._derived:
                    return self._derived_finish(state, next_job_id)

        elif self.type == 'REFINEMENT_LBFGSB':
            if not usable:
                return None
            # Refinement cells skip DE and get a minimal population state here.
            grid_idx = self.grid_idx
            sampler.population[grid_idx] = {
                'profiled_params': np.array([self.current_params]),
                'fitnesses': np.array([self.current_fitness]),
                'best_fitness': self.current_fitness,
                'status': 'done',
                'improvement_history': [],
                'optimizer_state': {'s': list(self.s_hist), 'y': list(self.y_hist)},
            }
            if self.current_fitness > sampler.global_max_target_val:
                sampler.global_max_target_val = self.current_fitness

            full_params = sampler._construct_params(grid_idx, self.current_params)
            sampler._update_global_pool(full_params, self.current_fitness, grid_idx)

        return None
