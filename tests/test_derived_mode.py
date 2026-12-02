"""Projections over derived quantities: configuration, the bookkeeping of
cells and the penalised value in the sampler, the constrained L-BFGS-B run,
the recheck, and scans on virtual workers and under mpiexec."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap

import numpy as np
import pytest

from paraprof import ProfileProjector
from paraprof.exceptions import ConfigurationError, InvalidProjectionError
from paraprof.jobs.derived_recheck_job import DerivedRecheckJob
from paraprof.jobs.lbfgsb_job import LBFGSBJob
from virtual_pool import run_virtual_scan


def _target(p):
    x = np.asarray(p, dtype=float)
    return -float(np.sum(x ** 2)) / 2.0, np.array([x[0] + x[2], x[1] + x[3]])


BOUNDS = np.array([[-5.0, 5.0]] * 4)
UV = {'derived': ['u', 'v'], 'ranges': [[-6.0, 6.0], [-6.0, 6.0]], 'grid_points': [12, 12]}


def _sampler(**kw):
    return ProfileProjector(target_func=_target, bounds=BOUNDS, projections=[dict(UV)],
                            derived_names=['u', 'v'], pop_per_grid_point=2, **kw)


def _cell_state(vec, fitness, **extra):
    """State of a finished grid point."""
    state = {'profiled_params': np.array([np.asarray(vec, dtype=float)]),
             'fitnesses': np.array([float(fitness)]), 'best_fitness': float(fitness),
             'status': 'done', 'improvement_history': [], 'optimizer_state': None}
    state.update(extra)
    return state


class TestConfiguration:
    def test_derived_projection_needs_names(self):
        with pytest.raises(InvalidProjectionError):
            ProfileProjector(target_func=_target, bounds=BOUNDS, projections=[dict(UV)])

    def test_invalid_projections(self):
        for bad in ({'derived': ['u', 'w'], 'ranges': [[-6, 6], [-6, 6]], 'grid_points': [12, 12]},
                    {'derived': ['u', 'v'], 'grid_points': [12, 12]},
                    {'derived': ['u', 'v'], 'ranges': [[-6, 6]], 'grid_points': [12, 12]},
                    {'derived': ['u', 'v'], 'ranges': [[6, -6], [-6, 6]], 'grid_points': [12, 12]},
                    {'derived': ['u', 'v'], 'ranges': [[-6, 6], [-6, 6]], 'grid_points': [12]},
                    {'derived': ['u', 'u'], 'ranges': [[-6, 6], [-6, 6]], 'grid_points': [12, 12]},
                    dict(UV, grid_refinement_factor=2)):
            with pytest.raises(InvalidProjectionError):
                ProfileProjector(target_func=_target, bounds=BOUNDS, derived_names=['u', 'v'],
                                 projections=[bad])

    def test_invalid_names_and_penalty(self):
        with pytest.raises(ConfigurationError):
            ProfileProjector(target_func=_target, bounds=BOUNDS, derived_names=['u', 'u'],
                             projections=[{'dims': [0], 'grid_points': [5]}])
        with pytest.raises(ConfigurationError):
            _sampler(advanced_config={'derived': {'penalty_scale': 0.0}})

    def test_derived_mode_setup(self):
        s = _sampler()
        assert s.derived_mode and s.projection_dims == [] and s.profiled_dims == [0, 1, 2, 3]
        assert s.n_proj_dims == 2 and len(s.grid_axes) == 2 and len(s.grid_axes[0]) == 13
        assert s.grid_axes[0][0] == -6.0 and s.grid_axes[0][-1] == 6.0
        assert not s.de_allow_early_DE_exit
        # no parameter is fixed by the cell
        assert s._construct_params((3, 4), np.array([1.0, 2.0, 3.0, 4.0])).tolist() == [1.0, 2.0, 3.0, 4.0]

    def test_input_space_projection_after_a_derived_one(self):
        projections = [dict(UV), {'dims': [0, 1], 'grid_points': [10, 10]}]
        s = ProfileProjector(target_func=_target, bounds=BOUNDS, projections=projections,
                             derived_names=['u', 'v'])
        assert s.derived_mode
        s._reset_for_new_projection(projections[1])
        assert not s.derived_mode and s.projection_dims == [0, 1] and s.de_allow_early_DE_exit
        assert s._construct_params((0, 0), np.array([1.0, 2.0])).tolist() == [-5.0, -5.0, 1.0, 2.0]
        # without derived mode a cell job sees the target value
        assert s.fitness_for_cell({'target_val': -1.0, 'derived': [9.0, 9.0]}, (0, 0)) == -1.0

    def test_derived_projections_do_not_overlap(self):
        from paraprof.master import _eager_eligible
        s = _sampler()
        assert not _eager_eligible(s, dict(UV, dims=[]))
        assert _eager_eligible(s, {'dims': [0, 1], 'grid_points': [10, 10]})


class TestCellBookkeeping:
    def test_derived_array_normalisation(self):
        s = _sampler()
        assert s._as_derived_array({'v': 2.0, 'u': 1.0}).tolist() == [1.0, 2.0]
        assert s._as_derived_array([1.0, 2.0]).tolist() == [1.0, 2.0]
        assert s._as_derived_array([1.0]) is None
        assert s._as_derived_array('nonsense') is None

    def test_cell_distance_and_penalty(self):
        s = _sampler()
        node = np.array([s.grid_axes[0][6], s.grid_axes[1][6]])          # the grid point at (0, 0)
        w = 12.0 / 12
        assert s._derived_cell_distance(node + 0.4 * w, (6, 6)) == 0.0
        assert abs(s._derived_cell_distance(node + np.array([1.5 * w, 0.0]), (6, 6)) - 1.0) < 1e-12
        res = {'target_val': -1.0, 'derived': node + np.array([1.5 * w, 0.0])}
        assert abs(s.fitness_for_cell(res, (6, 6)) - (-1.0 - s.derived_penalty_scale * s.roi_threshold)) < 1e-12
        assert s.fitness_for_cell(res, None) == -1.0
        assert s.fitness_for_cell({'target_val': -1.0, 'derived': None}, (6, 6)) == -np.inf

    def test_register_caches_derived_and_records_the_best_in_the_cell(self):
        s = _sampler()
        x = np.array([0.1, 0.2, 0.3, 0.4])
        val, d = _target(x)
        s._register_target_call(x, val, derived=d)
        assert s._cached_derived_coords(x).tolist() == d.tolist()
        cell = tuple(int(round((q + 6.0) / 12.0 * 12)) for q in d)
        assert s._get_grid_indices_from_point(x) == cell
        rec = s.derived_cell_best[cell]
        assert rec[0] == val and rec[1].tolist() == x.tolist()
        # a better evaluation in the same cell replaces it, a worse one does not
        y = np.array([0.3, 0.3, 0.1, 0.3])
        s._register_target_call(y, _target(y)[0], derived=_target(y)[1])
        assert s.derived_cell_best[cell][0] == _target(y)[0]
        z = np.array([-0.5, 1.0, 0.9, -0.4])
        s._register_target_call(z, _target(z)[0], derived=_target(z)[1])
        assert s.derived_cell_best[cell][0] == _target(y)[0]
        assert s.global_max_target_val == _target(y)[0]

    def test_point_outside_the_grid_is_in_no_cell(self):
        s = ProfileProjector(target_func=_target, bounds=BOUNDS, derived_names=['u', 'v'],
                             projections=[{'derived': ['u', 'v'], 'ranges': [[-2.0, 2.0], [-2.0, 2.0]],
                                           'grid_points': [4, 4]}])
        x = np.array([2.0, 0.0, 2.0, 0.0])                       # u = 4
        s._register_target_call(x, _target(x)[0], derived=_target(x)[1])
        assert s.derived_cell_best == {}

    def test_unknown_point_is_evaluated_on_the_master(self):
        s = _sampler()
        calls = s.target_calls
        idx = s._get_grid_indices_from_point(np.array([3.0, -3.0, 3.0, -3.0]))   # u = 6, v = -6
        assert idx == (12, 0)
        assert s.target_calls == calls + 1

    def test_export_uses_the_best_evaluation_in_the_cell(self):
        s = _sampler()
        x = np.array([0.5, 0.5, 0.5, 0.5])      # u = v = 1 -> grid point (7, 7)
        val, d = _target(x)
        s._register_target_call(x, val, derived=d)
        s.population[(7, 7)] = _cell_state(x, val - 0.3)
        s.population[(7, 8)] = _cell_state(x, val - 0.3)     # a cell no evaluation fell into
        sol = s.export_grid_solution()
        assert sol['derived'] == ['u', 'v']
        assert sol['solutions'][(7, 7)]['likelihood'] == val
        assert sol['solutions'][(7, 7)]['derived'].tolist() == d.tolist()
        assert sol['solutions'][(7, 7)]['full_params'].tolist() == x.tolist()
        assert (7, 8) not in sol['solutions']

    def test_cache_is_pruned_to_the_points_still_in_use(self):
        s = _sampler()
        s._derived_cache_cap = 20
        kept = np.array([0.5, 0.5, 0.5, 0.5])
        s._register_target_call(kept, _target(kept)[0], derived=_target(kept)[1])
        s.population[(7, 7)] = _cell_state(kept, _target(kept)[0])
        rng = np.random.default_rng(1)
        for _ in range(40):
            x = rng.uniform(3.0, 4.0, size=4)              # none of them the best of a cell near (7, 7)
            s._register_target_call(x, -100.0 + _target(x)[0], derived=np.array([50.0, 50.0]))
        assert len(s._derived_cache) < 40
        assert s._cached_derived_coords(kept) is not None

    def test_move_into_a_cell_with_the_jacobian(self):
        s = _sampler()
        J = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]])     # q is linear, J is exact
        x = np.array([0.0, 0.0, 2.0, 0.0])                            # u = 2, v = 0: cell (8, 6)
        lo, hi = s._cell_box((9, 6))                                  # the next cell, u in [2.5, 3.5]
        x_new = s._project_into_cell(x, np.array([2.0, 0.0]), J, (9, 6))
        q_new = _target(x_new)[1]
        assert lo[0] <= q_new[0] <= hi[0] and abs(q_new[1]) < 1e-12
        assert s._project_into_cell(x, np.array([2.0, 0.0]), J, (8, 6)) is None   # inside already
        # a point of a neighbouring cell is moved with that cell's stored Jacobian
        s._register_target_call(x, _target(x)[0], derived=np.array([2.0, 0.0]))
        s.population[(8, 6)] = _cell_state(x, -2.0, derived_jacobian=J)
        seed = s._seed_for_cell((8, 6), x, (9, 6))
        assert lo[0] <= _target(seed)[1][0] <= hi[0]
        # the step is shortest in units of the bound extents
        narrow = ProfileProjector(target_func=_target,
                                  bounds=np.array([[-5.0, 5.0], [-5.0, 5.0], [-0.05, 0.05], [-5.0, 5.0]]),
                                  projections=[dict(UV)], derived_names=['u', 'v'])
        moved = narrow._project_into_cell(np.zeros(4), np.array([0.0, 0.0]), J, (9, 6))
        assert abs(moved[2]) <= 0.05 and moved[0] > 2.4 and abs(_target(moved)[1][0] - 2.5) < 0.1
        # without a source cell the cell the point lies in supplies the Jacobian, or a neighbour of it
        seed = s._seed_for_cell(None, x, (9, 6))
        assert lo[0] <= _target(seed)[1][0] <= hi[0]
        y = np.array([0.0, 0.0, 1.0, 0.0])                        # u = 1: cell (7, 6), a neighbour of (8, 6)
        s._register_target_call(y, _target(y)[0], derived=np.array([1.0, 0.0]))
        seed = s._seed_for_cell(None, y, (9, 6))
        assert lo[0] <= _target(seed)[1][0] <= hi[0]

    def test_move_along_the_quadratic_model(self):
        s = _sampler()
        J = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]])
        # inverse Hessian in bound-normalised coordinates: x2 and x3 are 99 times softer than x0 and x1
        hinv = np.diag([1.0, 1.0, 99.0, 99.0])
        dx = s._model_step(J, np.array([1.0, 0.0]), hinv)
        assert np.allclose(J @ dx, [1.0, 0.0]) and np.allclose(dx, [0.01, 0.0, 0.99, 0.0])
        assert s._model_step(J, np.array([1.0, 0.0]), None) is None
        assert s._model_step(J, np.array([1.0, 0.0]), -hinv) is None          # not a minimum
        # the point of a cell is moved with the inverse Hessian stored with that cell
        x = np.array([0.0, 0.0, 2.0, 0.0])                            # u = 2: cell (8, 6)
        s._register_target_call(x, _target(x)[0], derived=np.array([2.0, 0.0]))
        s.population[(8, 6)] = _cell_state(x, -2.0, derived_jacobian=J, derived_point=x.copy(),
                                           optimizer_state={'s': [], 'y': [], 'Hinv': hinv})
        step = s._seed_for_cell((8, 6), x, (9, 6)) - x
        assert abs(step[0] + step[2] - 0.505) < 1e-9 and abs(step[2] / step[0] - 99.0) < 1e-6
        # a point far from the one the run ended on takes the shortest step
        # in units of the bound extents, as does any point without an inverse Hessian
        far = np.array([2.0, 0.0, 0.0, 0.0])                          # u = 2 as well
        s._register_target_call(far, _target(far)[0], derived=np.array([2.0, 0.0]))
        step = s._seed_for_cell((8, 6), far, (9, 6)) - far
        assert abs(step[0] + step[2] - 0.505) < 1e-9 and abs(step[2] - step[0]) < 1e-12
        s.population[(8, 6)]['optimizer_state'] = None
        step = s._seed_for_cell((8, 6), x, (9, 6)) - x
        assert abs(step[0] + step[2] - 0.505) < 1e-9 and abs(step[2] - step[0]) < 1e-12

    def test_margin_violation_and_edge_point(self):
        s = _sampler()
        lo, hi = s._cell_box((9, 6))               # u in [2.5, 3.5], v in [-0.5, 0.5]
        w = hi - lo
        assert s._derived_margin_violation(np.array([3.0, 0.0]), (9, 6), 0.02) == 0.0
        assert abs(s._derived_margin_violation(np.array([2.5, 0.0]), (9, 6), 0.02) - 0.02) < 1e-12
        assert abs(s._derived_margin_violation(np.array([2.0, 0.7]), (9, 6), 0.0) - 0.7) < 1e-12
        J = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]])
        x = np.array([1.26, 0.0, 1.26, 0.0])       # u = 2.52: on the face of the cell shrunk by 0.02
        pt = s._edge_point(x, np.array([2.52, 0.0]), J, (9, 6), 0.02, 0.002)
        assert abs(_target(pt)[1][0] - (2.5 + 0.002 * w[0])) < 1e-9
        assert s._edge_point(np.array([1.5, 0.0, 1.5, 0.0]), np.array([3.0, 0.0]), J, (9, 6), 0.02, 0.002) is None


def _drive(job, target=_target):
    """Run a job to completion in-process; return the number of evaluations."""
    tasks = job.start()
    n = 0
    while tasks and not job.is_finished():
        t = tasks.pop(0)
        n += 1
        val, d = target(t['params'])
        job.sampler._register_target_call(np.asarray(t['params'], float), val, derived=d)
        res = {'target_val': val, 'derived': d, 'params': t['params'], 'context': t['context']}
        tasks.extend(job.process_result(res))
    return n


def _cell_job(s, idx, x0, target=_target):
    x0 = np.asarray(x0, float)
    val, d = target(x0)
    s._register_target_call(x0, val, derived=d)
    s.population[idx] = _cell_state(x0, val, status='LBFGSB_queued')
    q = s._as_derived_array(d)[s.derived_idx]
    fit = s.derived_penalised_value(val, q, idx)
    return LBFGSBJob(0, 'LBFGSB', s, tuple(s.profiled_dims), x0, idx, x0, seed_history=None,
                     start_fitness=fit)


class TestConstrainedRun:
    """The L-BFGS-B run of a cell: steps constrained to the cell through the
    finite-difference Jacobian, a line search on the merit function, and the
    evaluation at the edge of the cell that ends it."""

    def test_converges_on_the_face_from_inside(self):
        # The profile over (u, v) is -(u^2 + v^2) / 4. Over the cell
        # u in [2.5, 3.5], v in [-0.5, 0.5] its maximum lies on the face u = 2.5.
        s = _sampler()
        job = _cell_job(s, (9, 6), [1.5, 0.05, 1.5, 0.05])
        n = _drive(job)
        assert job.success and job.converged
        q = _target(job.current_params)[1]
        lo, hi = s._cell_box((9, 6))
        w = hi - lo
        assert lo[0] <= q[0] <= lo[0] + 0.01 * w[0] and abs(q[1]) < 0.01 * w[1]
        assert job.current_fitness > -(lo[0] + 0.01 * w[0]) ** 2 / 4 - 1e-4
        assert n < 60
        # the last evaluation lies just inside the true face
        spawned = job.on_finish(1)
        assert spawned is not None and spawned[0].type == 'DERIVED_SNAP'
        assert abs(_target(spawned[0].full_params)[1][0] - (lo[0] + 0.002 * w[0])) < 1e-6
        assert s.population[(9, 6)]['derived_jacobian'].shape == (2, 4)
        assert np.allclose(s.population[(9, 6)]['derived_jacobian'],
                           [[1, 0, 1, 0], [0, 1, 0, 1]], atol=1e-6)

    def test_start_outside_the_cell_is_pulled_in(self):
        s = _sampler()
        job = _cell_job(s, (9, 6), [2.0, 0.0, 2.0, 0.0])    # u = 4: one cell further out
        _drive(job)
        assert job.success
        q = _target(job.current_params)[1]
        lo, hi = s._cell_box((9, 6))
        assert lo[0] - 1e-6 <= q[0] <= hi[0] + 1e-6
        assert job.on_finish(1)[0].type == 'DERIVED_SNAP'

    def test_optimum_inside_the_cell_needs_no_constraint(self):
        s = _sampler()
        job = _cell_job(s, (6, 6), [0.3, -0.2, 0.1, 0.1])    # the cell around the origin
        _drive(job)
        assert job.success and job.converged
        assert np.linalg.norm(job.current_params) < 1e-3
        assert job.on_finish(1) is None                       # not on a face: nothing to add

    def test_without_curvature_information(self):
        # more than 12 parameters: no finite-difference Hessian
        def target(p):
            x = np.asarray(p, dtype=float)
            return -float(np.sum(x ** 2)) / 2.0, np.array([x[0] + x[2], x[1] + x[3]])
        s = ProfileProjector(target_func=target, bounds=np.array([[-5.0, 5.0]] * 14),
                             projections=[dict(UV)], derived_names=['u', 'v'])
        x0 = np.zeros(14)
        x0[[0, 2]] = 1.5
        job = _cell_job(s, (9, 6), x0, target=target)
        assert not job.use_hessian
        _drive(job, target=target)
        assert job.success and job.converged
        lo, hi = s._cell_box((9, 6))
        q = target(job.current_params)[1]
        assert lo[0] <= q[0] <= lo[0] + 0.01 and job.current_fitness > -2.52 ** 2 / 4 - 1e-3

    def test_one_dimensional_projection(self):
        # the profile over u is -u^2 / 4; the cell u in [2.5, 3.5] has its maximum at u = 2.5
        s = ProfileProjector(target_func=_target, bounds=BOUNDS, derived_names=['u', 'v'],
                             projections=[{'derived': ['u'], 'ranges': [[-6.0, 6.0]], 'grid_points': [12]}])
        assert s.n_proj_dims == 1 and s.derived_idx == [0] and len(s.grid_axes[0]) == 13
        x = np.array([1.0, 2.0, 2.0, -1.0])            # u = 3 -> grid point 9; v plays no part
        s._register_target_call(x, _target(x)[0], derived=_target(x)[1])
        assert s._get_grid_indices_from_point(x) == (9,) and (9,) in s.derived_cell_best
        job = _cell_job(s, (9,), [1.5, 0.3, 1.5, -0.2])
        n = _drive(job)
        assert job.success and job.converged and n < 60
        u = _target(job.current_params)[1][0]
        assert 2.5 <= u <= 2.5 + 0.01
        assert job.current_fitness > -(2.5 + 0.005) ** 2 / 4 - 1e-4
        spawned = job.on_finish(1)
        assert spawned is not None and abs(_target(spawned[0].full_params)[1][0] - 2.502) < 1e-6


class TestSampleLog:
    def test_rows_carry_the_derived_values_and_warm_start_reads_them(self, tmp_path):
        from paraprof.sample_io import read_samples
        path = str(tmp_path / 'samples.csv')
        s = _sampler(samples_output_file=path)
        x = np.array([0.5, 0.5, 0.5, 0.5])
        val, d = _target(x)
        s._register_target_call(x, val, phase=2, derived=d)
        s._register_target_call(x + 1.0, -9.0, phase=2)                # a call without derived values
        s.close()
        rows = read_samples(path)
        assert rows.shape == (2, 4 + 2 + 2)
        assert rows[0, :4].tolist() == x.tolist() and rows[0, 4] == val and rows[0, 5] == 2.0
        assert rows[0, 6:].tolist() == d.tolist() and np.all(np.isnan(rows[1, 6:]))
        # a new run takes its initial maxima from the file without evaluating anything
        s2 = _sampler(warm_start_file=path)
        calls = s2.target_calls
        s2._initialize_from_warm_start_file(path)
        assert s2.target_calls == calls
        assert [m['target_val'] for m in s2.initial_maxima] == [val]
        assert s2._cached_derived_coords(x).tolist() == d.tolist()

    def test_file_without_derived_values_is_not_used(self, tmp_path):
        from paraprof.sample_io import write_samples
        path = str(tmp_path / 'plain.csv')
        write_samples(np.array([[0.5, 0.5, 0.5, 0.5, -0.5, 1.0]]), path)
        s = _sampler(warm_start_file=path)
        s._initialize_from_warm_start_file(path)
        assert s.initial_maxima == []


class TestRecheck:
    def test_every_cell_inside_the_region_of_interest_is_rechecked(self):
        s = _sampler()
        s.global_max_target_val = 0.0
        for idx, f in [((6, 6), 0.0), ((7, 6), -1.0), ((8, 6), -3.9), ((9, 6), -4.5)]:
            s.population[idx] = _cell_state(np.zeros(4), f)
        assert s._derived_recheck_cells(0, None) == [(6, 6), (7, 6), (8, 6)]      # highest first
        assert set(s._derived_recheck_cells(1, [(7, 6)])) == {(6, 6), (8, 6)}    # neighbours of the updated
        # the cells seed each other
        s.population[(6, 6)]['profiled_params'] = np.array([[1.0, 1.0, 1.0, 1.0]])
        s.population[(8, 6)]['profiled_params'] = np.array([[-1.0, 1.0, -1.0, 1.0]])
        jobs, next_id = s.create_derived_recheck_jobs(0, None, 0)
        job = [j for j in jobs if j.grid_idx == (7, 6)][0]
        assert len(job.candidate_seeds) == 3 and next_id == len(jobs)
        assert all(j.type == 'DERIVED_RECHECK' for j in jobs)

    def _job(self, s):
        own = np.array([0.5, 0.5, 0.5, 0.5])                       # u = v = 1: cell (7, 7)
        val = _target(own)[0]
        s.population[(7, 7)] = _cell_state(own, val)
        near = own + np.array([0.01, -0.01, 0.0, 0.0])             # the same optimum, a hair away
        other = np.array([3.0, 3.0, -2.0, -2.0])                   # u = v = 1 too, far away in the parameters
        worse = np.array([-3.0, -3.0, 4.0, 4.0])                   # u = v = 1, far below the tolerance
        job = DerivedRecheckJob(0, s, (7, 7), [own, near, other, worse], wave_number=0)
        assert len(job.start()) == 4
        return job, val, other

    def _feed(self, job, fits):
        for i, (seed, f) in enumerate(zip(job.candidate_seeds, fits)):
            job.process_result({'target_val': f, 'derived': _target(seed)[1], 'params': seed,
                                'context': {'seed_idx': i}})

    def test_seed_that_beats_the_cell_is_polished(self):
        s = _sampler()
        job, val, other = self._job(s)
        self._feed(job, [val, val - 0.001, val + 0.5, val - 3.0])
        assert job.is_finished() and job.will_update
        spawned, next_id = job.on_finish(5)
        assert spawned.type == 'DERIVED_RECHECK_LBFGSB' and next_id == 6
        assert np.allclose(spawned.start_params_partial, other) and spawned.start_fitness == val + 0.5

    def test_seed_from_another_optimum_within_the_tolerance(self):
        s = _sampler()
        job, val, other = self._job(s)
        self._feed(job, [val, val - 0.001, val - 0.5, val - 3.0])
        assert not job.will_update and job.on_finish(5) is None       # off by default
        s.derived_recheck_max_polishes = 2
        chosen = job._seeds_to_polish()
        assert len(chosen) == 1 and np.allclose(chosen[0][0], other)
        spawned, next_id = job.on_finish(5)
        assert spawned.type == 'DERIVED_RECHECK_LBFGSB' and next_id == 6


class TestTestPoint:
    """Whether a test point of patching or the recheck is worth a run. The
    profile over (u, v) is -(u^2 + v^2) / 4; in the cell (9, 6), u in
    [2.5, 3.5], it falls with u at a slope of about -1.25."""
    CELL = (9, 6)

    def _sampler(self, slope=True):
        s = _sampler()
        own = np.array([1.255, 0.0, 1.255, 0.0])           # u = 2.51: the optimum of the cell, at its face
        val = _target(own)[0]
        s._register_target_call(own, val, derived=_target(own)[1])
        s.population[self.CELL] = _cell_state(own, val)
        if slope:
            s.population[self.CELL]['derived_slope'] = np.array([-1.255, 0.0])
        return s, val

    def _result(self, x, value=None, **context):
        value = _target(x)[0] if value is None else value
        return {'params': np.asarray(x), 'target_val': value, 'derived': _target(x)[1], 'context': context}

    def test_run_stores_the_slope_of_the_profile(self):
        s = _sampler()
        job = _cell_job(s, self.CELL, [1.5, 0.05, 1.5, 0.05])
        _drive(job)
        job.on_finish(1)
        assert np.allclose(s.population[self.CELL]['derived_slope'], [-2.505 / 2, 0.0], atol=1e-3)

    def test_cell_value(self):
        s, val = self._sampler()
        assert s.derived_cell_value(self.CELL) == val and s.derived_cell_value((3, 3)) == -np.inf

    def test_point_of_the_same_optimum_just_outside_the_cell(self):
        s, val = self._sampler()
        uphill = np.array([1.2, 0.0, 1.2, 0.0])            # u = 2.4: 0.1 outside, on the cell's own profile
        res = self._result(uphill)
        fitness = s.fitness_for_cell(res, self.CELL)
        assert fitness > val + 0.1                         # beats the cell after the penalty
        assert not s.beats_cell(res, fitness, self.CELL, val, val, 1e-3)
        # without a slope, or without an evaluation inside the cell, the values are compared as they are
        s.population[self.CELL]['derived_slope'] = None
        assert s.beats_cell(res, fitness, self.CELL, val, val, 1e-3)
        s.population[self.CELL]['derived_slope'] = np.array([-1.255, 0.0])
        assert s.beats_cell(res, fitness, self.CELL, val, -np.inf, 1e-3)

    def test_point_of_a_better_optimum(self):
        s, val = self._sampler()
        # inside the cell: compared with the best evaluation inside it
        inside = np.array([1.5, 0.0, 1.5, 0.0])            # u = 3: in the middle of the cell
        assert not s.beats_cell(self._result(inside), _target(inside)[0], self.CELL, val, val, 1e-3)
        better = self._result(inside, value=val + 0.01)
        assert s.beats_cell(better, val + 0.01, self.CELL, val, val, 1e-3)
        # 0.1 outside on the uphill side, 0.2 above the cell's own profile there
        uphill = np.array([1.2, 0.0, 1.2, 0.0])
        res = self._result(uphill, value=_target(uphill)[0] + 0.2)
        assert s.beats_cell(res, s.fitness_for_cell(res, self.CELL), self.CELL, val, val, 1e-3)

    def test_projection_over_parameters(self):
        s = ProfileProjector(target_func=_target, bounds=BOUNDS,
                             projections=[{'dims': [0, 1], 'grid_points': [10, 10]}])
        assert s.beats_cell({'target_val': -1.0}, -1.0, (5, 5), -1.1, -np.inf, 1e-3)
        assert not s.beats_cell({'target_val': -1.0}, -1.0, (5, 5), -1.0005, -np.inf, 1e-3)

    def test_patching_test_and_recheck_use_it(self):
        from paraprof.jobs.patching_test_job import PatchingTestJob
        uphill = np.array([1.2, 0.0, 1.2, 0.0])
        for value, taken in [(None, False), (_target(uphill)[0] + 0.2, True)]:
            s, val = self._sampler()
            job = PatchingTestJob(0, s, self.CELL, uphill, wave_number=0)
            job.process_result(self._result(uphill, value))
            assert job.is_finished() and job.will_update is taken
            s, val = self._sampler()
            job = DerivedRecheckJob(0, s, self.CELL, [uphill], wave_number=0)
            job.start()
            job.process_result(self._result(uphill, value, seed_idx=0))
            assert job.is_finished() and job.will_update is taken
            assert (job.on_finish(1) is not None) is taken


class TestBestEvaluationOfAnotherJob:
    """A cell whose best evaluation was not made by a run of the cell is
    optimised from that point in the first patching wave."""
    CELL = (9, 6)

    def _sampler(self, stray):
        s = _sampler()
        s.global_max_target_val = 0.0
        own = np.array([1.255, 0.0, 1.255, 0.0])           # u = 2.51
        s._register_target_call(own, _target(own)[0], derived=_target(own)[1])
        s.population[self.CELL] = _cell_state(own, _target(own)[0])
        s.population[(8, 6)] = _cell_state(np.array([1.0, 0.0, 1.0, 0.0]), -1.0)
        s._register_target_call(stray, -1.2, derived=_target(stray)[1])
        return s

    def test_point_on_another_optimum(self):
        stray = np.array([3.0, 0.0, -0.4, 0.0])            # u = 2.6: the same cell, far away in the parameters
        s = self._sampler(stray)
        value, point = s._stray_best(self.CELL, 1e-6)
        assert value == -1.2 and point.tolist() == stray.tolist()
        jobs, next_id = s.create_patching_wave_jobs(0, None, 0)
        (job,) = [j for j in jobs if j.known_fitness is not None]
        assert job.grid_idx == self.CELL and job.test_profiled_params.tolist() == stray.tolist()
        (task,) = job.start()
        job.process_result({'params': task['params'], 'target_val': -1.2, 'derived': _target(stray)[1],
                            'context': task['context']})
        assert job.will_update
        run, _ = job.on_finish(next_id)
        assert run.type == 'PATCHING_LBFGSB' and np.allclose(run.start_params_full, stray)
        # once only, unless a better one turns up
        assert s._stray_best(self.CELL, 1e-6) is None
        assert not [j for j in s.create_patching_wave_jobs(0, None, 0)[0] if j.known_fitness is not None]

    def test_point_next_to_the_cells_own(self):
        s = self._sampler(np.array([1.26, 0.0, 1.26, 0.0]))
        assert s._stray_best(self.CELL, 1e-6) is None

    def test_projection_over_parameters(self):
        s = ProfileProjector(target_func=_target, bounds=BOUNDS,
                             projections=[{'dims': [0, 1], 'grid_points': [10, 10]}])
        s.population[(5, 5)] = _cell_state(np.zeros(2), -1.0)
        assert s._stray_best((5, 5), 1e-6) is None


def _quadratic_profile_errors(solution):
    """Cells of the region of interest without a value, more than 0.05 below
    the value at the grid point, and above the supremum over the cell. The
    profile over (u, v) is -(u^2 + v^2) / 4."""
    axes = [np.asarray(a) for a in solution['grid_axes']]
    w = axes[0][1] - axes[0][0]
    got = {tuple(k): v['likelihood'] for k, v in solution['solutions'].items()}
    n = len(axes[0])
    roi = [(i, j) for i in range(n) for j in range(n)
           if -(axes[0][i] ** 2 + axes[1][j] ** 2) / 4 > -4.0]
    missing = low = high = 0
    for (i, j) in roi:
        if (i, j) not in got:
            missing += 1
            continue
        node = -(axes[0][i] ** 2 + axes[1][j] ** 2) / 4
        du = max(abs(axes[0][i]) - 0.5 * w, 0.0)
        dv = max(abs(axes[1][j]) - 0.5 * w, 0.0)
        low += got[(i, j)] < node - 0.05
        high += got[(i, j)] > -(du ** 2 + dv ** 2) / 4 + 1e-6
    return len(roi), missing, low, high


class TestScan:
    @pytest.mark.parametrize('method', ['de', 'lbfgsb'])
    def test_quadratic_over_two_sums(self, method):
        np.random.seed(7)
        out = run_virtual_scan(_target, BOUNDS, [dict(UV, optimization_method=method)], n_workers=4,
                               derived_names=['u', 'v'], n_initial_optimizations=10)
        solution = out['results'][0]['coarse_solution']
        n_roi, missing, low, high = _quadratic_profile_errors(solution)
        assert n_roi == 45 and missing == 0 and low == 0 and high == 0
        some = next(iter(solution['solutions'].values()))
        assert np.allclose(_target(some['full_params'])[1], some['derived'])

    @pytest.mark.parametrize('method', ['de', 'lbfgsb'])
    def test_activation_after_the_recheck(self, method):
        """Cells that the first optimisation did not activate are activated
        after the recheck, and optimised, patched and rechecked in turn."""
        def hook(s):
            # No expansion until the recheck has run once: the first
            # optimisation stage ends with the cells around the maximum only.
            state = {'rechecked': False}
            activate, recheck = s.create_dynamic_activation_jobs, s.create_derived_recheck_jobs

            def gated_activation(next_job_id, *args, **kwargs):
                if not state['rechecked']:
                    return [], next_job_id
                return activate(next_job_id, *args, **kwargs)

            def noting_recheck(*args, **kwargs):
                state['rechecked'] = True
                return recheck(*args, **kwargs)

            s.create_dynamic_activation_jobs = gated_activation
            s.create_derived_recheck_jobs = noting_recheck

        np.random.seed(7)
        out = run_virtual_scan(_target, BOUNDS, [dict(UV, optimization_method=method)], n_workers=4,
                               derived_names=['u', 'v'], n_initial_optimizations=10, sampler_hook=hook)
        n_roi, missing, low, high = _quadratic_profile_errors(out['results'][0]['coarse_solution'])
        assert n_roi == 45 and missing == 0 and low == 0 and high == 0

    def test_input_space_and_derived_projections_in_one_scan(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)          # the plots are written to the working directory
        np.random.seed(3)
        # The two input-space projections overlap (eager_start); the derived ones run alone.
        projections = [{'dims': [0, 1], 'grid_points': [8, 8]}, {'dims': [2, 3], 'grid_points': [8, 8]},
                       dict(UV), {'derived': ['u'], 'ranges': [[-6.0, 6.0]], 'grid_points': [12]}]
        out = run_virtual_scan(_target, BOUNDS, projections, n_workers=4, derived_names=['u', 'v'],
                               n_initial_optimizations=10, save_plots=True,
                               samples_output_file=str(tmp_path / 'samples.csv'),
                               volume_sampling={'n_walkers': 20, 'n_steps': 2,
                                                'output_file': str(tmp_path / 'volume.csv')})
        results = out['results']
        plots = sorted(f.name for f in tmp_path.glob('*.png'))
        assert 'profile_plot_rank_0_derived_u_v_coarse.png' in plots
        assert 'profile_plot_rank_0_derived_u_coarse.png' in plots
        assert 'profile_plot_rank_0_dims_0_1_coarse.png' in plots
        assert [r['coarse_solution']['derived'] for r in results] == [None, None, ['u', 'v'], ['u']]
        assert [r['coarse_solution']['projection_dims'] for r in results] == [[0, 1], [2, 3], [], []]
        n_roi, missing, low, high = _quadratic_profile_errors(results[2]['coarse_solution'])
        assert missing == 0 and low == 0 and high == 0
        # the 1D profile over u is -u^2 / 4
        sol = results[3]['coarse_solution']
        u = np.asarray(sol['grid_axes'][0])
        for (i,), cell in sol['solutions'].items():
            if -u[i] ** 2 / 4 > -4.0:
                assert cell['likelihood'] > -u[i] ** 2 / 4 - 0.05
        from paraprof.sample_io import read_samples
        assert read_samples(str(tmp_path / 'samples.csv')).shape[1] == 4 + 2 + 2


def _polar_target(p):
    """Maximum 0 at phi = 0, r = 1: on the bound of the periodic phi."""
    phi, r, x = p
    u, v = r * np.cos(phi), r * np.sin(phi)
    return -((u - 1.0) ** 2 + v ** 2) / 0.5 - x ** 2 / 2.0, [u, v]


def _polar_grad(p):
    phi, r, x = p
    u, v = r * np.cos(phi), r * np.sin(phi)
    du, dv = -4.0 * (u - 1.0), -4.0 * v
    return np.array([-du * v + dv * u, du * np.cos(phi) + dv * np.sin(phi), -x])


class TestPeriodicAndUserGradient:
    BOUNDS = np.array([[0.0, 2 * np.pi], [0.0, 2.0], [-3.0, 3.0]])
    PROJ = {'derived': ['u', 'v'], 'ranges': [[-2.0, 2.0], [-2.0, 2.0]], 'grid_points': [12, 12]}

    def test_cell_run_ignores_the_user_gradient(self):
        s = ProfileProjector(target_func=_polar_target, grad_func=_polar_grad, bounds=self.BOUNDS,
                             projections=[dict(self.PROJ)], derived_names=['u', 'v'])
        x0 = np.array([0.3, 1.0, 0.1])
        job = _cell_job(s, s._cell_of_derived(_polar_target(x0)[1]), x0, target=_polar_target)
        assert not job.has_user_grad and job.use_hessian
        start = LBFGSBJob(1, 'INITIAL_OPTIMIZATION', s, (0, 1, 2), x0, None, x0)
        assert start.has_user_grad

    @pytest.mark.parametrize('grad', [None, _polar_grad])
    def test_scan(self, grad):
        np.random.seed(5)
        out = run_virtual_scan(_polar_target, self.BOUNDS, [dict(self.PROJ)], n_workers=4,
                               derived_names=['u', 'v'], periodic=[0], grad_func=grad)
        solution = out['results'][0]['coarse_solution']
        assert abs(out['global_max']) < 1e-6
        axes = [np.asarray(a) for a in solution['grid_axes']]
        w = axes[0][1] - axes[0][0]
        cells = solution['solutions']
        checked = 0
        for i, u in enumerate(axes[0]):
            for j, v in enumerate(axes[1]):
                # cells that lie inside the disc r <= 2 with their whole area
                if np.hypot(abs(u) + w / 2, abs(v) + w / 2) > 2.0:
                    continue
                du = max(abs(u - 1.0) - w / 2, 0.0)
                dv = max(abs(v) - w / 2, 0.0)
                sup = -(du ** 2 + dv ** 2) / 0.5
                if sup <= -4.0:
                    continue
                checked += 1
                assert (i, j) in cells
                assert sup - 0.1 < cells[(i, j)]['likelihood'] <= sup + 1e-6
        assert checked > 30


# --------------------------------------------------------------------------- #
# Under mpiexec: the derived values travel from the workers to the master.
# --------------------------------------------------------------------------- #
RUNNER = textwrap.dedent("""
    import json
    import numpy as np
    from mpi4py import MPI
    from paraprof import ProfileProjector, run_scan, worker_main, set_log_level
    set_log_level('WARNING')

    def target(p):
        x = np.asarray(p, dtype=float)
        return -float(np.sum(x ** 2)) / 2.0, {'u': x[0] + x[2], 'v': x[1] + x[3]}

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    bounds = np.array([[-5.0, 5.0]] * 4)
    projections = [{'derived': ['u', 'v'], 'ranges': [[-6.0, 6.0], [-6.0, 6.0]], 'grid_points': [12, 12]}]
    np.random.seed(7)
    if rank == 0:
        with ProfileProjector(target_func=target, bounds=bounds, projections=projections,
                              derived_names=['u', 'v'], n_initial_optimizations=10) as sampler:
            results = run_scan(comm=comm, sampler=sampler, projections=projections, myrank=0)
            sol = results[0]['coarse_solution']
            out = {'cells': [[list(map(int, k)), float(v['likelihood'])] for k, v in sol['solutions'].items()],
                   'axes': [list(map(float, a)) for a in sol['grid_axes']]}
            print('RESULT ' + json.dumps(out))
    else:
        worker_main(comm, rank)
""")


@pytest.mark.skipif(shutil.which('mpiexec') is None, reason='mpiexec not on PATH')
def test_derived_projection_under_mpiexec():
    with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as f:
        f.write(RUNNER)
        path = f.name
    env = {k: v for k, v in os.environ.items() if not k.startswith(('OMPI_', 'OPAL_', 'PMIX_', 'PMI_'))}
    try:
        proc = subprocess.run(['mpiexec', '--allow-run-as-root', '--oversubscribe', '-n', '4', sys.executable, path],
                              capture_output=True, text=True, timeout=300, env=env)
    finally:
        os.unlink(path)
    assert proc.returncode == 0, proc.stderr[-2000:]
    line = [l for l in proc.stdout.splitlines() if l.startswith('RESULT ')]
    assert line, proc.stdout
    out = json.loads(line[0][len('RESULT '):])
    solution = {'grid_axes': out['axes'],
                'solutions': {tuple(k): {'likelihood': v} for k, v in out['cells']}}
    n_roi, missing, low, high = _quadratic_profile_errors(solution)
    assert n_roi == 45 and missing == 0 and low == 0 and high == 0
