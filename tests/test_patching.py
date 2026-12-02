"""Tests for the choice of neighbours in patching.

The unit tests plant grid points by hand and call the sampler helpers
directly. The last test runs patching on virtual workers (no MPI).
"""
import numpy as np
import pytest

import octant_lab
from paraprof import ProfileProjector
from paraprof.jobs.patching_test_job import PatchingTestJob


def _make_sampler(grid_points, **kwargs):
    """Projector over a quadratic with two profiled parameters."""
    n_proj = len(grid_points)
    return ProfileProjector(
        target_func=lambda p: -float(np.sum(p ** 2)),
        bounds=np.array([[-5.0, 5.0]] * (n_proj + 2)),
        projections=[{'dims': list(range(n_proj)), 'grid_points': list(grid_points)}],
        roi_threshold=100.0,
        **kwargs,
    )


def _set_cell(sampler, idx, profiled_params, fitness):
    """Plant a finished grid point."""
    sampler.population[idx] = {
        'profiled_params': np.array([np.asarray(profiled_params, dtype=float)]),
        'fitnesses': np.array([float(fitness)]),
        'best_fitness': float(fitness),
        'status': 'done',
        'improvement_history': [],
        'optimizer_state': None,
    }
    sampler.global_max_target_val = max(sampler.global_max_target_val, float(fitness))


def _plant_two_optima_1d(sampler, border):
    """Values falling with the index; grid points below ``border`` hold one
    optimum, the others a distant one. Both vary slowly along the grid, by a
    little more per grid step as the index grows."""
    for i in range(sampler.grid_shape[0]):
        drift = 0.01 * i + 0.0005 * i * i
        vec = [drift, -drift] if i < border else [3.0 + drift, 2.0]
        _set_cell(sampler, (i,), vec, fitness=-float(i))


def _neighbours(sampler, idx):
    """The neighbours of a grid point, each one grid step away."""
    return {n: 1 for n in sampler._get_valid_neighbors(idx) if n in sampler.population}


class TestPatchingSources:
    def test_smooth_grid_tests_only_the_higher_neighbour(self):
        sampler = _make_sampler([12])
        _plant_two_optima_1d(sampler, border=100)
        thresholds = sampler._jump_thresholds()

        assert sampler._patching_sources((5,), thresholds, _neighbours(sampler, (5,))) == [(4,)]
        # The highest grid point has no higher neighbour.
        assert sampler._patching_sources((0,), thresholds, _neighbours(sampler, (0,))) == []

    def test_neighbour_across_a_jump_is_tested_even_if_lower(self):
        sampler = _make_sampler([12])
        _plant_two_optima_1d(sampler, border=7)
        thresholds = sampler._jump_thresholds()

        # (6,) holds the first optimum; (7,) is lower and holds the other.
        assert sampler._patching_sources(
            (6,), thresholds, _neighbours(sampler, (6,))) == [(5,), (7,)]
        # (6,) is both the highest neighbour of (7,) and across the jump.
        assert sampler._patching_sources((7,), thresholds, _neighbours(sampler, (7,))) == [(6,)]

    def test_one_neighbour_per_optimum(self):
        sampler = _make_sampler([6, 6])
        for i in range(7):
            for j in range(7):
                vec = ([0.01 * i + 0.0005 * i * i, 0.01 * j + 0.0005 * j * j] if i < 4
                       else [3.0 + 0.01 * i, 2.0 + 0.01 * j + 0.0005 * j * j])
                _set_cell(sampler, (i, j), vec, fitness=-float(i) - 0.1 * j)
        thresholds = sampler._jump_thresholds()

        sources = sampler._patching_sources((3, 3), thresholds, _neighbours(sampler, (3, 3)))
        # The highest neighbour, and of the three across the jump the one
        # along an axis.
        assert sources == [(2, 2), (4, 3)]

    def test_only_the_given_grid_points_are_sources(self):
        sampler = _make_sampler([12])
        _plant_two_optima_1d(sampler, border=7)
        thresholds = sampler._jump_thresholds()

        assert sampler._patching_sources((6,), thresholds, {(7,): 1}) == [(7,)]
        assert sampler._patching_sources((6,), thresholds, {(5,): 1}) == [(5,)]
        assert sampler._patching_sources((6,), thresholds, {}) == []

    def test_further_away_only_across_a_jump(self):
        sampler = _make_sampler([12])
        _plant_two_optima_1d(sampler, border=7)
        thresholds = sampler._jump_thresholds()

        # (7,) holds the other optimum, three steps from (4,).
        assert sampler._patching_sources((4,), thresholds, {(7,): 3}) == [(7,)]
        # (1,) is higher than (4,) and holds the same optimum: three steps
        # away it is no source, one step away the higher neighbour is.
        assert sampler._patching_sources((4,), thresholds, {(1,): 3}) == []
        assert sampler._patching_sources((4,), thresholds, {(3,): 1}) == [(3,)]

    def test_nearest_grid_point_of_an_optimum_is_the_source(self):
        sampler = _make_sampler([12])
        _plant_two_optima_1d(sampler, border=7)
        thresholds = sampler._jump_thresholds()

        within = {(9,): 5, (7,): 3, (8,): 4}
        assert sampler._patching_sources((4,), thresholds, within) == [(7,)]

    def test_periodic_parameter_at_its_bounds_is_no_jump(self):
        sampler = _make_sampler([12], periodic=[1])
        for i in range(sampler.grid_shape[0]):
            # The periodic parameter crosses its bound between (5,) and (6,).
            drift = 0.01 * (i - 5.5) + 0.0005 * i * i
            first = -5.0 + drift if i >= 6 else 5.0 + drift
            _set_cell(sampler, (i,), [first, 0.0], fitness=-float(i))
        thresholds = sampler._jump_thresholds()

        assert sampler._patching_sources((5,), thresholds, _neighbours(sampler, (5,))) == [(4,)]


class TestPatchingWaveJobs:
    def test_wave_zero_tests_across_the_border_both_ways(self):
        sampler = _make_sampler([12])
        _plant_two_optima_1d(sampler, border=7)

        jobs, next_id = sampler.create_patching_wave_jobs(0, None, 0)
        tested = {(job.grid_idx, tuple(job.test_profiled_params)) for job in jobs}

        assert next_id == len(jobs)
        assert ((6,), tuple(sampler._best_profiled_params((7,)))) in tested
        assert ((7,), tuple(sampler._best_profiled_params((6,)))) in tested

    def test_later_wave_looks_ahead_across_the_jump(self):
        sampler = _make_sampler([12])
        _plant_two_optima_1d(sampler, border=7)
        assert sampler.patching_look_ahead() == 6

        jobs, _ = sampler.create_patching_wave_jobs(1, [(7,)], 0)
        tested = {(job.grid_idx, tuple(job.test_profiled_params)) for job in jobs}

        vec = tuple(sampler._best_profiled_params((7,)))
        # The six grid points before (7,) hold the other optimum and are
        # within reach. Of those after it, which hold the same optimum, only
        # the neighbour (8,) is tested, being lower. (0,) is out of reach.
        assert tested == {((i,), vec) for i in (1, 2, 3, 4, 5, 6, 8)}

    def test_look_ahead_shrinks_with_the_dimension(self):
        assert _make_sampler([12]).patching_look_ahead() == 6
        assert _make_sampler([12, 12]).patching_look_ahead() == 3
        sampler = ProfileProjector(
            target_func=lambda p: -float(np.sum(p ** 2)),
            bounds=np.array([[-5.0, 5.0]] * 5),
            projections=[{'dims': [0, 1, 2], 'grid_points': [4, 4, 4]}])
        assert sampler.patching_look_ahead() == 2

    def test_later_wave_in_2d_reaches_three_steps(self):
        sampler = _make_sampler([8, 8])
        for i in range(9):
            for j in range(9):
                vec = ([0.01 * i + 0.0005 * i * i, 0.01 * j + 0.0005 * j * j] if i < 5
                       else [3.0 + 0.01 * i, 2.0 + 0.01 * j + 0.0005 * j * j])
                _set_cell(sampler, (i, j), vec, fitness=-float(i) - 0.1 * j)

        jobs, _ = sampler.create_patching_wave_jobs(1, [(5, 4)], 0)
        across = {job.grid_idx for job in jobs if job.grid_idx[0] < 5}

        # Columns 2 to 4 hold the other optimum and are up to three steps
        # from (5, 4); so are rows 1 to 7.
        assert across == {(i, j) for i in (2, 3, 4) for j in range(1, 8)}

    def test_wave_cap_defaults_to_the_grid_size(self):
        sampler = _make_sampler([12, 30])
        assert sampler.patching_wave_cap() == 31

        sampler = _make_sampler([12, 30], max_patching_waves=4)
        assert sampler.patching_wave_cap() == 4


class TestPatchingTestJob:
    @pytest.mark.parametrize("gain, taken", [(1e-12, False), (1e-6, True)])
    def test_gain_must_exceed_the_convergence_tolerance(self, gain, taken):
        sampler = _make_sampler([12])
        _set_cell(sampler, (3,), [0.0, 0.0], fitness=-1.0)
        job = PatchingTestJob(0, sampler, (3,), np.array([0.1, 0.1]), wave_number=0)

        job.process_result({'target_val': -1.0 + gain})

        assert job.will_update is taken


def _two_optima_target(x):
    """Two projection parameters (a, b) and two profiled ones (p, q). q has
    two optima of unequal height, 0.8 apart in the target and far apart in q."""
    a, b, p, q = np.asarray(x, dtype=float)
    smooth = (-0.5 * ((a - 0.5) / 0.15) ** 2 - 0.5 * ((b - 0.5) / 0.15) ** 2
              - 0.5 * ((p - 0.5 - 0.3 * (a - 0.5)) / 0.05) ** 2)
    optima = np.logaddexp(-0.5 * ((q - 0.3) / 0.04) ** 2,
                          -0.8 - 0.5 * ((q - 0.7) / 0.04) ** 2)
    return float(smooth + optima)


def test_patching_repairs_a_planted_strip():
    """A row of grid points near the maximum is moved onto the lower optimum
    before patching starts. Patching puts every one back, and lowers none."""
    from virtual_pool import run_virtual_scan

    record = {}

    def hook(sampler):
        make_jobs = sampler.create_patching_wave_jobs

        def patch(wave_number, updated_points_last_wave, next_job_id, **kwargs):
            # the first wave 0; an activation round starts patching again
            if wave_number == 0 and 'strip' not in record:
                best = max(sampler.population,
                           key=lambda c: sampler.population[c]['best_fitness'])
                strip = [(best[0], best[1] + k) for k in (-2, -1, 0, 1, 2)]
                strip = [c for c in strip if c in sampler.population]
                for idx in strip:
                    st = sampler.population[idx]
                    k = int(np.argmax(st['fitnesses']))
                    moved = st['profiled_params'][k].copy()
                    moved[1] = 0.7
                    val = _two_optima_target(sampler._construct_params(idx, moved))
                    st['profiled_params'][k] = moved
                    st['fitnesses'][:] = val
                    st['best_fitness'] = val
                record['strip'] = strip
                record['before'] = {c: st['best_fitness']
                                    for c, st in sampler.population.items()}
            return make_jobs(wave_number, updated_points_last_wave, next_job_id, **kwargs)
        sampler.create_patching_wave_jobs = patch

    np.random.seed(11)
    out = run_virtual_scan(
        _two_optima_target, [(0.0, 1.0)] * 4,
        [{'dims': [0, 1], 'grid_points': [16, 16], 'optimization_method': 'lbfgsb'}],
        n_workers=5, seed=11, sampler_hook=hook,
        roi_threshold=4.0, n_initial_optimizations=8)

    assert len(record['strip']) >= 3
    after = {c: st['best_fitness'] for c, st in out['population'].items()}
    gains = [after[c] - record['before'][c] for c in record['strip']]
    # every planted grid point is back on the higher optimum, 0.8 above
    assert min(gains) > 0.7
    assert all(after[c] >= record['before'][c] - 1e-12 for c in record['before'])


@pytest.mark.parametrize('method', ['de', 'lbfgsb'])
def test_activation_after_patching(method):
    """Grid points that the optimisation stage did not activate are activated
    after patching, and optimised and patched in turn."""
    from virtual_pool import run_virtual_scan

    def target(p):
        return -float(np.sum(np.asarray(p) ** 2))

    def scan(gate):
        def hook(sampler):
            # No expansion until patching has run once: the optimisation
            # stage ends with the grid points around the maximum only.
            state = {'patched': False}
            activate, patch = sampler.create_dynamic_activation_jobs, sampler.create_patching_wave_jobs

            def gated_activation(next_job_id, *args, **kwargs):
                if gate and not state['patched']:
                    return [], next_job_id
                return activate(next_job_id, *args, **kwargs)

            def noting_patch(*args, **kwargs):
                state['patched'] = True
                return patch(*args, **kwargs)

            sampler.create_dynamic_activation_jobs = gated_activation
            sampler.create_patching_wave_jobs = noting_patch

        np.random.seed(3)
        out = run_virtual_scan(target, np.array([[-5.0, 5.0]] * 4),
                               [{'dims': [0, 1], 'grid_points': [20, 20], 'optimization_method': method}],
                               n_workers=4, n_initial_optimizations=10, sampler_hook=hook)
        return out['results'][0]['coarse_solution']['solutions']

    gated, free = scan(gate=True), scan(gate=False)
    inside = [idx for idx, cell in free.items() if cell['likelihood'] > -4.0]
    assert len(inside) > 9          # more than the grid points around the maximum
    for idx in inside:
        assert idx in gated and abs(gated[idx]['likelihood'] - free[idx]['likelihood']) < 1e-6


def test_patching_moves_a_displaced_border_back():
    """octant_6d, projection on s13: the upper octant is planted three grid
    points too far on the downhill side of the maximum. Patching has to take
    the lower octant from lower neighbours."""
    dims, npts = [4], [60]
    ref = octant_lab.reference(dims, npts)
    last = ref['oct'].shape[0] - 1

    def displaced(idx):
        return int(ref['oct'][max(0, min(last, idx[0] - 3))])

    rec = octant_lab.run(dims, npts, assign=displaced, ref=ref,
                         n_initial_optimizations=20)

    planted, _ = octant_lab.compare(rec['snaps']['before patching'], ref, rec['roi'])
    patched, _ = octant_lab.compare(rec['snaps']['end'], ref, rec['roi'])
    assert planted['wrong octant'] == 3
    assert patched['wrong octant'] == 0
    assert patched['ok'] == planted['ok'] + 3


def test_look_ahead_moves_a_border_several_grid_points_per_wave():
    """octant_6d, projection on s13 with 200 grid points: the upper octant is
    planted 20 grid points too far. One grid point per wave would take 21
    waves."""
    dims, npts = [4], [200]
    ref = octant_lab.reference(dims, npts)
    last = ref['oct'].shape[0] - 1

    def displaced(idx):
        return int(ref['oct'][max(0, min(last, idx[0] - 20))])

    rec = octant_lab.run(dims, npts, assign=displaced, ref=ref,
                         n_initial_optimizations=20)

    planted, _ = octant_lab.compare(rec['snaps']['before patching'], ref, rec['roi'])
    patched, _ = octant_lab.compare(rec['snaps']['end'], ref, rec['roi'])
    n_waves = 1 + max(wave for wave, _, _ in rec['patch_jobs'])
    assert planted['wrong octant'] == 20
    assert patched['wrong octant'] == 0
    assert n_waves <= 8
