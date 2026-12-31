"""Tests for the emulator option, run on virtual workers (no MPI)."""
import numpy as np
import pytest

from paraprof import ProfileProjector
from paraprof.emulation import trusted_components
from paraprof.exceptions import ConfigurationError
from virtual_pool import run_virtual_scan

CENTRE = np.array([0.45, 0.55, 0.50, 0.40])
_A = np.eye(4) + 0.3 * np.random.default_rng(7).standard_normal((4, 4))
_A /= np.linalg.norm(_A, axis=1, keepdims=True)
_A /= np.array([0.10, 0.12, 0.05, 0.15])
M = _A.T @ _A


def bowl(x):
    """A quadratic bowl with a quartic term, so that a run takes several steps."""
    d = np.asarray(x, dtype=float) - CENTRE
    q = float(d @ M @ d)
    return -10.0 - 0.5 * q - 0.05 * q * q


def bowl_gradient(x):
    d = np.asarray(x, dtype=float) - CENTRE
    return -(1.0 + 0.2 * float(d @ M @ d)) * (M @ d)


class Silent:
    """Knows nothing."""
    def __init__(self):
        self.values = 0
        self.derivatives = 0

    def learn(self, x, value):
        self.values += 1

    def predict(self, x):
        return 0.0, np.inf

    def learn_gradient(self, x, dims, gradient, sigma):
        self.derivatives += len(dims)

    def predict_gradient(self, x, dims):
        return np.zeros(len(dims)), np.full(len(dims), np.inf)


class Exact(Silent):
    """Knows the target and its gradient."""
    def predict(self, x):
        return bowl(x), 0.0

    def predict_gradient(self, x, dims):
        return bowl_gradient(x)[list(dims)], np.zeros(len(dims))


class ExactValues:
    """Knows the target; has no gradients."""
    def learn(self, x, value):
        pass

    def predict(self, x):
        return bowl(x), 0.0


class WrongSign(Silent):
    """Sure of a gradient that points the wrong way."""
    def predict_gradient(self, x, dims):
        return -bowl_gradient(x)[list(dims)], np.zeros(len(dims))


def scan(emulator=None, method='lbfgsb', projections=None, target=bowl, emulator_settings=None, **kwargs):
    np.random.seed(3)
    held = []
    if projections is None:
        projections = [{'dims': [0, 1], 'grid_points': [12, 12], 'optimization_method': method}]
    out = run_virtual_scan(
        target, [(0.0, 1.0)] * 4, projections,
        3, jitter=0.05, seed=3, roi_threshold=4.0, n_initial_optimizations=6,
        max_patching_waves=2, lbfgsb_max_iter=20, emulator=emulator,
        advanced_config={'emulator': emulator_settings or {}}, sampler_hook=held.append, **kwargs)
    out['emulation'] = held[0].emulation
    return out


def cells(out):
    return out['results'][-1]['coarse_solution']['solutions']


def largest_difference(a, b):
    """Over all projections and grids of two scans."""
    largest = 0.0
    for ra, rb in zip(a['results'], b['results']):
        for grid in ('coarse_solution', 'refined_solution'):
            if ra.get(grid):
                sa, sb = ra[grid]['solutions'], rb[grid]['solutions']
                assert sa.keys() == sb.keys()
                largest = max([largest] + [abs(sa[c]['likelihood'] - sb[c]['likelihood']) for c in sa])
    return largest


@pytest.fixture(scope='module', params=['lbfgsb', 'de'])
def plain(request):
    return request.param, scan(method=request.param)


def test_an_emulator_that_knows_nothing_changes_nothing(plain):
    method, base = plain
    emulator = Silent()
    out = scan(emulator, method)
    assert out['evaluations'] == base['evaluations']
    assert largest_difference(out, base) == 0.0
    assert emulator.values > 0 and emulator.derivatives > 0


def test_an_exact_emulator_saves_evaluations(plain):
    method, base = plain
    out = scan(Exact(), method)
    assert out['evaluations'] < 0.6 * base['evaluations']
    assert largest_difference(out, base) < 1e-6
    # every stored value is an evaluation of the target
    for entry in cells(out).values():
        assert entry['likelihood'] == bowl(entry['full_params'])
    # evaluations that the master skipped are not counted
    assert out['target_calls'] == out['evaluations']
    emulation = out['emulation']
    assert emulation.comparisons_settled > 0
    assert emulation.gradient_components_predicted > emulation.gradient_components_measured


def test_values_alone_settle_comparisons(plain):
    method, base = plain
    out = scan(ExactValues(), method)
    assert out['evaluations'] < base['evaluations']
    assert largest_difference(out, base) < 1e-6
    assert out['emulation'].comparisons_settled > 0
    assert out['emulation'].gradient_components_predicted == 0


def test_gradients_can_be_switched_off():
    out = scan(Exact(), emulator_settings={'gradients': False})
    assert out['emulation'].comparisons_settled > 0
    assert out['emulation'].gradient_components_predicted == 0


def test_user_gradient_comes_first():
    base = scan(grad_func=bowl_gradient)
    out = scan(Exact(), grad_func=bowl_gradient)
    assert out['evaluations'] < base['evaluations']
    assert largest_difference(out, base) < 1e-6
    assert out['emulation'].gradient_components_predicted == 0


def test_projection_over_a_derived_quantity():
    def target(x):
        return bowl(x), np.array([x[2] + x[3]])

    settings = dict(projections=[{'derived': ['s'], 'ranges': [[0.5, 1.3]], 'grid_points': [10]}],
                    target=target, derived_names=['s'])
    base = scan(**settings)
    silent = scan(Silent(), **settings)
    assert silent['evaluations'] == base['evaluations']
    assert largest_difference(silent, base) == 0.0
    # the cell jobs do not use the emulator, the global starts do
    out = scan(Exact(), **settings)
    assert out['emulation'].comparisons_settled == 0
    assert out['emulation'].gradient_components_predicted > 0
    assert cells(out).keys() == cells(base).keys()


def test_several_projections_and_a_refined_grid():
    projections = [{'dims': [0], 'grid_points': [20]},
                   {'dims': [2, 3], 'grid_points': [8, 8]},
                   {'dims': [0, 1], 'grid_points': [8, 8], 'grid_refinement_factor': 2,
                    'patch_refined_grid': True}]
    base = scan(projections=projections)
    out = scan(Exact(), projections=projections)
    assert out['evaluations'] < 0.7 * base['evaluations']
    assert largest_difference(out, base) < 1e-6


def test_a_wrong_gradient_costs_evaluations_not_accuracy(plain):
    method, base = plain
    out = scan(WrongSign(), method)
    assert out['evaluations'] > base['evaluations']
    assert largest_difference(out, base) < 1e-6


def test_emulator_validation():
    class NoPredict:
        def learn(self, x, value):
            pass

    class HalfGradients(ExactValues):
        def predict_gradient(self, x, dims):
            pass

    for bad in (NoPredict(), HalfGradients(), object()):
        with pytest.raises(ConfigurationError):
            ProfileProjector(target_func=bowl, bounds=[(0.0, 1.0)] * 4,
                             projections=[{'dims': [0, 1], 'grid_points': [4, 4]}], emulator=bad)


def test_trusted_components():
    H = np.diag([1.0, 1.0, 4.0])
    g = np.array([1.0, 1.0, 1.0])               # promises a gain of 3
    none = np.zeros(3)
    assert trusted_components(g, none, H, 1e-4).all()
    # the uncertain component that hides most is measured first
    assert list(trusted_components(g, np.array([0.1, 0.1, 2.0]), H, 1e-4)) == [True, True, False]
    assert not trusted_components(g, np.full(3, 5.0), H, 1e-4).any()
    assert list(trusted_components(g, np.array([0.0, np.inf, 0.0]), H, 1e-4)) == [True, False, True]

    # Near the end the gain itself must stay below the tolerance.
    small = 1e-3 * g                            # promises 3e-6
    assert trusted_components(small, none, H, 1e-4).all()
    assert not trusted_components(small, np.full(3, 0.02), H, 1e-4).all()
    assert not trusted_components(small, none, H, 1e-4, may_end=False).any()
