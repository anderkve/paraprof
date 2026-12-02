"""The warm-start file in a scan run through ``run_scan``."""
import collections

import numpy as np

from virtual_pool import run_virtual_scan


def _target(p):
    return -float(np.sum(np.asarray(p, dtype=float) ** 2))


BOUNDS = np.array([[-5.0, 5.0]] * 4)
PROJECTIONS = [{'dims': [0, 1], 'grid_points': [10, 10]}, {'dims': [2], 'grid_points': [10]}]


def _job_types(out):
    return collections.Counter(out['timeline'][3])


def test_first_projection_reads_the_warm_start_file(tmp_path):
    path = str(tmp_path / 'samples.csv')
    np.random.seed(3)
    first = run_virtual_scan(_target, BOUNDS, PROJECTIONS, n_workers=4, samples_output_file=path)
    assert _job_types(first)['INITIAL_OPTIMIZATION'] > 0

    np.random.seed(3)
    second = run_virtual_scan(_target, BOUNDS, PROJECTIONS, n_workers=4, warm_start_file=path)
    # no global starts in any projection, and the same grid values
    assert _job_types(second)['INITIAL_OPTIMIZATION'] == 0
    assert second['target_calls'] < first['target_calls']
    for a, b in zip(first['results'], second['results']):
        va = {k: v['likelihood'] for k, v in a['coarse_solution']['solutions'].items()}
        vb = {k: v['likelihood'] for k, v in b['coarse_solution']['solutions'].items()}
        inside = [k for k, v in va.items() if v > -4.0]
        assert inside and all(k in vb and abs(va[k] - vb[k]) < 1e-3 for k in inside)


def test_missing_warm_start_file_runs_the_global_starts(tmp_path):
    np.random.seed(3)
    out = run_virtual_scan(_target, BOUNDS, PROJECTIONS[:1], n_workers=4,
                           warm_start_file=str(tmp_path / 'not_there.csv'))
    assert _job_types(out)['INITIAL_OPTIMIZATION'] > 0


def test_csv_sample_file_starts_with_header_line(tmp_path):
    path = str(tmp_path / 'samples.csv')
    np.random.seed(3)
    run_virtual_scan(_target, BOUNDS, PROJECTIONS, n_workers=4, samples_output_file=path)
    with open(path) as f:
        lines = f.read().splitlines()
    names = [f'x{i}' for i in range(len(BOUNDS))] + ['logL', 'phase']
    assert lines[0] == '# ' + ', '.join(names)
    assert not any(ln.startswith('#') for ln in lines[1:])
