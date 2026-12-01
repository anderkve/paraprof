"""run_scan releases the workers when the master fails."""
import pytest

import paraprof.master as master
from paraprof.master import TASK_TERMINATE, run_scan
from virtual_pool import _MPIShim


class _Comm:
    """Stands in for the MPI communicator: records what is sent to whom."""

    def __init__(self, size):
        self.size = size
        self.sent = []

    def Get_size(self):
        return self.size

    def isend(self, obj, dest):
        self.sent.append((dest, obj))


@pytest.fixture(autouse=True)
def _no_mpi(monkeypatch):
    monkeypatch.setattr(master, 'MPI', _MPIShim)


def test_workers_are_terminated_when_the_master_raises(monkeypatch):
    def failing(**kwargs):
        raise RuntimeError("master failed")

    monkeypatch.setattr(master, 'run_all_projections', failing)
    comm = _Comm(4)
    with pytest.raises(RuntimeError, match="master failed"):
        run_scan(comm, sampler=None, projections=[], broadcast_target_func=False)
    assert sorted(comm.sent) == [(1, TASK_TERMINATE), (2, TASK_TERMINATE), (3, TASK_TERMINATE)]


def test_workers_are_terminated_once_after_a_scan(monkeypatch):
    monkeypatch.setattr(master, 'run_all_projections', lambda **kwargs: ['result'])
    comm = _Comm(3)
    assert run_scan(comm, sampler=None, projections=[], broadcast_target_func=False) == ['result']
    assert sorted(comm.sent) == [(1, TASK_TERMINATE), (2, TASK_TERMINATE)]
