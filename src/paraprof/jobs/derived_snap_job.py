"""One evaluation that a polish of a derived projection asks for when it ends."""
import numpy as np

from .base import Job


class DerivedSnapJob(Job):
    """Evaluate one point for a cell of a projection over derived quantities:
    the end point of a polish moved back into its cell, or a point converged
    on a face of the cell moved to just inside that face.

    The sampler's in-cell record takes the value through
    ``_register_target_call``; the population of the cell is updated here.
    """

    def __init__(self, job_id, sampler, grid_idx, full_params):
        super().__init__(job_id, 'DERIVED_SNAP', sampler)
        self.grid_idx = grid_idx
        self.full_params = np.asarray(full_params, dtype=float)

    def start(self):
        return [{'params': self.full_params,
                 'context': {'type': self.type, 'job_id': self.id}}]

    def process_result(self, result):
        sampler = self.sampler
        fit = sampler.fitness_for_cell(result, self.grid_idx)
        state = sampler.population.get(self.grid_idx)
        if state is not None and np.isfinite(fit) and fit > state['best_fitness']:
            k = int(np.argmax(state['fitnesses']))
            state['fitnesses'][k] = fit
            state['profiled_params'][k] = np.asarray(result['params'], dtype=float)[sampler.profiled_dims]
            state['best_fitness'] = fit
        self.success = True
        self._is_finished = True
        return []
