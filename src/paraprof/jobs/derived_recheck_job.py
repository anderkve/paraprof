"""Recheck of one cell of a projection over derived quantities."""
import numpy as np

from ..derived_constants import RECHECK_DISTINCT, RECHECK_TOLERANCE
from .base import Job


class DerivedRecheckJob(Job):
    """Evaluate candidate points at one cell and polish the best one if it
    beats the cell's value.

    The cell of a derived projection is a slab of the parameter space that
    can hold several optima of the target. The candidates are the points of
    other cells and of the pool, moved into this cell (see
    ``ProfileProjector._derived_recheck_seeds``).
    """

    def __init__(self, job_id, sampler, grid_idx, candidate_seeds, wave_number):
        super().__init__(job_id, 'DERIVED_RECHECK', sampler)
        self.grid_idx = grid_idx
        self.candidate_seeds = candidate_seeds
        self.wave_number = wave_number

        self.current_best_fitness = sampler.population[grid_idx]['best_fitness']
        self.min_gain = sampler.derived_recheck_min_gain()
        self.best_seed = None
        self.best_seed_fitness = -np.inf
        self.seed_fitness = np.full(len(candidate_seeds), -np.inf)
        self.pending = len(candidate_seeds)
        self.will_update = False

    def start(self):
        if not self.candidate_seeds:
            self.success = True
            self._is_finished = True
            return []
        return [{'params': self.sampler._construct_params(self.grid_idx, seed),
                 'context': {'type': self.type, 'job_id': self.id, 'seed_idx': i}}
                for i, seed in enumerate(self.candidate_seeds)]

    def process_result(self, result):
        i = result['context']['seed_idx']
        f = self.sampler.fitness_for_cell(result, self.grid_idx)
        self.seed_fitness[i] = f
        if np.isfinite(f) and f > self.best_seed_fitness:
            self.best_seed_fitness = f
            self.best_seed = self.candidate_seeds[i]
        self.pending -= 1
        if self.pending == 0:
            self.success = True
            self._is_finished = True
            self.will_update = (self.best_seed is not None
                                and self.best_seed_fitness - self.current_best_fitness > self.min_gain)
        return []

    def _seeds_to_polish(self):
        """``(seed, fitness)`` pairs to polish: the best seed if it beats the
        cell, and up to ``recheck_max_polishes`` seeds from other optima
        within ``RECHECK_TOLERANCE`` of the cell's value. A seed from a better
        optimum, moved into the cell to first order, can evaluate below the
        cell's value by the error of that move alone."""
        sampler = self.sampler
        chosen = []
        if self.will_update:
            chosen.append((self.best_seed, self.best_seed_fitness))
        if sampler.derived_recheck_max_polishes <= 0:
            return chosen
        extent = sampler._profiled_extent()
        taken = [sampler._best_profiled_params(self.grid_idx)] + [c[0] for c in chosen]
        for i in np.argsort(-self.seed_fitness):
            f = self.seed_fitness[i]
            if not np.isfinite(f) or f < self.current_best_fitness - RECHECK_TOLERANCE:
                break
            seed = np.asarray(self.candidate_seeds[i], dtype=float)
            if all(np.linalg.norm(sampler._param_delta(seed, t, sampler.profiled_dims) / extent)
                   > RECHECK_DISTINCT for t in taken):
                chosen.append((seed, f))
                taken.append(seed)
                if len(chosen) >= 1 + sampler.derived_recheck_max_polishes:
                    break
        return chosen

    def on_finish(self, next_job_id):
        if not self.success:
            return None
        seeds = self._seeds_to_polish()
        if not seeds:
            return None

        from .lbfgsb_job import LBFGSBJob

        jobs = []
        for seed, f in seeds:
            jobs.append(LBFGSBJob(
                job_id=next_job_id,
                job_type='DERIVED_RECHECK_LBFGSB',
                sampler=self.sampler,
                opt_dims=tuple(self.sampler.profiled_dims),
                start_params=seed,
                grid_idx=self.grid_idx,
                start_params_full=self.sampler._construct_params(self.grid_idx, seed),
                seed_history=None,
                start_fitness=float(f),
            ))
            next_job_id += 1
        return (jobs if len(jobs) > 1 else jobs[0], next_job_id)
