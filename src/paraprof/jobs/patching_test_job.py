"""Patching test job for wave-based patching verification."""
from .base import Job


class PatchingTestJob(Job):
    """Test whether a grid point improves when using a neighbor's profiled params."""
    def __init__(self, job_id, sampler, grid_idx, test_profiled_params,
                 wave_number, known_fitness=None):
        super().__init__(job_id, 'PATCHING_TEST', sampler)
        self.grid_idx = grid_idx
        self.test_profiled_params = test_profiled_params
        self.wave_number = wave_number

        # Store current best for comparison
        self.current_best_fitness = self.sampler.population[self.grid_idx]['best_fitness']
        self.cell_value = sampler.derived_cell_value(grid_idx)
        # A gain below what an L-BFGS-B run takes as converged is not one:
        # two optima of equal height would otherwise be swapped back and forth.
        self.min_gain = max(sampler.lbfgsb_cell_ftol, 4.0 * sampler.lbfgsb_noise)
        self.test_fitness = None
        self.will_update = False
        # Set for a point that is known to beat the cell. It is evaluated
        # once more, so that the job takes the same path as any other test.
        self.known_fitness = known_fitness

    def start(self):
        """Return task to evaluate the test parameters."""
        full_params = self.sampler._construct_params(self.grid_idx, self.test_profiled_params)
        context = {
            'type': self.type,
            'job_id': self.id,
            'grid_idx': self.grid_idx,
            'wave_number': self.wave_number
        }
        if not self.sampler.derived_mode and self.known_fitness is None:
            # the test only counts if it beats the cell by min_gain
            context['beat'] = float(self.current_best_fitness + self.min_gain)
        return [{'params': full_params, 'context': context}]

    def process_result(self, result):
        """Store the test fitness result."""
        self.test_fitness = self.sampler.fitness_for_cell(result, self.grid_idx)
        self.success = True
        self._is_finished = True

        # Check if we found an improvement
        if self.known_fitness is not None:
            self.will_update = True
        elif self.sampler.beats_cell(result, self.test_fitness, self.grid_idx,
                                   self.current_best_fitness, self.cell_value, self.min_gain):
            self.will_update = True

        return []

    def on_finish(self, next_job_id):
        """If the test point improved the cell, start an L-BFGS-B run from it."""
        if not self.success or not self.will_update:
            return None

        # Import here to avoid circular dependency
        from .lbfgsb_job import LBFGSBJob

        # Construct full parameter vector for initial evaluation
        start_params_full = self.sampler._construct_params(
            self.grid_idx, self.test_profiled_params
        )

        # L-BFGS-B job from the improved starting point, tagged as part of the patching wave
        job = LBFGSBJob(
            job_id=next_job_id,
            job_type='PATCHING_LBFGSB',
            sampler=self.sampler,
            opt_dims=tuple(self.sampler.profiled_dims),
            start_params=self.test_profiled_params,
            grid_idx=self.grid_idx,
            start_params_full=start_params_full,
            seed_history=None,
            start_fitness=self.test_fitness
        )

        # Store wave context in the job for tracking
        job.wave_number = self.wave_number
        job.grid_idx = self.grid_idx

        return (job, next_job_id + 1)
