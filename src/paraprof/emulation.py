"""Use of an emulator of the target function in the master.

An emulator is an object with the methods

    learn(x, value)                 the target value at the parameter point x
    predict(x) -> (mean, sigma)     the target at x, and the standard deviation
                                    of that prediction

and, to stand in for finite-difference gradients, also

    learn_gradient(x, dims, gradient, sigma)
        measured derivatives of the target by the parameters ``dims`` at x.
        ``sigma`` is their standard deviation from the numerical noise of the
        target (0 where not known).
    predict_gradient(x, dims) -> (mean, sigma)
        two arrays with one entry per parameter in ``dims``.

``sigma = inf`` says that the emulator knows nothing at x.

The master passes every evaluation that comes back from a worker to ``learn``,
except the finite-difference probes of the L-BFGS-B runs, whose content
arrives through ``learn_gradient``. A value from the emulator is used in two
places: to skip an evaluation whose only use is a comparison that the
prediction settles (``Emulation.settles``, ``Emulation.below_first``), and as
a component of a gradient (``LBFGSBJob._predicted_gradient``). No predicted
value enters the result of a scan.
"""
import time

import numpy as np


class Emulation:
    """The emulator of a scan, the settings of its use and what it saved."""

    def __init__(self, emulator, sigmas=3.0, gradients=True, gradient_sigmas=2.0):
        self.emulator = emulator
        # A comparison is settled if the prediction is this many standard
        # deviations below the value to beat.
        self.sigmas = float(sigmas)
        # Sigma factor of the rule for gradients (trusted_components).
        self.gradient_sigmas = float(gradient_sigmas)
        self.gradients = bool(gradients) and hasattr(emulator, 'predict_gradient')
        self.comparisons_settled = 0
        self.activations_skipped = 0
        self.gradient_components_predicted = 0
        self.gradient_components_measured = 0
        # Time spent in the emulator. The master does nothing else meanwhile.
        self.seconds = 0.0

    def _call(self, method, *args):
        start = time.perf_counter()
        out = method(*args)
        self.seconds += time.perf_counter() - start
        return out

    def learn(self, result):
        """Pass the evaluation in ``result`` to the emulator."""
        context = result['context']
        if (context.get('sub_type') == 'LBFGS_GRADIENT'
                or context.get('type') in ('NOISE_ESTIMATE', 'PERIODIC_CHECK')):
            return      # a tiny step from a point that is learned anyway
        value = result['target_val']
        if value is None or not np.isfinite(value):
            return
        self._call(self.emulator.learn, np.asarray(result['params'], dtype=float), float(value))

    def settles(self, task):
        """True if ``task`` need not be evaluated.

        A task with ``beat`` in its context is evaluated only to see whether
        its value exceeds that number. If the prediction is ``sigmas``
        standard deviations below it, the comparison counts as lost.
        """
        beat = task['context'].get('beat')
        if beat is None or not np.isfinite(beat):
            return False
        mean, sigma = self._call(self.emulator.predict, np.asarray(task['params'], dtype=float))
        if mean + self.sigmas * sigma < beat:
            self.comparisons_settled += 1
            return True
        return False

    def below_first(self, points):
        """Indices of the points that are predicted below the first of them
        by ``sigmas`` standard deviations of both predictions."""
        mean, sigma = np.array([self._call(self.emulator.predict, np.asarray(x, dtype=float))
                                for x in points], dtype=float).T
        below = mean + self.sigmas * sigma < mean[0] - self.sigmas * sigma[0]
        self.activations_skipped += int(below.sum())
        return np.flatnonzero(below)

    def predict_gradient(self, x, dims):
        """(mean, sigma) of the derivatives of the target by the parameters ``dims``."""
        mean, sigma = self._call(self.emulator.predict_gradient, np.asarray(x, dtype=float), list(dims))
        return np.asarray(mean, dtype=float), np.asarray(sigma, dtype=float)

    def learn_gradient(self, x, dims, gradient, sigma):
        self.gradient_components_measured += len(dims)
        self._call(self.emulator.learn_gradient, np.asarray(x, dtype=float), list(dims),
                   np.asarray(gradient, dtype=float), np.asarray(sigma, dtype=float))


def trusted_components(g, s, H, tolerance, may_end=True):
    """Which components of a predicted gradient may stand in for measured ones.

    ``g`` is the predicted gradient of the objective, ``s`` the uncertainty of
    its components (a multiple of their standard deviations) and ``H`` the
    inverse Hessian of the run's model, all in normalised coordinates.

    A step promises the gain ``g^T H g / 2``, and the uncertainty could hide
    ``s^T |H| s / 2``. Components are dropped, the one that hides most first,
    until the others hide less than the tolerance or a quarter of the promised
    gain. Where the promised gain is below the tolerance the run would end on
    this gradient. The gain must then be below the tolerance with the
    uncertainty added too: ``(|g| + s)^T |H| (|g| + s) / 2``. With
    ``may_end=False`` no component is trusted there.

    Returns a boolean array: True for the components to take from ``g``.
    """
    use = np.isfinite(g) & np.isfinite(s)
    g = np.where(use, g, 0.0)
    s = np.where(use, s, 0.0)
    promised = 0.5 * float(g @ H @ g)
    if promised < tolerance and not may_end:
        return np.zeros(len(g), dtype=bool)
    bar = max(tolerance, 0.25 * promised)
    floor = np.abs(g) if promised < tolerance else 0.0
    A = np.abs(H)
    while use.any():
        u = floor + s
        if 0.5 * float(u @ A @ u) <= bar:
            break
        worst = int(np.argmax(np.where(use, s * (A @ u), -1.0)))
        use[worst] = False
        s[worst] = 0.0
    return use
