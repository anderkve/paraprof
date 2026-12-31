"""
An emulator for ``ProfileProjector(emulator=...)`` made of StreamGP learners.

StreamGP learns a function from a stream of points and predicts it with an
uncertainty. It lives in the pygptreeo repository; from its root, install it
with ``pip install -e stream_gp``.

One learner emulates the target. One learner per parameter emulates the
derivative of the target by that parameter, from the gradients that the
L-BFGS-B runs measure. ``run_with_emulator.py`` uses the class.

In tests with 4 to 10 parameters this emulator took 5 to 10 ms of master time
per target call. With W workers it slows a scan down unless a target call
takes much longer than W times that.
"""
import numpy as np

from streamgp import StreamGP


class StreamGPEmulator:
    def __init__(self, min_points=100, min_gradients=30, **streamgp_options):
        """
        min_points: the target is not predicted before this many points are learned.
        min_gradients: a derivative is not predicted before this many of its values are.
        streamgp_options: arguments of every StreamGP.
        """
        self.min_points = min_points
        self.min_gradients = min_gradients
        self.streamgp_options = streamgp_options
        self.value = StreamGP(random_state=0, **streamgp_options)
        self.derivative = {}        # parameter index -> StreamGP
        self._seen = set()

    def learn(self, x, value):
        key = x.tobytes()
        if key not in self._seen:   # a point stored twice gives a singular fit
            self._seen.add(key)
            self.value.update(x, value)

    def predict(self, x):
        if self.value.n < self.min_points:
            return 0.0, np.inf
        mean, sigma = self.value.predict(x)
        return mean[0, 0], sigma[0, 0]

    def learn_gradient(self, x, dims, gradient, sigma):
        # sigma, the noise of the measured derivatives, is not used here.
        for j, g in zip(dims, gradient):
            if j not in self.derivative:
                self.derivative[j] = StreamGP(random_state=1 + j, **self.streamgp_options)
            self.derivative[j].update(x, g)

    def predict_gradient(self, x, dims):
        mean = np.zeros(len(dims))
        sigma = np.full(len(dims), np.inf)
        for i, j in enumerate(dims):
            learner = self.derivative.get(j)
            if learner is not None and learner.n >= self.min_gradients:
                m, s = learner.predict(x)
                mean[i], sigma[i] = m[0, 0], s[0, 0]
        return mean, sigma
