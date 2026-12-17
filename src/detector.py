"""Sensor fault detection: physics-based residuals + plausibility rules.

For each sensor we predict its expected value from OTHER signals (rpm, load) with a linear model fit on
healthy data, then flag samples where:
  range    - value outside physical limits (dropout / spikes)
  residual - |measured - predicted| exceeds k * sigma for a sustained window (drift)
  spike    - a single sample whose residual exceeds 8 sigma
  flatline - rolling std ~ 0 while the engine operating point is changing (stuck)
"""
import numpy as np

LIMITS = {"coolant_temp": (-40, 130), "oil_pressure": (50, 700), "boost_pressure": (80, 350)}


def features(d):
    return np.column_stack([np.ones_like(d["rpm"]), d["rpm"], d["load"], d["load"] ** 1.3])


class FaultDetector:
    def __init__(self, k=4.0, window=30):
        self.k, self.window, self.models, self.sigma = k, window, {}, {}

    def fit(self, healthy_runs, sensors):
        for s in sensors:
            X = np.vstack([features(d)[600:] for d in healthy_runs])   # skip warm-up
            y = np.concatenate([d[s][600:] for d in healthy_runs])
            w, *_ = np.linalg.lstsq(X, y, rcond=None)
            self.models[s] = w
            self.sigma[s] = np.std(y - X @ w)
        return self

    def detect(self, d, s):
        x = d[s]; n = len(x)
        lo, hi = LIMITS[s]
        rng_flag = (x < lo) | (x > hi)
        pred = features(d) @ self.models[s]
        res = x - pred
        # sustained residual (moving average) for drift; ignore warm-up for coolant
        ma = np.convolve(res, np.ones(self.window) / self.window, mode="same")
        res_flag = np.abs(ma) > self.k * self.sigma[s] / np.sqrt(self.window) * 3
        spike_flag = np.abs(res) > 8 * self.sigma[s]
        if s == "coolant_temp":
            res_flag[:900] = False
            spike_flag[:900] &= rng_flag[:900]
        # flatline: rolling std of sensor ~0 while rpm moves
        w = self.window
        pad = np.pad(x, (w // 2, w - w // 2 - 1), mode="edge")
        roll_std = np.array([pad[i:i + w].std() for i in range(n)])
        padr = np.pad(d["rpm"], (w // 2, w - w // 2 - 1), mode="edge")
        rpm_std = np.array([padr[i:i + w].std() for i in range(n)])
        flat_flag = (roll_std < 1e-6) & (rpm_std > 10)
        return rng_flag | res_flag | spike_flag | flat_flag
