"""Shared weighted squared count errors in vehicles/hour/lane."""
import numpy as np


class WeightedMSE:
    """Use exact reliability weights and one fixed RMS-target normalization.

    The scalar normalization preserves the minimizer and relative station
    weights of raw weighted MSE. It does not change with simulated traffic.
    """

    def __init__(self, targets, weights):
        self.targets = np.asarray(targets, dtype=float)
        reliability = np.asarray(weights, dtype=float)
        if (self.targets.ndim != 1 or reliability.shape != self.targets.shape
                or not np.isfinite(self.targets).all() or not np.isfinite(reliability).all()
                or (self.targets < 0).any() or (reliability < 0).any() or not (reliability > 0).any()):
            raise ValueError('Weighted MSE requires nonnegative finite targets and positive reliability weights')
        self.weights = reliability / reliability.sum()
        self.scale = max(1., float(np.sqrt(self.weights @ self.targets**2)))
        self.residual_scale = np.sqrt(self.weights) / self.scale

    def residual(self, simulated):
        return self.residual_scale * (np.asarray(simulated) - self.targets)

    def evaluate(self, simulated):
        difference = np.asarray(simulated) - self.targets
        value = float(self.weights @ difference**2)
        gradient = 2. * self.weights * difference / self.scale**2
        return value / self.scale**2, gradient, value


def hourly_geh(daily, target_daily):
    """Keep the existing all-lanes, daily-average-hour GEH diagnostic."""
    simulated, target = np.asarray(daily) / 24., np.asarray(target_daily) / 24.
    denominator = simulated + target
    squared = np.divide(2. * (simulated - target)**2, denominator,
                        out=np.zeros_like(simulated), where=denominator > 0)
    return np.sqrt(squared)
