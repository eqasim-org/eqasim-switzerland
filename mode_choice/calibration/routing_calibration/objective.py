"""Analytic cached-route sensitivities for bounded, regularized least squares."""
import logging

import numpy as np
from mode_choice.calibration.count_loss import WeightedMSE, hourly_geh

logger = logging.getLogger(__name__)


class RouteObjective:
    """Keep per-link errors; never let opposite signed errors cancel in group totals."""

    def __init__(self, choices, arrays, prior, settings):
        self.choices, self.prior = choices, np.asarray(prior, dtype=float)
        self.target, self.divisor = arrays['target'], arrays['divisor']
        self.mse = WeightedMSE(self.target, arrays['weight'])
        self.scale = self.mse.residual_scale
        bounds = settings.bounds(self.prior[0])
        widths = np.diff(bounds, axis=1).ravel()
        self.prior_scale = np.sqrt(settings.calibration_prior) / np.where(widths > 0, widths, 1.)
        self.last_point, self.last_values = None, None
        self.evaluations = 0

    def evaluate(self, point):
        if self.last_point is None or not np.array_equal(point, self.last_point):
            flows, derivative = self.choices.evaluate(point)
            simulated = flows / self.divisor
            residual = np.r_[self.scale * (simulated - self.target), self.prior_scale * (point - self.prior)]
            jacobian = np.vstack((derivative * (self.scale / self.divisor)[:, None], np.diag(self.prior_scale)))
            geh = hourly_geh(flows, self.target * self.divisor)
            diagnostics = {'objective': float(residual @ residual),
                           'weighted_mse_vphpl': self.mse.evaluate(simulated)[2],
                           'count_normalization_vphpl': self.mse.scale,
                           'geh_below_5_fraction': float(np.mean(geh < 5)),
                           'parameters': np.asarray(point).tolist()}
            self.last_point = np.asarray(point).copy()
            self.last_values = residual, jacobian, diagnostics
            self.evaluations += 1
            logger.info('Route preference evaluation %d: loss %.6f, mean-hour GEH<5 %.2f%%, parameters %s',
                        self.evaluations, diagnostics['objective'], 100 * diagnostics['geh_below_5_fraction'],
                        diagnostics['parameters'])
        return self.last_values

    def residual(self, point):
        return self.evaluate(point)[0]

    def jacobian(self, point):
        return self.evaluate(point)[1]
