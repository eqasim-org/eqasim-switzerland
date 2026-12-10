"""Differentiable count losses and jointly enforced cantonal share bands."""
import numpy as np
from mode_choice.defaults import MODES
from mode_choice.calibration.count_loss import WeightedMSE, hourly_geh


class CountObjective:
    """Convex count loss in daily flows; nonlinear ASC mapping is separate.

    Counts retain the existing mean-hour, all-lanes GEH convention. Each
    physical passage contributes, including repeated stations on a person's day.
    Vehicle counts and fixed-fleet PCU capacity loads remain separate.
    """

    def __init__(self, network, settings):
        self.settings = settings
        self.target = network['target_daily'].to_numpy()
        self.divisor = network['flow_divisor'].to_numpy()
        reliability = network['weight'].to_numpy()
        if not np.any(reliability > 0):
            raise ValueError('Expected calibration needs positive-weight counts')
        self.weights = reliability / reliability.sum()
        self.counted = reliability > 0
        self.target = np.where(self.counted, self.target, 0.)
        # Uncounted capacity links may have no usable lane count.
        self.valid_divisor = np.where(self.counted, self.divisor, 1.)
        self.mse = WeightedMSE(self.target / self.valid_divisor, reliability)
        self.background = network['background_daily'].to_numpy()
        self.background_pcu = network['background_pcu_daily'].to_numpy()
        self.capacity = network['capacity_daily'].to_numpy()
        self.capacity_valid = np.isfinite(self.capacity) & (self.capacity > 0)

    def count(self, daily):
        if self.settings.count_loss == 'mse':
            value, gradient, _ = self.mse.evaluate(np.asarray(daily) / self.valid_divisor)
            return value, gradient / self.valid_divisor, hourly_geh(daily, self.target)
        simulated, target = np.asarray(daily)/24, self.target/24
        denominator = simulated+target
        difference = simulated-target
        geh2 = np.divide(2*difference**2, denominator, out=np.zeros_like(simulated), where=denominator > 0)
        slope = np.divide(2*difference*(simulated+3*target), denominator**2,
                          out=np.full_like(simulated, 2.), where=denominator > 0)
        normalized = geh2 / self.settings.geh_threshold**2
        excess = np.maximum(normalized-1, 0)
        loss = float(self.weights @ (normalized+self.settings.expected_hinge_weight*excess**2))
        gradient = self.weights*(1+2*self.settings.expected_hinge_weight*excess)*slope/(24*self.settings.geh_threshold**2)
        return loss, gradient, np.sqrt(geh2)

    def evaluate(self, cars):
        count, gradient, geh = self.count(cars+self.background)
        pcu = cars+self.background_pcu
        excess = np.zeros_like(pcu)
        excess[self.capacity_valid] = np.maximum(pcu[self.capacity_valid]/self.capacity[self.capacity_valid]-1, 0)
        capacity_loss = float(np.dot(excess, excess)/max(1, self.capacity_valid.sum()))
        gradient[self.capacity_valid] += (2*self.settings.capacity_penalty*excess[self.capacity_valid]
                                         / (self.capacity[self.capacity_valid]*max(1, self.capacity_valid.sum())))
        ratio = np.divide(pcu, self.capacity, out=np.zeros_like(pcu), where=self.capacity_valid)
        report = {'count_loss': count, 'capacity_loss': capacity_loss,
                  'count_loss_function': self.settings.count_loss,
                  'weighted_mse_vphpl': (count*self.mse.scale**2 if self.settings.count_loss == 'mse' else
                                         self.mse.evaluate((cars+self.background)/self.valid_divisor)[2]),
                  'count_normalization_vphpl': self.mse.scale,
                  'geh_below_threshold_fraction': float(np.mean(geh[self.counted] < self.settings.geh_threshold)),
                  'maximum_capacity_ratio': float(np.max(ratio, initial=0.)),
                  'relative_flow_error': float(np.sum(self.weights*np.abs((cars+self.background-self.target)/self.valid_divisor))
                                              / max(float(np.sum(self.weights*self.target/self.valid_divisor)), self.settings.epsilon)),
                  'loss': count+self.settings.capacity_penalty*capacity_loss}
        return count+self.settings.capacity_penalty*capacity_loss, gradient, report

    def envelope(self, maximum):
        """Independent per-link bound: optimistic because routes share people."""
        closest = np.clip(self.target, self.background, np.asarray(maximum))
        loss, _, geh = self.count(closest)
        return {'independent_link_lower_bound': loss,
                'maximum_geh_fraction_from_link_envelopes': float(np.mean(geh[self.counted] < self.settings.geh_threshold)),
                'links_outside_geh_envelope': int(np.sum(geh[self.counted] >= self.settings.geh_threshold))}


class ShareConstraints:
    """Smooth exterior penalties with retained directional weights for share bands."""

    def __init__(self, names, targets, tolerance, penalty, target_weight=0.):
        self.names = tuple(names)
        self.targets = np.asarray([targets[name] for name in self.names], dtype=float).reshape(-1, len(MODES))
        if (not np.isfinite(self.targets).all() or np.any(self.targets<0)
                or (len(self.targets) and not np.allclose(self.targets.sum(axis=1),1.))):
            raise ValueError('Cantonal targets must contain finite normalized mode shares')
        self.tolerance, self.penalty = tolerance, penalty
        self.target_weight = target_weight
        self.positive = np.zeros_like(self.targets)
        self.negative = np.zeros_like(self.targets)

    def target_objective(self, counts):
        """Equal-canton squared excess beyond tolerance; zero inside the band."""
        if not len(self.names) or self.target_weight == 0:
            return 0., np.zeros_like(counts, dtype=float)
        totals = counts.sum(axis=1, keepdims=True)
        if np.any(totals <= 0):
            raise ValueError('Cantonal objectives require eligible trips in every target canton')
        error = counts / totals - self.targets
        excess = np.sign(error) * np.maximum(np.abs(error) - self.tolerance, 0.)
        scale = self.target_weight / (error.size * self.tolerance**2)
        raw = scale * excess
        gradient = (raw - (raw * counts).sum(axis=1, keepdims=True) / totals) / totals
        return .5 * scale * float(np.sum(excess**2)), gradient

    def snapshot(self):
        """Keep small directional weight arrays across routing changes."""
        return {'names': self.names, 'targets': self.targets.copy(), 'tolerance': self.tolerance,
                'target_weight': self.target_weight, 'penalty': self.penalty,
                'positive': self.positive.copy(), 'negative': self.negative.copy()}

    def restore(self, state):
        """Reject a warm start whose canton order, targets or objective changed."""
        if (tuple(state['names']) != self.names or not np.array_equal(state['targets'], self.targets)
                or state['tolerance'] != self.tolerance or state['target_weight'] != self.target_weight):
            raise ValueError('Cantonal constraint warm start has different targets or ordering')
        for name in ('positive', 'negative'):
            values = np.asarray(state[name], dtype=float)
            if values.shape != self.targets.shape or not np.isfinite(values).all() or (values < 0).any():
                raise ValueError('Invalid cantonal constraint multipliers')
            setattr(self, name, values.copy())
        penalty = float(state['penalty'])
        if not np.isfinite(penalty) or penalty <= 0:
            raise ValueError('Invalid cantonal constraint penalty')
        self.penalty = penalty

    def evaluate(self, counts):
        if not len(self.names):
            return 0., np.zeros_like(counts), 0., 0.
        totals = counts.sum(axis=1, keepdims=True)
        if np.any(totals <= 0):
            raise ValueError('Cantonal constraints require eligible trips in every target canton')
        error = counts/totals-self.targets
        plus = np.maximum(0, error-self.tolerance)
        minus = np.maximum(0, -error-self.tolerance)
        positive_weight = self.penalty+self.positive/self.tolerance
        negative_weight = self.penalty+self.negative/self.tolerance
        loss = .5*float(np.sum(positive_weight*plus**2+negative_weight*minus**2))
        # Totals are constant on the probability simplex; centering also makes
        # this the exact derivative if arbitrary count vectors are supplied.
        raw = positive_weight*plus-negative_weight*minus
        gradient = (raw-(raw*counts).sum(axis=1, keepdims=True)/totals)/totals
        return loss, gradient, float(np.max(np.abs(error))), float(np.maximum(np.abs(error)-self.tolerance, 0).max())

    def update(self, counts):
        if len(self.names):
            error = counts/counts.sum(axis=1, keepdims=True)-self.targets
            self.positive = np.maximum(0, self.positive+self.penalty*(error-self.tolerance))
            self.negative = np.maximum(0, self.negative+self.penalty*(-error-self.tolerance))
