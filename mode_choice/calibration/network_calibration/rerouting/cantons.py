"""A single deterministic canton-ASC correction after a routing refresh."""
import numpy as np

from mode_choice.calibration.optimizer import share_vector, update_alphas


class CantonStep:
    """Apply one PT-relative log-ratio update, without fitting to convergence."""

    def __init__(self, names, targets, tolerance, bound):
        self.names, self.targets = tuple(names), targets
        self.tolerance, self.bound = tolerance, bound

    def apply(self, counts, alphas):
        updated = alphas.copy()
        changed, errors = [], []
        for index, name in enumerate(self.names):
            simulated = share_vector(counts[index])
            target = share_vector(self.targets[name])
            error = float(np.max(np.abs(simulated-target)))
            errors.append(error)
            if error > self.tolerance:
                updated[index] = np.clip(update_alphas(alphas[index], simulated, target, 0, 2),
                                         -self.bound, self.bound)
                changed.append(name)
        return updated, {'updates': 1, 'updated_cantons': changed,
                         'max_share_error_before': max(errors, default=0.),
                         'max_asc_change': float(np.max(np.abs(updated-alphas), initial=0.)),
                         'offsets': {name: values.tolist() for name, values in zip(self.names, updated)}}
