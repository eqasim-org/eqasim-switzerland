"""Periodic cantonal share corrections while personal network ASCs stay active."""
import numpy as np

import logging
from time import perf_counter

from mode_choice.calibration.optimizer import CalibrationState, share_vector
from mode_choice.defaults import MODES


logger = logging.getLogger(__name__)


class CantonCorrection:
    """Keep small canton/mode vectors; reuse counts from the network evaluation."""

    def __init__(self, targets=None):
        self.targets = targets or {}
        self.offsets = {name: np.zeros(len(MODES)) for name in self.targets}
        self.history = []

    def error(self, counts):
        if not self.targets:
            return 0.
        missing = set(counts) - set(self.targets)
        if missing:
            raise ValueError(f'Missing cantonal mode-share targets: {sorted(missing)}')
        return max((float(np.max(np.abs(share_vector(counts[name]) - self.targets[name])))
                    for name in self.targets if name in counts and counts[name].sum()), default=0.)

    def snapshot(self):
        return {name: values.copy() for name, values in self.offsets.items()}

    def fit(self, model, adjustments, evaluation, settings):
        """Fit additive canton constants with personal car corrections held fixed."""
        started = perf_counter()
        states = {name: CalibrationState(self.offsets[name], target,
                    settings.canton_max_evaluations, settings.canton_tolerance,
                    label=f'Network cantonal correction for {name}')
                  for name, target in self.targets.items()}
        rounds = 0
        for iteration in range(settings.canton_max_evaluations):
            active = {name: state for name, state in states.items() if not state.complete}
            if not active:
                break
            values = {name: state.alphas for name, state in active.items()}
            choices = model.run(batch_adjustments=adjustments, canton_deltas=values)
            errors = [state.observe(share_vector(model.last_canton_counts[name]), None, log=False)
                      for name, state in active.items()]
            del choices
            rounds += 1
            logger.info('Network cantonal correction after %d, round %d/%d: %d active cantons; '
                        'maximum share error %.6f', evaluation, iteration + 1,
                        settings.canton_max_evaluations, len(active), max(errors))
        results = {name: state.result() for name, state in states.items()}
        self.offsets = {name: result.alphas.copy() for name, result in results.items()}
        self.history.append({'after_network_evaluation': evaluation, 'evaluations': rounds,
                             'seconds': perf_counter() - started,
                             'converged': all(result.converged for result in results.values()),
                             'max_share_error': max(float(np.max(np.abs(result.shares - self.targets[name])))
                                                    for name, result in results.items()),
                             'offsets': {name: values.tolist() for name, values in self.offsets.items()}})
