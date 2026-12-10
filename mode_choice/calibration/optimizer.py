"""Damped, PT-relative log-ratio ASC updates from the original Kai optimizer."""
from dataclasses import dataclass
import logging

import numpy as np

from mode_choice.defaults import (
    MODES, CALIBRATION_DEFAULTS, CALIBRATION_REFERENCE_INDEX, CALIBRATION_SHARE_FLOOR,
    CALIBRATION_MAX_INERTIA,
)

logger = logging.getLogger(__name__)


def share_vector(shares):
    values = np.asarray(shares, dtype=float)
    if values.shape != (len(MODES),) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Mode shares must contain five finite, nonnegative values")
    total = values.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Mode shares must have a positive total")
    return values / total


def update_alphas(alphas, simulated, targets, iteration, max_evaluations):
    """Keep PT fixed; floor zero shares so all updates remain finite.

    alpha_m += (1 - beta) * [log(target_m / simulated_m)
                            - log(target_pt / simulated_pt)]
    For N evaluations there are at most N - 1 updates. Their zero-based indices
    run from 0 to N - 2; beta increases linearly from 0 to 0.5. A single allowed
    update takes the full correction.
    """
    simulated, targets = share_vector(simulated), share_vector(targets)
    correction = np.log(np.maximum(targets, CALIBRATION_SHARE_FLOOR)) - np.log(
        np.maximum(simulated, CALIBRATION_SHARE_FLOOR))
    correction -= correction[CALIBRATION_REFERENCE_INDEX]
    progress = np.clip(iteration / max(max_evaluations - 2, 1), 0., 1.)
    inertia = CALIBRATION_MAX_INERTIA * progress
    return np.asarray(alphas, dtype=float) + (1 - inertia) * correction


@dataclass
class CalibrationResult:
    alphas: np.ndarray
    shares: np.ndarray
    choices: object
    converged: bool
    history: list
    best_evaluation: int
    canton_shares: dict | None = None


class CalibrationState:
    """One independent ASC fit, advanced by externally coordinated evaluations."""

    def __init__(self, initial_alphas, targets, max_evaluations, tolerance, *, label="ASC calibration"):
        if isinstance(max_evaluations, bool) or not isinstance(max_evaluations, (int, np.integer)) or max_evaluations <= 0:
            raise ValueError("Calibration max_evaluations must be a positive integer")
        if isinstance(tolerance, bool) or not np.isfinite(tolerance) or not 0 < tolerance < 1:
            raise ValueError("Calibration tolerance must be finite and between zero and one")
        self.targets = share_vector(targets)
        if self.targets[CALIBRATION_REFERENCE_INDEX] <= 0:
            raise ValueError("Calibration requires a positive PT target share")
        self.initial = np.asarray(initial_alphas, dtype=float).copy()
        if self.initial.shape != self.targets.shape or not np.isfinite(self.initial).all():
            raise ValueError("Initial alphas must contain five finite values")
        self.alphas = self.initial.copy()
        self.max_evaluations, self.tolerance, self.label = int(max_evaluations), tolerance, label
        self.history, self.best, self.best_error = [], None, float("inf")
        self.complete = False

    def observe(self, shares, choices, *, log=True):
        if self.complete:
            raise ValueError("Cannot evaluate a completed calibration")
        shares = share_vector(shares)
        error = float(np.max(np.abs(shares - self.targets)))
        evaluation = len(self.history) + 1
        self.history.append({"evaluation": evaluation, "max_share_error": error,
                             "alphas": dict(zip(MODES, self.alphas.tolist())),
                             "shares": dict(zip(MODES, shares.tolist()))})
        if log:
            logger.info("%s %d/%d: max share error %.6f; shares %s", self.label,
                        evaluation, self.max_evaluations, error, self.history[-1]["shares"])
        if error < self.best_error:
            self.best_error = error
            self.best = CalibrationResult(self.alphas.copy(), shares.copy(), choices,
                                          error <= self.tolerance, self.history, evaluation)
        self.complete = error <= self.tolerance or evaluation >= self.max_evaluations
        if not self.complete:
            self.alphas = update_alphas(self.alphas, shares, self.targets,
                                        evaluation - 1, self.max_evaluations)
        return error

    def result(self):
        if self.best is None:
            raise ValueError("Calibration has not been evaluated")
        if not self.best.converged:
            logger.warning("%s did not reach tolerance %.6f after %d evaluations; "
                           "using evaluated state %d with max share error %.6f. "
                           "Check sample size, mode availability and target compatibility.",
                           self.label, self.tolerance, len(self.history), self.best.best_evaluation, self.best_error)
        return self.best


def calibrate(evaluate, initial_alphas, targets, *,
              max_evaluations=CALIBRATION_DEFAULTS["mode_choice_calibration_max_evaluations"],
              tolerance=CALIBRATION_DEFAULTS["mode_choice_calibration_tolerance"]):
    """Evaluate the same independent fit used by coordinated canton rounds."""
    state = CalibrationState(initial_alphas, targets, max_evaluations, tolerance)
    while not state.complete:
        shares, choices = evaluate(state.alphas.copy())
        state.observe(shares, choices)
    return state.result()
