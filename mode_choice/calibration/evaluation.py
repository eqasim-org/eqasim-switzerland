"""Fit ASCs using exact expected shares or reproducible sampled shares."""
import logging
from time import perf_counter
import numpy as np
from mode_choice.defaults import (MODES, CALIBRATION_GLOBAL_MAX_EVALUATIONS,
                                 CALIBRATION_CANTON_MAX_EVALUATIONS,
                                 CALIBRATION_GLOBAL_REFINEMENT_MAX_EVALUATIONS)
from mode_choice.calibration.optimizer import calibrate, share_vector

logger = logging.getLogger(__name__)


def expected_shares(context):
    method = context.config('mode_choice_calibration_share_method')
    if method not in ('expected', 'sampled'):
        raise ValueError('mode_choice_calibration_share_method must be expected or sampled')
    return method == 'expected'


def calibration_budget(context, phase):
    caps = {'global': CALIBRATION_GLOBAL_MAX_EVALUATIONS, 'canton': CALIBRATION_CANTON_MAX_EVALUATIONS,
            'global_refinement': CALIBRATION_GLOBAL_REFINEMENT_MAX_EVALUATIONS}
    cap = caps[phase]
    name = f'mode_choice_calibration_{phase}_max_evaluations'
    limit = context.config(name)
    if isinstance(limit, bool) or not isinstance(limit, (int, np.integer)) or not 1 <= limit <= cap:
        raise ValueError(f'{name} must be an integer between 1 and {cap}')
    # Retain the older shared option as an additional ceiling, never an override.
    shared = context.config('mode_choice_calibration_max_evaluations')
    if isinstance(shared, bool) or not isinstance(shared, (int, np.integer)) or shared < 1:
        raise ValueError('mode_choice_calibration_max_evaluations must be a positive integer')
    return min(int(limit), int(shared))


def calibration_tolerance(context, phase):
    """Maximum absolute mode-share error; the existing option controls global fits."""
    names = {'global': 'mode_choice_calibration_tolerance',
             'canton': 'mode_choice_calibration_canton_tolerance',
             'global_refinement': 'mode_choice_calibration_canton_tolerance'}
    name = names[phase]
    value = context.config(name)
    if (isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value) or not 0 < value < 1):
        raise ValueError(f'{name} must be finite and between zero and one')
    return float(value)


def calibrate_model(context, model, initial, targets, *, canton=None, phase=None):
    phase = phase or ('global' if canton is None else 'canton')
    canton_shares = []
    def evaluate(alphas):
        started = perf_counter()
        options = {'collect_canton_counts': True} if phase == 'global_refinement' else {}
        if expected_shares(context):
            trip_count = model.count_expected(alphas-initial, canton=canton, **options)
            choices = None
        else:
            choices = model.run(alphas-initial, canton=canton, **options)
            trip_count = choices.height
        if phase == 'global_refinement':
            canton_shares.append({name: share_vector(counts).tolist()
                                  for name, counts in model.last_canton_counts.items() if counts.sum()})
        counts = model.last_global_counts if canton is None else model.last_counts
        if counts is None:
            raise ValueError('Global calibration requires residence cantons to exclude French residents')
        if not counts.sum():
            population = 'Swiss-resident' if canton is None else f'{canton} resident'
            raise ValueError(f"No {population} trips longer than the minimum distance for ASC calibration")
        logger.info("Mode-share evaluation (%s) for %s: %d calibration trips, %d prepared trips in %.3fs",
                    'expected probabilities' if expected_shares(context) else 'sampled choices',
                    canton if canton is not None else 'Swiss residents', round(float(counts.sum())),
                    trip_count, perf_counter() - started)
        return share_vector(counts), choices

    try:
        result = calibrate(evaluate, initial, targets,
                           max_evaluations=calibration_budget(context, phase),
                           tolerance=calibration_tolerance(context, phase))
        if canton_shares:
            result.canton_shares = canton_shares[result.best_evaluation - 1]
        return result
    finally:
        model.clear_cache()


def result_report(result, targets):
    return {
        "converged": result.converged, "evaluations": len(result.history),
        "best_evaluation": result.best_evaluation,
        "target_shares": dict(zip(MODES, targets.tolist())),
        "final_shares": dict(zip(MODES, result.shares.tolist())),
        "history": result.history,
    }
