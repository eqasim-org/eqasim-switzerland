"""Advance independent canton fits together in one streaming pass per round."""
import logging
from time import perf_counter

import polars as pl

from mode_choice.defaults import (MODES, CANTON_ALPHA_KEYS, CALIBRATION_REFERENCE_MODE,
                                 CALIBRATION_CANTON_CONVERGED_FRACTION)
from mode_choice.calibration.evaluation import calibration_budget, calibration_tolerance, result_report, expected_shares
from mode_choice.calibration.optimizer import CalibrationState, share_vector
from mode_choice.calibration.shares import load_canton_targets

logger = logging.getLogger(__name__)


def calibrate_cantons(context, model, parameters, target_path):

    # Check targets and initialize an independent optimizer for each residence canton.

    targets = load_canton_targets(target_path)
    cantons = model.cantons()
    if not cantons:
        raise ValueError('Cannot calibrate an empty population')
    missing = set(cantons) - set(targets)
    if missing:
        raise ValueError(f"Missing mode-share targets for residence cantons: {sorted(missing)}")
    budget = calibration_budget(context, 'canton')
    tolerance = calibration_tolerance(context, 'canton')
    states = {}
    for canton in cantons:
        initial = [parameters.get(CANTON_ALPHA_KEYS[mode], {}).get(canton, 0.0) for mode in MODES]
        try:
            states[canton] = CalibrationState(initial, targets[canton], budget, tolerance,
                                               label=f'ASC calibration for {canton}')
        except ValueError as exc:
            raise ValueError(f'Canton {canton}: {exc}') from exc

    # One model call evaluates all active cantons; converged cantons stop consuming work.

    rounds = []
    expected = expected_shares(context)
    try:
        for iteration in range(budget):
            active = {canton: state for canton, state in states.items() if not state.complete}
            if not active:
                break
            started = perf_counter()
            deltas = {canton: state.alphas-state.initial for canton, state in active.items()}
            if expected:
                trip_count = model.count_expected(canton_deltas=deltas)
                choices = None
            else:
                choices = model.run(canton_deltas=deltas)
                trip_count = choices.height
            errors = []
            for canton, state in active.items():
                counts = model.last_canton_counts.get(canton)
                if counts is None or not counts.sum():
                    raise ValueError(f'Canton {canton}: no trips longer than the minimum distance for ASC calibration')
                errors.append(state.observe(share_vector(counts), None if expected else model.last_canton_choices[canton], log=False))
            converged_fraction = sum(state.best.converged for state in states.values()) / len(states)
            rounds.append({'round': iteration + 1, 'active_cantons': list(active), 'max_share_error': max(errors),
                           'converged_fraction': converged_fraction})
            logger.info('Cantonal ASC calibration round %d/%d: %d active cantons, %d trips in %.3fs; '
                        'max share error %.6f; %.1f%% of cantons within tolerance',
                        iteration + 1, budget, len(active), trip_count, perf_counter() - started, max(errors),
                        100 * converged_fraction)
            del choices  # Best per-canton tables are retained by their optimizer states.
            if converged_fraction >= CALIBRATION_CANTON_CONVERGED_FRACTION:
                break

        # Keep each canton's best evaluated choices; no extra population replay is needed.

        reports, outputs = {}, []
        for canton, state in states.items():
            result = state.result()
            for mode, alpha in zip(MODES, result.alphas):
                if mode != CALIBRATION_REFERENCE_MODE:
                    parameters.setdefault(CANTON_ALPHA_KEYS[mode], {})[canton] = float(alpha)
            reports[canton] = result_report(result, targets[canton])
            if not expected:
                outputs.append(result.choices)
        return None if expected else pl.concat(outputs).sort('trip_id'), {
            'converged': converged_fraction >= CALIBRATION_CANTON_CONVERGED_FRACTION,
            'converged_fraction': converged_fraction,
            'required_converged_fraction': CALIBRATION_CANTON_CONVERGED_FRACTION,
            'evaluations': len(rounds),
            'cantonal_rounds': len(rounds),
            'canton_evaluations': sum(report['evaluations'] for report in reports.values()),
            'round_history': rounds,
            'cantons': reports,
            'skipped_target_cantons': sorted(set(targets) - set(reports)),
        }
    finally:

        # Release prepared population arrays after the entire cantonal phase.

        model.clear_cache()
        model.last_canton_choices.clear()
