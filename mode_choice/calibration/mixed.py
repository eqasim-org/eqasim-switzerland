"""Fit national ASCs, canton additions, then briefly refine national shares."""
import logging
from copy import deepcopy

import numpy as np

from mode_choice.defaults import (MODES, ALPHA_KEYS, CANTON_ALPHA_KEYS,
                                 CALIBRATION_CANTON_CONVERGED_FRACTION)
from mode_choice.calibration.cantons import calibrate_cantons
from mode_choice.calibration.evaluation import calibrate_model, result_report, calibration_tolerance
from mode_choice.calibration.shares import load_targets

logger = logging.getLogger(__name__)


def calibrate_mixed(context, model, parameters, target_paths, *, baseline_parameters=None, warm_start=False):

    # Cancel fitted canton effects already included in the immutable batch files.

    cantons = model.cantons()
    baseline = deepcopy(parameters if baseline_parameters is None else baseline_parameters)
    initial_cantons = {key: dict(parameters.get(key, {})) for key in CANTON_ALPHA_KEYS.values()}
    base_global = np.array([baseline[ALPHA_KEYS[mode]] for mode in MODES], dtype=float)
    canton_deltas = {
        canton: [-baseline.get(CANTON_ALPHA_KEYS[mode], {}).get(canton, 0.0) for mode in MODES]
        for canton in cantons
    }
    initial = np.array([parameters[ALPHA_KEYS[mode]] for mode in MODES], dtype=float)
    targets = load_targets(target_paths[0])

    try:

        # Fit national constants with every canton-specific ASC set to zero.

        logger.info("Mixed ASC calibration: fitting global constants with zero canton ASCs")
        model.set_asc_offsets(initial - base_global, canton_deltas=canton_deltas)
        result = calibrate_model(context, model, initial, targets)
        global_report = result_report(result, targets)
        parameters.update({ALPHA_KEYS[mode]: float(alpha) for mode, alpha in zip(MODES, result.alphas)})
        for key in CANTON_ALPHA_KEYS.values():
            parameters[key] = (dict(initial_cantons[key]) if warm_start else
                               dict.fromkeys(set(parameters.get(key, {})) | set(cantons), 0.0))

        # Hold national constants fixed and calibrate each canton's additions.

        logger.info("Mixed ASC calibration: fitting canton additions to the calibrated global constants")
        starting_cantons = {canton: [parameters[CANTON_ALPHA_KEYS[mode]].get(canton, 0.) + canton_deltas[canton][i]
                            for i, mode in enumerate(MODES)] for canton in cantons}
        model.set_asc_offsets(result.alphas - base_global, canton_deltas=starting_cantons)
        del result  # The national choices are superseded; retain only their diagnostics.
        choices, report = calibrate_cantons(context, model, parameters, target_paths[1])

        # Check national shares again with the fitted canton additions held fixed.

        del choices
        fitted_global = np.array([parameters[ALPHA_KEYS[mode]] for mode in MODES], dtype=float)
        fitted_cantons = {
            canton: [parameters[CANTON_ALPHA_KEYS[mode]].get(canton, 0.) + canton_deltas[canton][i]
                     for i, mode in enumerate(MODES)] for canton in cantons
        }
        model.set_asc_offsets(fitted_global - base_global, canton_deltas=fitted_cantons)
        logger.info('Mixed ASC calibration: refining Swiss national shares with fixed canton additions')
        result = calibrate_model(context, model, fitted_global, targets, phase='global_refinement')
        parameters.update({ALPHA_KEYS[mode]: float(alpha) for mode, alpha in zip(MODES, result.alphas)})
        report['global_refinement'] = result_report(result, targets)
        report['global_refinement']['tolerance'] = calibration_tolerance(context, 'global_refinement')
        report['cantonal_converged'] = report['converged']
        report['final_cantons'] = final_canton_reports(result.canton_shares, report['cantons'],
                                                      calibration_tolerance(context, 'canton'))
        final_fraction = sum(value['converged'] for value in report['final_cantons'].values()) / len(cantons)
        report['final_canton_converged_fraction'] = final_fraction
        report['global'] = global_report
        report['converged'] = result.converged and final_fraction >= CALIBRATION_CANTON_CONVERGED_FRACTION
        report['evaluations'] += global_report['evaluations'] + len(result.history)
        logger.info('Mixed ASC calibration finished: national share error %.6f; %.1f%% of final cantons '
                    'within tolerance; converged=%s', float(np.max(np.abs(result.shares - targets))),
                    100 * final_fraction, report['converged'])
        return result.choices, report
    finally:

        # Release phase-specific arrays and leave the reusable model unchanged.

        model.set_asc_offsets()


def final_canton_reports(shares, reports, tolerance):
    """Check cantonal drift in the retained global evaluation, without a replay."""
    if shares is None or set(shares) != set(reports):
        raise ValueError('Final global calibration requires shares for every residence canton')
    result = {}
    for name, values in shares.items():
        targets = reports[name]['target_shares']
        error = float(np.max(np.abs(np.asarray(values) - [targets[mode] for mode in MODES])))
        result[name] = {'target_shares': targets, 'final_shares': dict(zip(MODES, values)),
                        'max_share_error': error, 'converged': error <= tolerance}
    return result
