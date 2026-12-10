"""Reuse compact utility batches and one topology cache across calibration runs."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from dmc.parameters import Parameters

from mode_choice.defaults import (
    ALPHA_KEYS, MODES, CALIBRATION_REFERENCE_MODE,
    CALIBRATION_LEVELS,
)
from mode_choice.calibration.evaluation import calibrate_model, result_report, calibration_budget, calibration_tolerance, expected_shares
from mode_choice.calibration.shares import load_targets
from mode_choice.calibration.cantons import calibrate_cantons
from mode_choice.calibration.mixed import calibrate_mixed


def calibration_level(context):
    level = context.config("mode_choice_calibration_level")
    if level not in CALIBRATION_LEVELS:
        raise ValueError(f"mode_choice_calibration_level must be one of {CALIBRATION_LEVELS}")
    return level


def run(context, model, parameters):
    level = calibration_level(context)
    target_paths = context.stage("data.microcensus.shares")
    calibrated = deepcopy(parameters)
    if level == "global":
        targets = load_targets(target_paths[0])
        initial = np.array([parameters[ALPHA_KEYS[mode]] for mode in MODES], dtype=float)
        result = calibrate_model(context, model, initial, targets)
        calibrated.update({ALPHA_KEYS[mode]: float(alpha) for mode, alpha in zip(MODES, result.alphas)})
        choices, report = result.choices, result_report(result, targets)
    elif level == "canton":
        choices, report = calibrate_cantons(context, model, calibrated, target_paths[1])
    elif level == 'mixed':
        choices, report = calibrate_mixed(context, model, calibrated, target_paths)
    else:
        choices, report = calibrate_network(context, model, parameters, calibrated, target_paths)
    if expected_shares(context):
        report['share_basis'] = 'exact tour probabilities'
        if level != 'network':
            from mode_choice.defaults import CANTON_ALPHA_KEYS
            delta = [calibrated[ALPHA_KEYS[mode]]-parameters[ALPHA_KEYS[mode]] for mode in MODES]
            canton_deltas = {name: [calibrated.get(CANTON_ALPHA_KEYS[mode], {}).get(name, 0.)
                -parameters.get(CANTON_ALPHA_KEYS[mode], {}).get(name, 0.) for mode in MODES] for name in model.cantons()}
            choices = model.run(delta, canton_deltas=canton_deltas)
            report['final_sampling_evaluations'] = 1
            report['calibration_evaluations'] = report['evaluations']
            report['evaluations'] += 1
            report['realized_canton_shares'] = {name: (counts/counts.sum()).tolist()
                for name, counts in model.last_canton_counts.items() if counts.sum()}
    report.update({
        "level": level, "reference_mode": CALIBRATION_REFERENCE_MODE,
        "tolerance": calibration_tolerance(context, 'global'),
        "canton_tolerance": calibration_tolerance(context, 'canton'),
        "evaluation_limits": {
            'global': calibration_budget(context, 'global') if level in ('global', 'mixed', 'network') else 0,
            'cantonal': calibration_budget(context, 'canton') if level in ('canton', 'mixed', 'network') else 0,
        },
    })
    if level in ('mixed', 'network'):
        report['evaluation_limits']['global_refinement'] = calibration_budget(context, 'global_refinement')
    if level == 'network':
        report['evaluation_limits']['network'] = context.config('mode_choice_network_max_evaluations')
    directory = Path(context.path())
    # Final artifacts only: no per-iteration disk cache or modification of fits.
    Parameters(calibrated).to_yaml(directory / "calibrated_parameters.yml", sort_keys=True)
    (directory / "calibration.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return choices


def calibrate_network(context, model, original, calibrated, target_paths):

    # Complete mixed calibration before changing any personal constants.

    from mode_choice.defaults import CANTON_ALPHA_KEYS
    from mode_choice.calibration.network_calibration.calibration import run as run_network

    choices, mixed_report = calibrate_mixed(context, model, calibrated, target_paths)
    mixed_report['share_basis'] = 'exact tour probabilities' if expected_shares(context) else 'sampled choices'
    mixed_report['final_sampling_evaluations'] = 0
    del choices
    global_delta = [calibrated[ALPHA_KEYS[mode]] - original[ALPHA_KEYS[mode]] for mode in MODES]
    canton_deltas = {
        canton: [calibrated.get(CANTON_ALPHA_KEYS[mode], {}).get(canton, 0.)
                 - original.get(CANTON_ALPHA_KEYS[mode], {}).get(canton, 0.) for mode in MODES]
        for canton in model.cantons()
    }

    # Rebase once to the calibrated share model; subsequent updates are personal.

    try:
        model.set_asc_offsets(global_delta, canton_deltas=canton_deltas)
        warm_start = None
        if context.config('mode_choice_routing_calibration_enabled'):
            from mode_choice.calibration.routing_calibration.calibration import prepare
            from mode_choice.calibration.network_calibration.settings import Settings as NetworkSettings
            warm_start = prepare(context, model, original, calibrated, target_paths,
                context.stage('mode_choice.calibration.network_calibration.preprocessing'), NetworkSettings.from_context(context))
        try:
            choices, network_report = (run_network(context, model) if warm_start is None else
                                       run_network(context, model, routing=warm_start))
        finally:
            if warm_start is not None:
                warm_start.feedback.close()
        for canton, values in network_report.get("canton_asc_adjustments", {}).items():
            for mode, adjustment in zip(MODES, values):
                key = CANTON_ALPHA_KEYS[mode]
                calibrated.setdefault(key, {})[canton] = calibrated.get(key, {}).get(canton, 0.) + adjustment
    finally:
        model.set_asc_offsets()
    routing_report = warm_start.report if warm_start is not None else None
    return choices, {
        'converged': network_report['converged'],
        'evaluations': mixed_report['evaluations'] + network_report['evaluations']
                       + (routing_report['share_evaluations'] if routing_report else 0),
        'mixed': mixed_report, 'network': network_report,
        **({'routing': routing_report} if routing_report else {}),
    }
