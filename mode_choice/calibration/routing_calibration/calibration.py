"""Alternate shared route preferences and mixed ASCs using one native state."""
from dataclasses import dataclass
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares

from mode_choice.defaults import ALPHA_KEYS, CANTON_ALPHA_KEYS, MODES
from mode_choice.calibration.mixed import calibrate_mixed
from mode_choice.calibration.network_calibration.rerouting.assignment import MemoryAssignmentFeedback
from mode_choice.calibration.network_calibration.rerouting.network import MemoryNetworkBuilder
from mode_choice.calibration.network_calibration.rerouting.utilities import MemoryUtilities
from mode_choice.calibration.routing_calibration.objective import RouteObjective
from mode_choice.calibration.routing_calibration.settings import PARAMETERS, Settings
from mode_choice.routing.native.route_choice import NativeRouteChoice

logger = logging.getLogger(__name__)


@dataclass
class RoutingWarmStart:
    feedback: object
    utilities: object
    builder: object
    manifest: object
    report: dict


def asc_offsets(model, original, calibrated):
    global_delta = [calibrated[ALPHA_KEYS[mode]] - original[ALPHA_KEYS[mode]] for mode in MODES]
    canton_delta = {name: [calibrated.get(CANTON_ALPHA_KEYS[mode], {}).get(name, 0.)
                           - original.get(CANTON_ALPHA_KEYS[mode], {}).get(name, 0.) for mode in MODES]
                    for name in model.cantons()}
    model.set_asc_offsets(global_delta, canton_deltas=canton_delta)


def update_weights(feedback, model):
    """Reuse exact whole-tour marginals; fixed fleet weights are never overwritten."""
    change, trips = 0., 0
    for i, (_, prepared) in enumerate(model.prepared_batches()):
        probability, _ = model.expectation_engine.evaluate(prepared, np.zeros(prepared.keys.height))
        car = probability[:, MODES.index('car')]
        if len(car) != len(feedback.indices[i]) or not np.isfinite(car).all() or (car < -1e-12).any() or (car > 1+1e-12).any():
            raise ValueError('Invalid tour-consistent car probabilities during routing calibration')
        updated = np.clip(car, 0., 1.)
        change += float(np.abs(feedback.weights[feedback.indices[i]] - updated).sum())
        trips += len(updated)
        feedback.weights[feedback.indices[i]] = updated
    return change / max(1, trips)


def variants(point, bounds):
    """Deterministic preference probes; all variants share the same hourly times."""
    step = np.array([.5, .5, 1., .5])
    probes = [point]
    for k in range(4):
        candidate = point.copy()
        candidate[k] = min(bounds[k, 1], point[k] + step[k])
        probes.append(candidate)
    faster = point.copy(); faster[0] = bounds[0, 0]
    probes.append(faster)
    return np.unique(np.asarray(probes), axis=0)


def prepare(context, model, original, calibrated, target_paths, manifest, network_settings):
    """Fit routing without personal offsets, and transfer the native owner onward."""
    settings = Settings.from_context(context)
    root = Path(context.path()) / 'routing_calibration'
    root.mkdir(parents=True, exist_ok=True)
    inputs = context.stage('mode_choice.calibration.network_calibration.rerouting.inputs')
    static = context.stage('mode_choice.calibration.routing_calibration.preprocessing')
    feedback = MemoryAssignmentFeedback(inputs, context.stage('mode_choice.routing.native.runtime'), root, context.config('threads'))
    started = perf_counter()
    speed = None
    try:
        with np.load(static['counts'], allow_pickle=False) as source:
            arrays = {name: source[name] for name in source.files}
        initial = np.array([float(feedback.settings['distance_utility']), 0., 0., 0.])
        bounds = settings.bounds(initial[0])
        if ((initial < bounds[:, 0]) | (initial > bounds[:, 1])).any():
            raise ValueError('Initial routingDistanceUtility lies outside the configured routing calibration bounds')
        choices = NativeRouteChoice(feedback.engine, np.load(static['features'], mmap_mode='r'), arrays['remap'],
                                    len(arrays['target']), initial, settings)
        utilities = MemoryUtilities(inputs)
        builder = MemoryNetworkBuilder(manifest, inputs, feedback, network_settings, root / 'static_network')
        update_weights(feedback, model)
        choices.set_weights(feedback.weights)
        choices.build(variants(initial, bounds))
        choices.assign(initial)
        utilities.refresh(model, feedback.engine, feedback.indices)
        from mode_choice.calibration.speed_calibration.settings import Settings as SpeedSettings
        from mode_choice.calibration.speed_calibration.model import SpeedCalibration
        speed_settings = SpeedSettings.from_context(context)
        if speed_settings.enabled:
            speed = SpeedCalibration(feedback.engine, inputs['graph'],
                context.stage('mode_choice.calibration.speed_calibration.preprocessing'),
                root / 'settings.txt', root / 'speed_calibration', speed_settings)
        history, share_evaluations, total_evaluations = [], 0, 0
        radius = settings.calibration_trust_radius
        stop = 'round_budget'
        last_coupled = None
        completed_passes = 0
        for iteration in range(settings.calibration_rounds):

            # Fit times on fixed paths, then validate with congestion and new probe paths.

            speed_result = speed.step(choices) if speed is not None else None
            objective = RouteObjective(choices, arrays, initial, settings)
            point = choices.theta.copy()
            baseline = objective.evaluate(point)[2]
            accepted = False
            for trial in range(3):
                lower = np.maximum(bounds[:, 0], point - radius * (bounds[:, 1] - bounds[:, 0]))
                upper = np.minimum(bounds[:, 1], point + radius * (bounds[:, 1] - bounds[:, 0]))
                candidate = solve_coefficients(objective, point, lower, upper, bounds, settings)
                proposed = objective.evaluate(candidate)[2]
                predicted = baseline['objective'] - proposed['objective']
                if predicted <= settings.calibration_tolerance * max(1e-12, baseline['objective']):
                    stop = 'small_predicted_improvement'
                    history.append({'round': iteration + 1, 'trial': trial + 1, 'accepted': False,
                                    'reason': stop, 'before': baseline, 'after_assignment': baseline,
                                    'predicted_improvement': predicted, 'trust_radius': radius})
                    break
                choices.checkpoint()
                choices.assign(candidate)
                validation = RouteObjective(choices, arrays, initial, settings)
                actual = validation.evaluate(candidate)[2]
                total_evaluations += validation.evaluations
                improvement = baseline['objective'] - actual['objective']
                ratio = improvement / predicted
                accepted = improvement > 0 and ratio > .05
                row = {'round': iteration + 1, 'trial': trial + 1, 'accepted': accepted,
                       'trust_radius': radius, 'predicted_improvement': predicted,
                       'actual_improvement': improvement, 'agreement_ratio': ratio,
                       'before': baseline, 'after_assignment': actual, **choices.statistics()}
                history.append(row)
                logger.info('Routing calibration round %d trial %d: accepted=%s, actual improvement %.6f, '
                            'agreement %.3f, GEH<5 %.2f%%', iteration + 1, trial + 1, accepted,
                            improvement, ratio, 100 * actual['geh_below_5_fraction'])
                if accepted:
                    radius = min(settings.calibration_trust_radius, radius * (1.5 if ratio > .75 else 1.))
                    break
                choices.restore()
                radius *= .5
                if radius < settings.calibration_min_trust_radius:
                    stop = 'minimum_trust_radius'
                    break
            total_evaluations += objective.evaluations
            choices.release_checkpoint()

            # Reconcile mode shares on the retained routes, retaining the latest ASCs.

            utilities.refresh(model, feedback.engine, feedback.indices)
            _, shares = calibrate_mixed(context, model, calibrated, target_paths,
                                         baseline_parameters=original, warm_start=True)
            share_evaluations += shares['evaluations']
            asc_offsets(model, original, calibrated)
            probability_change = update_weights(feedback, model)
            choices.set_weights(feedback.weights)
            choices.assign(choices.theta)
            utilities.refresh(model, feedback.engine, feedback.indices)
            coupled = RouteObjective(choices, arrays, initial, settings).evaluate(choices.theta)[2]
            total_evaluations += 1
            if history:
                history[-1].update(mixed=shares, after_mixed=coupled, mean_car_probability_change=probability_change,
                                   speed=speed_result)
            stable = (last_coupled is not None and abs(last_coupled - coupled['objective'])
                      <= settings.calibration_tolerance * max(1e-12, last_coupled))
            last_coupled = coupled['objective']
            settled = choices.statistics()['assignment_residual'] <= settings.calibration_assignment_tolerance
            speed_stable = (speed_result is None or not speed_result['accepted'] or
                speed_result['relative_mse_before'] - speed_result['relative_mse_after']
                <= settings.calibration_tolerance * max(1e-12, speed_result['relative_mse_before']))
            stop = ('stable_coupled_state' if stable and speed_stable and shares['converged'] and settled else 'pass_budget')
            completed_passes = iteration + 1
            if stop == 'stable_coupled_state':
                logger.info('Routing calibration stopped after %d/%d passes: count objective stable, '
                            'speed updates stable, mode shares converged and assignment settled', completed_passes, settings.calibration_rounds)
                break
            if iteration + 1 < settings.calibration_rounds:
                # Each requested shared pass keeps the latest coefficients and ASCs.
                radius = settings.calibration_trust_radius
                choices.build(choices.theta[None, :])
                # Compare the next proposal with a congestion-updated enriched pool.
                choices.assign(choices.theta)

        # Personal ASCs use one true CCH minimum-cost itinerary, without route draws.

        pool_statistics = choices.statistics()
        choices.finish(feedback.weights)
        utilities.refresh(model, feedback.engine, feedback.indices)
        state = builder.build(model)
        logger.info('Locked fitted routing costs; released alternative pool and switched to deterministic CCH paths')
        report = {'parameters': dict(zip(PARAMETERS, choices.theta.tolist())), 'initial_parameters': initial.tolist(),
                  'history': history, 'share_evaluations': share_evaluations,
                  'cached_route_evaluations': total_evaluations, 'stop_reason': stop,
                  'count_unit': 'vehicles/hour/lane', 'geh_unit': 'daily-average-hour vehicles, all lanes',
                  'sensitivity': 'analytic conditional route probabilities at frozen hourly times; validated by congestion assignment',
                  'global_optimality_certified': False, 'settings': vars(settings),
                  'coefficient_bounds': bounds.tolist(), 'passes': completed_passes,
                  'max_passes': settings.calibration_rounds,
                  'personal_asc_updates': 0, 'count_loss_function': 'mse',
                  'seconds': perf_counter() - started, 'final': coupled, **pool_statistics,
                  'personal_route_selection': 'deterministic CCH minimum generalized cost'}
        if speed is not None:
            import polars as pl
            speed.save(pl.read_parquet(Path(inputs['graph']) / 'links.parquet'))
            report['speed_calibration'] = str(speed.root / 'calibration.json')
        report['seconds'] = perf_counter() - started
        (root / 'calibration.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        return RoutingWarmStart(feedback, utilities, builder, state, report)
    except BaseException:
        feedback.close()
        raise
    finally:
        if speed is not None:
            speed.close()


def solve_coefficients(objective, point, lower, upper, bounds, settings):
    """Optimize only free coefficients, including a zero distance reference."""
    active = upper > lower
    fixed = point.copy()
    fixed[~active] = lower[~active]
    if not active.any():
        return fixed

    def expand(values):
        candidate = fixed.copy()
        candidate[active] = values
        return candidate

    start = np.clip(point[active], lower[active] + 1e-5 * (upper[active] - lower[active]),
                    upper[active] - 1e-5 * (upper[active] - lower[active]))
    result = least_squares(lambda values: objective.residual(expand(values)), start,
        jac=lambda values: objective.jacobian(expand(values))[:, active],
        bounds=(lower[active], upper[active]), max_nfev=settings.calibration_max_evaluations,
        x_scale=(bounds[:, 1] - bounds[:, 0])[active],
        # A constant residual from a fixed coefficient must not trigger early ftol termination.
        ftol=None, xtol=settings.calibration_tolerance * .1, gtol=1e-7)
    return expand(result.x)
