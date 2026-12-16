"""Reuse fitted mode-choice speeds/preferences and MATSim road-class capacities."""

import hashlib
import json
import math
from pathlib import Path

from mode_choice.defaults import CALIBRATION_DEFAULTS, ROUTING_DEFAULTS
from mode_choice.calibration.routing_calibration.settings import Settings as RoutingSettings
from mode_choice.calibration.speed_calibration.settings import Settings as SpeedSettings
from mode_choice.routing.native.settings import DEFAULTS
from scripts.monitoring import monitored
from sumo import default
from sumo.functions.macro_scenario import calibration
from sumo.functions.scenario import modes
from sumo.functions.source import source_digest


def configure(context):
    context.stage('sumo.macro_scenario.assignment_network')
    enabled = context.config(
        'use_mode_choice_calibrated_routing_parameters',
        default.use_mode_choice_calibrated_routing_parameters,
    )
    if not isinstance(enabled, bool):
        raise ValueError('use_mode_choice_calibrated_routing_parameters must be boolean')
    if not enabled:
        return
    modes.configure(context)
    required = {
        'enable_mode_choice': default.enable_mode_choice,
        'mode_choice_calibrate_alphas': CALIBRATION_DEFAULTS['mode_choice_calibrate_alphas'],
        'mode_choice_calibration_level': CALIBRATION_DEFAULTS['mode_choice_calibration_level'],
        'mode_choice_car_routing_backend': ROUTING_DEFAULTS['mode_choice_car_routing_backend'],
        'mode_choice_routing_calibration_enabled': RoutingSettings.calibration_enabled,
        'mode_choice_speed_enabled': SpeedSettings.enabled,
    }
    expected = dict(required, enable_mode_choice=True, mode_choice_calibrate_alphas=True,
                    mode_choice_calibration_level='network', mode_choice_car_routing_backend='native')
    for key, value in required.items():
        if context.config(key, value) != expected[key]:
            raise ValueError(f'Calibrated SUMO routing requires {key}={expected[key]!r}; '
                             'or set use_mode_choice_calibrated_routing_parameters=false')
    for key in ('mode_choice_native_bpr_alpha', 'mode_choice_native_bpr_beta', 'mode_choice_native_min_speed_kmh'):
        context.config(key, DEFAULTS[key])
    context.config('sumo_network_crs', default.sumo_network_crs)
    context.stage('mode_choice.run')
    context.stage('matsim.scenario.network.convert_osm_pt2matsim')
    context.stage('data.spatial.city_centers')


@monitored
def execute(context):

    # Use the optionally cut assignment network; leave it unchanged when disabled.

    source = context.stage('sumo.macro_scenario.assignment_network')['network']
    if not context.config('use_mode_choice_calibrated_routing_parameters'):
        return source

    # Read small parameter exports without unpickling the population returned by mode choice.

    root = Path(context.path()).resolve()
    parameters = calibration.read_parameters(Path(context.path('mode_choice.run')) / 'calibrated_network_parameters.json')
    capacities = calibration.capacity_rules(Path(context.path('matsim.scenario.network.convert_osm_pt2matsim')) / 'convert_network.xml')
    bpr = dict(alpha=float(context.config('mode_choice_native_bpr_alpha')),
               beta=float(context.config('mode_choice_native_bpr_beta')),
               min_speed=float(context.config('mode_choice_native_min_speed_kmh')) / 3.6)
    if (not all(math.isfinite(v) for v in bpr.values()) or bpr['alpha'] < 0
            or bpr['beta'] <= 0 or bpr['min_speed'] <= 0):
        raise ValueError('Calibrated SUMO BPR requires finite alpha >= 0, beta > 0 and minimum speed > 0')

    # Stream a local copy; existing IDs, connections, signals and source provenance survive.

    target = root / 'calibrated.net.xml.gz'
    classes = modes.vehicle_classes(modes.selected(context.config("sumo_modes")))
    report = calibration.calibrate_network(source, target, parameters, capacities,
        context.stage('data.spatial.city_centers'), bpr, context.config('sumo_network_crs'),
        vehicle_classes=classes)
    (root / 'calibration_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return str(target)


def validate(context):
    result = {'helpers': [source_digest(name) for name in (
        'sumo.functions.macro_scenario.calibration', 'mode_choice.routing.native.features',
        'sumo.functions.scenario.modes', 'sumo.functions.scenario.network.tools')]}
    if context.config('use_mode_choice_calibrated_routing_parameters'):
        result['inputs'] = [hashlib.sha256((Path(context.path(stage)) / filename).read_bytes()).hexdigest()
                            for stage, filename in (
                                ('mode_choice.run', 'calibrated_network_parameters.json'),
                                ('matsim.scenario.network.convert_osm_pt2matsim', 'convert_network.xml'))]
    return result
