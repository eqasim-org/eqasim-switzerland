"""Publish immutable routing artifacts without parsing national itinerary strings."""
import json
import os
from pathlib import Path
import shutil

import polars as pl

from mode_choice.defaults import ROUTING_DEFAULTS
from mode_choice.calibration.routing_calibration.settings import PARAMETERS
from mode_choice.calibration.speed_calibration.settings import GROUPS


def configure(context):
    context.config('mode_choice_car_routing_backend', ROUTING_DEFAULTS['mode_choice_car_routing_backend'])
    context.stage('mode_choice.routing_variables.car')
    context.stage('calibration.car_routing_vot.optimal_value')
    if context.config('mode_choice_car_routing_backend') == 'native':
        context.stage('mode_choice.routing.native.network')
    else:
        context.stage('matsim.scenario.network.final')


def publish(context):
    """Keep every road request, including fixed freight, LCV and zero-flow probes.

    This is the full alternative/demand export. The separate population-routing
    collector filters it by the final selected modes when preparing MATSim.
    """
    root = Path(context.path())
    pointer_path = root / 'network_routing.json'
    pointer = json.loads(pointer_path.read_text()) if pointer_path.exists() else {}
    source = (Path(pointer['routes']) if 'routes' in pointer else
              Path(context.path('mode_choice.routing_variables.car')) / 'car_routes.csv')
    routes = root / 'car_routes.csv'
    if source.exists():
        copy_artifact(source, routes)
        if pointer:
            pointer['routes'] = str(routes.resolve())
    elif context.config('mode_choice_car_routing_backend') != 'pandana':
        raise FileNotFoundError(f'Missing complete road itinerary export: {source}')

    # Calibration owns fitted files; otherwise export the unit initial factors.

    speed_root = root / 'routing_calibration' / 'speed_calibration'
    speed_report = speed_root / 'calibration.json'
    speed_path = root / 'speed_factors.parquet'
    if speed_report.exists():
        speed = json.loads(speed_report.read_text())
        copy_artifact(speed_root / 'speed_factors.parquet', speed_path)
    else:
        if context.config('mode_choice_car_routing_backend') == 'native':
            graph = Path(context.stage('mode_choice.routing.native.network')['directory'])
            links = pl.read_parquet(graph / 'links.parquet', columns=['link_id', 'freespeed'])
        else:
            from matsim.readers import read_network
            network = context.stage('matsim.scenario.network.final')['network']
            modes = pl.col('modes').str.split(',').list.eval(pl.element().str.strip_chars())
            links = pl.from_pandas(read_network(network, context=context).links).filter(
                modes.list.contains('car') | modes.list.contains('truck')).select('link_id', 'freespeed')
        links.select(pl.col('link_id').cast(pl.String), pl.col('freespeed').alias('free_speed'),
                     pl.lit(1.).alias('speed_factor')).write_parquet(speed_path)
        speed = {'groups': dict.fromkeys(GROUPS, 1.), 'history': []}

    # Retain numerical parameters and explicit units together for later replay.

    route_report = root / 'routing_calibration' / 'calibration.json'
    fitted = json.loads(route_report.read_text()) if route_report.exists() else {}
    initial = dict(zip(PARAMETERS, [float(context.stage('calibration.car_routing_vot.optimal_value')), 0., 0., 0.]))
    parameters = {
        'schema_version': 1,
        'routing_backend': context.config('mode_choice_car_routing_backend'),
        'routing_parameters': fitted.get('parameters', initial),
        'routing_formula': 'loaded_time_seconds + distance * length_m / 10 + '
                           'baseline_free_time_seconds * (motorway_roads * motorway_indicator + '
                           'intermediate_roads * primary_secondary_indicator + city_centers * city_score) '
                           '+ toll_seconds + border_seconds',
        'reference_hierarchy': 'local_roads',
        'speed_factors': speed['groups'],
        'link_speed_factors': speed_path.name,
        'speed_units': 'm/s',
        'speed_formula': 'calibrated_free_speed = free_speed * speed_factor',
        'speed_baseline': 'Input routing network, including existing regional corrections; apply these factors once',
        'routing_calibrated': bool(fitted),
        'speeds_calibrated': any(row['accepted'] for row in speed['history']),
        'road_routes': routes.name if routes.exists() else None,
        'road_routes_scope': 'All routed road requests, including fixed background demand and unselected car alternatives',
        'route_selection': pointer.get('route_selection', 'Initial assignment'),
        'passes': fitted.get('passes', 0),
    }
    if pointer:
        pointer['speed_factors'] = str(speed_path.resolve())
        pointer['network_parameters'] = str((root / 'calibrated_network_parameters.json').resolve())
        pointer_path.write_text(json.dumps(pointer, indent=2, allow_nan=False) + '\n')
    (root / 'calibrated_network_parameters.json').write_text(json.dumps(parameters, indent=2, allow_nan=False) + '\n')


def copy_artifact(source, target):
    """Share immutable bytes on one filesystem, with a portable copy fallback."""
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve():
        return
    target.unlink(missing_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)
