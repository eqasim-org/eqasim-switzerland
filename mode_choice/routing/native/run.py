"""Execute native assignment and publish the existing route/cost contracts."""
from pathlib import Path
import logging
import math
import subprocess

import polars as pl
from scripts.monitoring import monitored

from dmc.parameters import Parameters
from matsim.config.tools import read_config
from mode_choice.costs.car import calculate_driving_costs
from mode_choice.routing.native import settings
from mode_choice.routing.results import complete_routes

logger = logging.getLogger(__name__)


def configure(context):
    settings.configure(context)
    context.stage('mode_choice.routing.native.runtime')
    context.stage('mode_choice.routing.native.network')
    context.stage('mode_choice.routing.native.demand')
    context.stage('mode_choice.data.prepare')
    context.stage('calibration.car_routing_vot.optimal_value')
    context.stage('mode_choice.routing.eqasim.config')
    context.stage('dmc.static_parameters')


@monitored
def execute(context):

    # Resolve validated numerical settings and the existing routing penalties.

    directory = Path(context.path()).resolve()
    values = settings.parameters(context)
    values['distance_utility'] = float(context.stage('calibration.car_routing_vot.optimal_value'))
    config = read_config(context.stage('mode_choice.routing.eqasim.config'))
    parameter = config.find("module[@name='eqasim:networkParameters']/param[@name='tollsValueOfTime']")
    values['tolls_value_of_time'] = float(parameter.get('value')) if parameter is not None else settings.TOLLS_VALUE_OF_TIME
    if not math.isfinite(values['distance_utility']) or values['distance_utility'] < 0:
        raise ValueError('Native routing requires nonnegative finite routingDistanceUtility')
    if not math.isfinite(values['tolls_value_of_time']) or values['tolls_value_of_time'] <= 0:
        raise ValueError('Native routing requires positive finite tollsValueOfTime')
    parameter = config.find("module[@name='eqasim:networkParameters']/param[@name='tollsSigma']")
    if parameter is not None and float(parameter.get('value')) > 0:
        logger.info('Native CCH uses population-average toll sensitivity; per-vehicle toll variation remains a Java routing option')
    settings_path = directory / 'settings.txt'
    settings_path.write_text(''.join(f'{name} {value}\n' for name, value in values.items()))

    # Run routing, flow updates, smoothed BPR and convergence checks in C++.

    command = [context.stage('mode_choice.routing.native.runtime'), 'assign',
               context.stage('mode_choice.routing.native.network')['directory'],
               context.stage('mode_choice.routing.native.demand'), str(directory), str(settings_path)]
    run_assignment(command, directory / 'assignment.log')

    # Return only mode-choice variables; retain all fixed traffic in route exports.

    trips = context.stage('mode_choice.data.prepare')
    routes = read_variables(directory / 'car_routes.csv')
    routes = routes.join(trips.select('trip_id'), on='trip_id', how='semi')
    routes = complete_routes(trips, routes, ['car_travel_time_min'])
    routes = calculate_driving_costs(routes, Parameters.from_static_context(context), context.stage('dmc.static_parameters').car_cost_model)
    variables = directory / 'variables.parquet'
    routes.write_parquet(variables)
    iterations = pl.read_csv(directory / 'iterations.csv')
    if not iterations.is_empty():
        unfinished = iterations.group_by('hour', maintain_order=True).last().filter(~pl.col('converged').cast(pl.Boolean))
        if unfinished.height:
            logger.warning('Native routing reached its iteration limit for hours %s; see iterations.csv', unfinished['hour'].to_list())
    return {'variables': str(variables), 'routes': str(directory / 'car_routes.csv'),
            'iterations': str(directory / 'iterations.csv'), 'states': str(directory / 'link_states.csv'),
            'travel_times': str(directory / 'travel_times.bin')}


def run_assignment(command, log_path):
    with Path(log_path).open('w') as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
            try:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    logger.info('%s', line.rstrip())
                status = process.wait()
                if status:
                    raise subprocess.CalledProcessError(status, command)
            except BaseException:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise


def read_variables(path):
    return pl.scan_csv(path, schema_overrides={'identifier': pl.String, 'mode': pl.String,
                       'travel_time': pl.Float64, 'travel_distance': pl.Float64}, null_values=['NaN', 'nan']).filter(
        pl.col('mode').is_in(['car', 'car_passenger'])).select(
        pl.col('identifier').alias('trip_id'), (pl.col('travel_time') / 60).alias('car_travel_time_min'),
        (pl.col('travel_distance') / 1000).alias('car_distance_km')).collect()
