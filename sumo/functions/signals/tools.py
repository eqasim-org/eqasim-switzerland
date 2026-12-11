"""Signal estimation settings and execution in the isolated SUMO environment."""
import json
import math
import subprocess
from pathlib import Path

from sumo.functions.runtime.sumo import _environment

DEFAULTS = {
    'sumo_estimate_signals': False,
    'sumo_signal_coordinate': True,
    'sumo_signal_periods': [0, 25200, 36000, 57600, 68400],
    'sumo_signal_min_green': 10,
    'sumo_signal_min_cycle': 40,
    'sumo_signal_max_cycle': 120,
    'sumo_signal_saturation_headway': 2.0,
    'sumo_signal_startup_lost_time': 2.0,
    'sumo_signal_corridor_min_priority': 10,
    'sumo_signal_coordination_speed_factor': 0.8,
}


def configure(context):
    for key, default in DEFAULTS.items():
        context.config(key, default)


def settings(context):
    values = {key.removeprefix('sumo_signal_'): context.config(key) for key in DEFAULTS if key.startswith('sumo_signal_')}
    for key in ('sumo_estimate_signals', 'sumo_signal_coordinate'):
        if not isinstance(context.config(key), bool):
            raise ValueError(f'{key} must be boolean')
    periods = values['periods']
    if not isinstance(periods, list) or not periods or periods[0] != 0:
        raise ValueError('sumo_signal_periods must start at 0')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in periods):
        raise ValueError('sumo_signal_periods must contain finite nonnegative seconds')
    if any(a >= b for a, b in zip(periods, periods[1:])):
        raise ValueError('sumo_signal_periods must be strictly increasing')
    for key in ('min_green', 'min_cycle', 'max_cycle', 'saturation_headway', 'startup_lost_time', 'coordination_speed_factor'):
        v = values[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            raise ValueError(f'sumo_signal_{key} must be positive and finite')
    if any(not float(values[key]).is_integer() for key in ('min_green', 'min_cycle', 'max_cycle')):
        raise ValueError('Signal green and cycle bounds must be whole seconds')
    if values['min_cycle'] > values['max_cycle'] or values['min_green'] >= values['min_cycle']:
        raise ValueError('Signal settings require min_green < min_cycle <= max_cycle')
    priority = values['corridor_min_priority']
    if isinstance(priority, bool) or not isinstance(priority, int):
        raise ValueError('sumo_signal_corridor_min_priority must be an integer')
    return values


def estimate(context, network, routes):
    options = settings(context)
    runtime = context.stage('sumo.runtime.sumo')
    directory = Path(context.path()).resolve()
    request = directory / 'request.json'
    request.write_text(json.dumps(dict(network=str(network), routes=str(routes), directory=str(directory), **options)))
    worker = Path(__file__).with_name('worker.py')
    command = [runtime['python'], '-I', str(worker), runtime['home'], str(request)]
    with (directory / 'estimation.log').open('w') as log:
        subprocess.run(command, env=_environment(runtime), cwd=directory, stdout=log, stderr=subprocess.STDOUT, check=True)
    return json.loads((directory / 'signal_report.json').read_text())
