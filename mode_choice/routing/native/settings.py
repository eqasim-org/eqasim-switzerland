"""Options for the native road assignment, declared consistently by its stages."""
import math
from mode_choice.defaults import Defaults

DEFAULTS = {
    'mode_choice_native_max_iterations': Defaults.mode_choice_native_max_iterations,
    'mode_choice_native_gap_tolerance': Defaults.mode_choice_native_gap_tolerance,
    'mode_choice_native_time_tolerance': Defaults.mode_choice_native_time_tolerance,
    'mode_choice_native_smoothing': Defaults.mode_choice_native_smoothing,
    'mode_choice_native_bpr_alpha': Defaults.mode_choice_native_bpr_alpha,
    'mode_choice_native_bpr_beta': Defaults.mode_choice_native_bpr_beta,
    'mode_choice_native_min_speed_kmh': Defaults.mode_choice_native_min_speed_kmh,
    'mode_choice_native_monitor_fraction': Defaults.mode_choice_native_monitor_fraction,
    'mode_choice_native_truck_max_speed': Defaults.mode_choice_native_truck_max_speed,
    'mode_choice_native_source_path': Defaults.mode_choice_native_source_path,
    'mode_choice_native_cxx': Defaults.mode_choice_native_cxx,
}
TOLLS_VALUE_OF_TIME = 15.0
DEFAULT_TURN_RESTRICTIONS = Defaults.mode_choice_native_turn_restrictions


def configure(context):
    for name, default in DEFAULTS.items():
        context.config(name, default)
    context.config('threads', volatile=True)
    context.config('random_seed')
    context.config('input_downsampling')
    parameters(context)


def parameters(context):
    values = {name.removeprefix('mode_choice_native_'): context.config(name) for name in DEFAULTS
              if name not in ('mode_choice_native_source_path', 'mode_choice_native_cxx')}
    values.update(threads=context.config('threads'), seed=context.config('random_seed'),
                  sample_size=context.config('input_downsampling'))
    for name in ('threads', 'max_iterations', 'seed'):
        if isinstance(values[name], bool) or not isinstance(values[name], int) or values[name] < (0 if name != 'threads' else 1):
            raise ValueError(f'Native routing requires a valid nonnegative integer {name} (threads must be positive)')
    if values['seed'] >= 2**64 or values['threads'] >= 2**31 or values['max_iterations'] >= 2**32:
        raise ValueError('Native seed, threads or iteration count exceeds the native integer range')
    for name in ('gap_tolerance', 'time_tolerance', 'smoothing', 'bpr_beta',
                 'monitor_fraction', 'sample_size', 'truck_max_speed'):
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'Native routing requires positive finite {name}')
    speed = values.pop('min_speed_kmh')
    if isinstance(speed, bool) or not isinstance(speed, (float, int)) or not math.isfinite(speed) or speed <= 0:
        raise ValueError('mode_choice_native_min_speed_kmh must be positive and finite')
    values['min_speed'] = speed / 3.6
    if values['min_speed'] > values['truck_max_speed']:
        raise ValueError('Minimum congestion speed cannot exceed truck maximum speed')
    alpha = values['bpr_alpha']
    if isinstance(alpha, bool) or not isinstance(alpha, (float, int)) or not math.isfinite(alpha) or alpha < 0:
        raise ValueError('Native routing requires nonnegative finite bpr_alpha')
    for name in ('smoothing', 'monitor_fraction', 'sample_size'):
        if values[name] > 1:
            raise ValueError(f'Native routing {name} must be at most one')
    return values
