"""Configuration shared by network preparation and its iterative calibrator."""
from dataclasses import dataclass, fields
import math

from mode_choice.defaults import CALIBRATION_DEFAULTS

PREPARATION_OPTIONS = frozenset(('h3_resolutions', 'background_flow_path'))
BACKGROUND_ROUTE_CHUNK_SIZE = 8192
NUMERICAL_TOLERANCE = 1e-8


@dataclass(frozen=True)
class Settings:
    count_loss: str = 'mse'
    reroute: bool = False
    reroute_storage: str = 'memory'
    reroute_warmup_evaluations: int = 20
    reroute_interval: int = 10
    method: str = 'expected'
    expected_backend: str = 'cpp'
    expected_prior: float = 0.01
    expected_canton_prior: float = 0.001
    expected_canton_bound: float = 6.0
    expected_spatial_prior: float = 0.01
    expected_inner_iterations: int = 25
    expected_max_line_search: int = 40
    expected_starts: int = 2
    expected_restart_scale: float = 0.25
    expected_constraint_rounds: int = 8
    expected_share_penalty: float = 100.0
    expected_canton_objective_weight: float = 1.0
    expected_penalty_growth: float = 5.0
    expected_gradient_tolerance: float = 1e-5
    expected_hinge_weight: float = 1.0
    relaxation_iterations: int = 20
    relaxation_tolerance: float = 1e-4
    max_evaluations: int = 200
    tolerance: float = 0.05
    learning_rate: float = 4.0
    final_learning_rate: float = 0.5
    learning_rate_schedule: str = "linear"
    canton_interval: int = 5
    canton_max_evaluations: int = 50
    canton_tolerance: float = CALIBRATION_DEFAULTS['mode_choice_calibration_canton_tolerance']
    canton_share_tolerance: float = 0.01
    geh_threshold: float = 5.0
    geh_target_fraction: float = 0.85
    learning_rate_decay: float = 0.97
    max_step: float = 0.3
    max_person_asc: float = 3.0
    max_log_error: float = 1.5
    epsilon: float = 0.1
    h3_resolutions: tuple = (6, 7, 8)
    h3_refinement_evaluations: tuple = (11, 51)
    od_shrinkage: float = 20.0
    update_method: str = 'route'
    solver_max_iterations: int = 20
    solver_ridge: float = 0.01
    probability_prior: float = 20.0
    min_car_probability: float = 0.01
    individual_route_weight: float = 0.5
    coarse_volume_exponent: float = 0.5
    adaptive_step: bool = False
    capacity_penalty: float = 1.0
    capacity_tolerance: float = 0.05
    cache_max_mb: int = 64
    backend: str = 'numpy'
    background_flow_path: str = ''

    @classmethod
    def configure(cls, context, *, preparation=False):
        for field in fields(cls):
            if not preparation or field.name in PREPARATION_OPTIONS:
                context.config('mode_choice_network_' + field.name, field.default)
        return cls.from_context(context, preparation=preparation)

    @classmethod
    def from_context(cls, context, *, preparation=False):
        result = cls(**{field.name: context.config('mode_choice_network_' + field.name) for field in fields(cls)
                        if not preparation or field.name in PREPARATION_OPTIONS})
        for name in ('max_evaluations', 'cache_max_mb', 'solver_max_iterations', 'canton_interval', 'canton_max_evaluations',
                     'expected_inner_iterations', 'expected_max_line_search', 'expected_constraint_rounds', 'relaxation_iterations', 'expected_starts',
                     'reroute_warmup_evaluations', 'reroute_interval'):
            value = getattr(result, name)
            minimum = 0 if name in ('cache_max_mb', 'relaxation_iterations') else 1
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f'mode_choice_network_{name} must be an integer >= {minimum}')
        for name in ('tolerance', 'learning_rate', 'learning_rate_decay', 'max_step', 'max_person_asc',
                     'max_log_error', 'epsilon', 'od_shrinkage', 'capacity_penalty',
                     'capacity_tolerance', 'solver_ridge', 'probability_prior', 'min_car_probability',
                     'individual_route_weight', 'coarse_volume_exponent', 'final_learning_rate',
                     'canton_share_tolerance', 'canton_tolerance', 'geh_threshold', 'geh_target_fraction',
                     'expected_prior', 'expected_canton_prior', 'expected_canton_bound', 'expected_spatial_prior', 'expected_share_penalty', 'expected_penalty_growth',
                     'expected_gradient_tolerance', 'expected_hinge_weight', 'relaxation_tolerance', 'expected_restart_scale',
                     'expected_canton_objective_weight'):
            value = getattr(result, name)
            zero_allowed = name in ('od_shrinkage', 'capacity_penalty', 'capacity_tolerance',
                                    'probability_prior', 'individual_route_weight', 'coarse_volume_exponent',
                                    'expected_spatial_prior', 'expected_hinge_weight', 'expected_canton_objective_weight')
            if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                    or value < 0 or (value == 0 and not zero_allowed)):
                raise ValueError(f'mode_choice_network_{name} must be finite and {"nonnegative" if zero_allowed else "positive"}')
        if result.learning_rate_schedule not in ('linear', 'exponential'):
            raise ValueError('mode_choice_network_learning_rate_schedule must be linear or exponential')
        if result.method not in ('expected', 'sampled'):
            raise ValueError('mode_choice_network_method must be expected or sampled')
        if result.count_loss not in ('mse', 'geh'):
            raise ValueError('mode_choice_network_count_loss must be mse or geh')
        if not isinstance(result.reroute, bool):
            raise ValueError('mode_choice_network_reroute must be true or false')
        if result.reroute and result.method != 'expected':
            raise ValueError('Probability-based rerouting requires expected network calibration')
        if result.reroute_storage not in ('memory', 'files'):
            raise ValueError('mode_choice_network_reroute_storage must be memory or files')
        if result.expected_backend not in ('cpp', 'numpy'):
            raise ValueError('mode_choice_network_expected_backend must be cpp or numpy')
        if not preparation and result.method == 'expected' and result.max_evaluations < 2:
            raise ValueError('Expected calibration needs at least two evaluations, including final sampling')
        if result.expected_penalty_growth < 1:
            raise ValueError('mode_choice_network_expected_penalty_growth must be >= 1')
        if result.geh_target_fraction > 1 or result.canton_share_tolerance >= 1:
            raise ValueError('GEH target fraction must be <= 1 and canton share tolerance < 1')
        if result.learning_rate_decay > 1:
            raise ValueError('mode_choice_network_learning_rate_decay must be <= 1')
        resolutions = result.h3_resolutions
        if (not isinstance(resolutions, (list, tuple)) or not resolutions
                or any(isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 15 for value in resolutions)
                or list(resolutions) != sorted(set(resolutions))):
            raise ValueError('mode_choice_network_h3_resolutions must be increasing unique resolutions between 0 and 15')
        refinements = result.h3_refinement_evaluations
        if not preparation and (not isinstance(refinements, (list, tuple)) or len(refinements) != len(resolutions) - 1
                or any(isinstance(value, bool) or not isinstance(value, int) or value < 2 for value in refinements)
                or list(refinements) != sorted(set(refinements))):
            raise ValueError('mode_choice_network_h3_refinement_evaluations must contain one increasing evaluation >= 2 per refinement')
        if result.update_method not in ('route', 'od'):
            raise ValueError('mode_choice_network_update_method must be route or od')
        if not isinstance(result.adaptive_step, bool):
            raise ValueError('mode_choice_network_adaptive_step must be true or false')
        if not 0 < result.min_car_probability < .5 or result.individual_route_weight > 1:
            raise ValueError('min_car_probability must be below .5 and individual_route_weight must be <= 1')
        if result.backend not in ('numpy', 'jax'):
            raise ValueError('mode_choice_network_backend must be numpy or jax')
        if not isinstance(result.background_flow_path, str):
            raise ValueError('mode_choice_network_background_flow_path must be a filename or an empty string')
        if result.reroute and result.background_flow_path:
            raise ValueError('Periodic rerouting requires fixed background demand as routed trips, not background_flow_path')
        return result


def configure_activation(context):
    """Declare the same defaults in early routing stages, before run is configured."""
    for name in ('mode_choice_calibrate_alphas', 'mode_choice_calibration_level'):
        context.config(name, CALIBRATION_DEFAULTS[name])


def enabled(context):
    return context.config('mode_choice_calibrate_alphas') and context.config('mode_choice_calibration_level') == 'network'


def learning_rate(settings, iteration):
    """Rates for actual updates, including both endpoints before the last evaluation."""
    if settings.learning_rate_schedule == 'exponential':
        return settings.learning_rate * settings.learning_rate_decay ** iteration
    progress = min(1., iteration / max(1, settings.max_evaluations - 2))
    return settings.learning_rate + progress * (settings.final_learning_rate - settings.learning_rate)
