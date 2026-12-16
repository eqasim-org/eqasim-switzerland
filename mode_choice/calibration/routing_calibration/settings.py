"""Bounds and budgets for the small route-preference estimation problem."""
from dataclasses import dataclass, fields
import math
import numpy as np
from mode_choice.defaults import Defaults

PARAMETERS = ('distance', 'motorway_roads', 'intermediate_roads', 'city_centers')
PREFIX = 'mode_choice_routing_'


@dataclass(frozen=True)
class Settings:
    calibration_enabled: bool = Defaults.mode_choice_routing_calibration_enabled
    calibration_rounds: int = Defaults.mode_choice_routing_calibration_rounds
    calibration_max_evaluations: int = Defaults.mode_choice_routing_calibration_max_evaluations
    calibration_tolerance: float = Defaults.mode_choice_routing_calibration_tolerance
    calibration_prior: float = Defaults.mode_choice_routing_calibration_prior
    calibration_trust_radius: float = Defaults.mode_choice_routing_calibration_trust_radius
    calibration_min_trust_radius: float = Defaults.mode_choice_routing_calibration_min_trust_radius
    calibration_max_paths: int = Defaults.mode_choice_routing_calibration_max_paths
    calibration_random_probes: int = Defaults.mode_choice_routing_calibration_random_probes
    calibration_cost_noise: float = Defaults.mode_choice_routing_calibration_cost_noise
    calibration_max_detour: float = Defaults.mode_choice_routing_calibration_max_detour
    calibration_temperature: float = Defaults.mode_choice_routing_calibration_temperature
    calibration_assignment_iterations: int = Defaults.mode_choice_routing_calibration_assignment_iterations
    calibration_assignment_tolerance: float = Defaults.mode_choice_routing_calibration_assignment_tolerance
    calibration_max_pool_gib: float = Defaults.mode_choice_routing_calibration_max_pool_gib
    calibration_bounds: tuple | None = Defaults.mode_choice_routing_calibration_bounds
    calibration_distance_min_fraction: float = Defaults.mode_choice_routing_calibration_distance_min_fraction
    calibration_distance_max_fraction: float = Defaults.mode_choice_routing_calibration_distance_max_fraction
    calibration_penalty_max: float = Defaults.mode_choice_routing_calibration_penalty_max

    @classmethod
    def configure(cls, context):
        for field in fields(cls):
            context.config(PREFIX + field.name, field.default)
        return cls.from_context(context)

    @classmethod
    def from_context(cls, context):
        result = cls(**{field.name: context.config(PREFIX + field.name) for field in fields(cls)})
        if not isinstance(result.calibration_enabled, bool):
            raise ValueError('mode_choice_routing_calibration_enabled must be boolean')
        for name in ('calibration_rounds', 'calibration_max_evaluations', 'calibration_max_paths',
                     'calibration_assignment_iterations'):
            value = getattr(result, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(PREFIX + name + ' must be a positive integer')
        if result.calibration_max_paths > 16:
            raise ValueError('At most 16 route alternatives per trip are supported')
        if (isinstance(result.calibration_random_probes, bool)
                or not isinstance(result.calibration_random_probes, int)
                or not 0 <= result.calibration_random_probes <= 32):
            raise ValueError('Routing calibration random probes must be an integer from 0 to 32')
        if (isinstance(result.calibration_cost_noise, bool)
                or not isinstance(result.calibration_cost_noise, (int, float))
                or not math.isfinite(result.calibration_cost_noise)
                or not 0 <= result.calibration_cost_noise <= 1):
            raise ValueError('Routing calibration cost noise must be finite and between zero and one')
        for name in ('calibration_tolerance', 'calibration_prior',
                     'calibration_trust_radius', 'calibration_min_trust_radius', 'calibration_temperature',
                     'calibration_assignment_tolerance', 'calibration_max_pool_gib',
                     'calibration_distance_min_fraction', 'calibration_distance_max_fraction', 'calibration_penalty_max',
                     'calibration_max_detour'):
            value = getattr(result, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(PREFIX + name + ' must be positive and finite')
        if result.calibration_min_trust_radius > result.calibration_trust_radius:
            raise ValueError('Minimum routing trust radius exceeds its initial radius')
        if result.calibration_max_detour < 1:
            raise ValueError('Routing calibration maximum detour must be at least one')
        bounds = result.calibration_bounds
        if result.calibration_distance_min_fraction > result.calibration_distance_max_fraction:
            raise ValueError('Routing distance minimum fraction exceeds its maximum fraction')
        if bounds is not None and (len(bounds) != len(PARAMETERS) or any(len(pair) != 2 for pair in bounds)
                or any(not math.isfinite(float(value)) or value < 0 for pair in bounds for value in pair)
                or any(pair[0] >= pair[1] for pair in bounds)):
            raise ValueError('Routing calibration needs four ordered, nonnegative finite parameter bounds')
        return result

    def bounds(self, distance_reference):
        """Anchor distance limits to the original calibrated value, never a refit."""
        if not math.isfinite(distance_reference) or distance_reference < 0:
            raise ValueError('Routing distance reference must be finite and nonnegative')
        if self.calibration_bounds is not None:
            bounds = np.array(self.calibration_bounds, dtype=float)
            bounds[0, 0] = max(bounds[0, 0], self.calibration_distance_min_fraction * distance_reference)
        else:
            bounds = np.array([(self.calibration_distance_min_fraction * distance_reference,
                                self.calibration_distance_max_fraction * distance_reference),
                               *((0., self.calibration_penalty_max),) * 3], dtype=float)
        if (bounds[:, 0] > bounds[:, 1]).any():
            raise ValueError('Routing coefficient bounds exclude the distance floor')
        return bounds
