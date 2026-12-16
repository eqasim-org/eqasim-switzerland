"""Bounds and budgets for six road-category/centre speed multipliers."""
from dataclasses import dataclass, fields
import math
from mode_choice.defaults import Defaults

GROUPS = (
    'motorway_outside', 'motorway_center',
    'primary_outside', 'primary_center',
    'local_outside', 'local_center',
)


@dataclass(frozen=True)
class Settings:
    enabled: bool = Defaults.mode_choice_speed_enabled
    minimum_factor: float = Defaults.mode_choice_speed_minimum_factor
    maximum_factor: float = Defaults.mode_choice_speed_maximum_factor
    damping: float = Defaults.mode_choice_speed_damping
    prior: float = Defaults.mode_choice_speed_prior
    max_evaluations: int = Defaults.mode_choice_speed_max_evaluations
    max_distance_ratio: float = Defaults.mode_choice_speed_max_distance_ratio

    @classmethod
    def configure(cls, context):
        for field in fields(cls):
            context.config('mode_choice_speed_' + field.name, field.default)
        return cls.from_context(context)

    @classmethod
    def from_context(cls, context):
        result = cls(**{field.name: context.config('mode_choice_speed_' + field.name) for field in fields(cls)})
        if not isinstance(result.enabled, bool):
            raise ValueError('mode_choice_speed_enabled must be boolean')
        for name in ('minimum_factor', 'maximum_factor', 'damping', 'prior', 'max_distance_ratio'):
            value = getattr(result, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError('Invalid mode_choice_speed_' + name)
        if (not 0 < result.minimum_factor <= 1 <= result.maximum_factor
                or result.minimum_factor == result.maximum_factor
                or result.damping > 1 or result.max_distance_ratio < 1):
            raise ValueError('Invalid speed bounds, damping or distance ratio')
        if (isinstance(result.max_evaluations, bool) or not isinstance(result.max_evaluations, int)
                or result.max_evaluations < 1):
            raise ValueError('Invalid speed optimization evaluation budget')
        return result
