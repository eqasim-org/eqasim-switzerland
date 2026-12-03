"""Polars implementation of the current DMC export's utility equations."""
import math
import polars as pl
from dmc.parameters import NAMES_CONVERSION
from dmc.models.specification import DESTINATION_CITIES

from mode_choice.defaults import (MODES, POWER_FLOOR,
                                  DISTANCE_COST_INTERACTION, INCOME_COST_INTERACTION, CANTON_ALPHA_KEYS, CALIBRATION_CANTON_COLUMN)


def power(base, exponent):
    # Match dmc.models.model_jax._safe_power, including zero ** zero.
    if exponent == 1.0:
        return pl.when(base > 0).then(base).otherwise(0.0)
    return pl.when(base > 0).then(base.clip(lower_bound=POWER_FLOOR).pow(exponent)).otherwise(0.0)


def expressions(p, *, distance_interaction=DISTANCE_COST_INTERACTION, income_interaction=INCOME_COST_INTERACTION):
    """Static DMC terms; the tour sampler adds conditional passenger history."""
    from dmc.models.declarations import define_parameters
    from dmc.models.utility import build
    validate_for_population(p)
    declarations = define_parameters(False, True, True)
    coefficients = {name: p[NAMES_CONVERSION[name]] for name in declarations}

    class Columns(dict):
        def __missing__(self, name):
            return pl.col(name)

    class Context:
        def config(self, name):
            return {'distance_cost_interaction': distance_interaction,
                    'income_cost_interaction': income_interaction,
                    'use_income_in_dmc': income_interaction}[name]

    # History terms are evaluated on candidate sequences by the tour sampler.
    columns = Columns(passenger_history=pl.lit(0.), passenger_history_any=pl.lit(0.))
    utility = build(Context(), columns, coefficients, MODES, power=power,
                    maximum=lambda a, b: pl.max_horizontal(a, b), exp=lambda x: x.exp(), static=p)
    result = []
    for mode in MODES:
        value = utility[mode]
        cantons = p.get(CANTON_ALPHA_KEYS[mode], {})
        if cantons:
            value += pl.col(CALIBRATION_CANTON_COLUMN).cast(pl.String).replace_strict(cantons, default=0.0, return_dtype=pl.Float64)
        result.append(pl.when(pl.col(f'{mode}_availability')).then(value).otherwise(float('-inf')).alias(f'utility_{mode}'))
    return result


def validate_for_population(p):
    if p.get('utilityModelVersion') != 2:
        raise ValueError('Population mode choice requires parameter files for the current DMC model; re-estimate or provide current fitted artifacts')
    history_names = ('cp.betaPreviousPassenger_u', 'cp.betaAnyPreviousPassenger_u')
    if not all(name in p for name in history_names):
        raise ValueError('The current passenger model requires both previous-trip and any-earlier-trip coefficients; re-estimate the model')
    if not all(math.isfinite(p[name]) for name in history_names):
        raise ValueError('Passenger-history coefficients must be finite')
    city_names = [NAMES_CONVERSION[f'beta_{mode}_destination_{city}']
                  for mode in ('car', 'pt') for city in DESTINATION_CITIES]
    missing = [name for name in city_names if name not in p]
    if missing:
        raise ValueError(f'The production model requires car/PT destination-city coefficients: {missing}; '
                         're-estimate or provide the current parameter files')
    if not all(math.isfinite(p[name]) for name in city_names):
        raise ValueError('Destination-city coefficients must be finite')
