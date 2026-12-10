"""Cache fixed monetary costs and feature settings independently of estimation."""
from dataclasses import dataclass
from pathlib import Path
import yaml

from dmc.constants import constants
from dmc.parameters import Parameters, _round_export_parameters

_COST_SETTINGS = {
    'urbanParkingCost_CHF_h': ('parking_cost_per_hour_CHF_urban', constants.PARKING_COST_PER_HOUR_CHF_URBAN),
    'urbancoreParkingCost_CHF_h': ('parking_cost_per_hour_CHF_urbancore', constants.PARKING_COST_PER_HOUR_CHF_URBANCORE),
    'suburbanParkingCost_CHF_h': ('parking_cost_per_hour_CHF_suburban', constants.PARKING_COST_PER_HOUR_CHF_SUBURBAN),
    'parkingPriceReductionForWork': ('parking_price_reduction_for_work', constants.PARKING_PRICE_REDUCTION_FOR_WORK),
    'carCost_CHF_km': ('car_cost_per_km', constants.CAR_COST_PER_KM),
    'ptRegionalRadius_km': ('pt_regional_radius_km', constants.PT_REGIONAL_RADIUS_KM),
}
_MODE_SETTINGS = {
    'parking.urbancoreParkingSearchDuration_min': ('urbancore_parking_search_min', constants.URBANCORE_PARKING_SEARCH_MIN),
    'parking.urbanParkingSearchDuration_min': ('urban_parking_search_min', constants.URBAN_PARKING_SEARCH_MIN),
    'parking.suburbanParkingSearchDuration_min': ('suburban_parking_search_min', constants.SUBURBAN_PARKING_SEARCH_MIN),
    'referenceIncome': ('reference_income_chf', constants.REF_INCOME_CHF),
    'referenceEuclideanDistance_km': ('reference_euclidean_distance_km', constants.REF_EUCLIDEAN_DISTANCE_KM),
    # Numerical transforms and survey features.

    'timeScale_min': ('time_scale_min', constants.TIME_SCALE_MIN),
    'distanceScale_km': ('distance_scale_km', constants.DISTANCE_SCALE_KM),
    'ageScale_year': ('age_scale_year', constants.AGE_SCALE_YEAR),
    'populationDensityScale': ('population_density_scale', constants.POPULATION_DENSITY_SCALE),
    'populationDensityExponent': ('population_density_exponent', constants.POPULATION_DENSITY_EXPONENT),
    'employeesDensityScale': ('employees_density_scale', constants.EMPLOYEES_DENSITY_SCALE),
    'employeesDensityExponent': ('employees_density_exponent', constants.EMPLOYEES_DENSITY_EXPONENT),
    'companiesDensityScale': ('companies_density_scale', constants.COMPANIES_DENSITY_SCALE),
    'companiesDensityExponent': ('companies_density_exponent', constants.COMPANIES_DENSITY_EXPONENT),
    'shortDistance_km': ('short_distance_km', constants.SHORT_DISTANCE_KM),
    'longDistance_km': ('long_distance_km', constants.LONG_DISTANCE_KM),
    'veryLongDistance_km': ('very_long_distance_km', constants.VERY_LONG_DISTANCE_KM),
    'employeesDensityRadius_m': ('employees_density_radius_m', constants.EMPLOYEES_DENSITY_RADIUS),
    'populationDensityRadius_m': ('population_density_radius_m', constants.POPULATION_DENSITY_RADIUS),
    'pt.transferPeak_km': ('dmc_transfer_peak_km', constants.TRANSFER_PEAK_KM),
    'cp.longDistanceThreshold_km': ('passenger_long_distance_threshold_km', constants.PASSENGER_LONG_DISTANCE_THRESHOLD_KM),
}
_PYTHON_ONLY_PARAMETERS = {'employeesDensityRadius_m', 'populationDensityRadius_m'}
_INCOME_OPTIONS = {'lowIncomeThreshold': 'low_income_threshold',
                   'highIncomeThreshold': 'high_income_threshold'}


def configure(context):
    context.config('estimate_dmc', default=True)
    if context.config('estimate_dmc'):
        context.stage('data.constants')
    else:
        context.stage('calibration.dmc.default')
    for name, _ in (*_COST_SETTINGS.values(), *_MODE_SETTINGS.values()):
        context.config(name, default=None)
    for name in _INCOME_OPTIONS.values():
        context.config(name, default=None)
    context.config('car_cost_model', default=constants.CAR_COST_MODEL)
    context.config('ms_regions', default=None)
    context.config('passenger_long_distance_export_multiplier',
                   default=constants.PASSENGER_LONG_DISTANCE_EXPORT_MULTIPLIER)
    context.config('dmc_mode_parameters_path', default='')
    context.config('dmc_cost_parameters_path', default='')


def execute(context):

    # Start from constants, using the calibrated snapshot when not estimating.

    costs = {key: default for key, (_, default) in _COST_SETTINGS.items()}
    mode = {key: default for key, (_, default) in _MODE_SETTINGS.items()}
    if context.config('estimate_dmc'):
        c = context.stage('data.constants')
        mode.update(lowIncomeThreshold=c.LOW_INCOME_THRESHOLD, highIncomeThreshold=c.HIGH_INCOME_THRESHOLD)
    else:
        paths = context.stage('calibration.dmc.default')
        supplied = Parameters.from_yaml(*paths)
        for values in (mode, costs):
            values.update({key: supplied[key] for key in values if key in supplied})
        mode.update({key: supplied[key] for key in ('lowIncomeThreshold', 'highIncomeThreshold')})

    # Apply parameter-file overrides followed by explicit configuration overrides.

    for values, option in ((mode, 'dmc_mode_parameters_path'), (costs, 'dmc_cost_parameters_path')):
        path = context.config(option)
        if path:
            with Path(path).open() as stream:
                supplied = yaml.safe_load(stream) or {}
            values.update({key: supplied[key] for key in values if key in supplied})
    options = {**{key: name for key, (name, _) in (*_COST_SETTINGS.items(), *_MODE_SETTINGS.items())},
               **_INCOME_OPTIONS}
    for values in (mode, costs):
        for key in values:
            override = context.config(options[key])
            if override is not None:
                values[key] = override

    # Publish rounded values and paths together, without requiring consumers to read YAML.

    mode = Parameters(_round_export_parameters(mode))
    costs = Parameters(_round_export_parameters(costs))
    mode_path = str(Path(context.path()) / 'static_mode_parameters.yml')
    cost_path = str(Path(context.path()) / 'cost_parameters.yml')
    values = Parameters({**mode.to_dict(), **costs.to_dict()})
    mode = Parameters({key: value for key, value in mode.items() if key not in _PYTHON_ONLY_PARAMETERS})
    mode.to_yaml(mode_path)
    costs.to_yaml(cost_path)
    regions = context.config('ms_regions')
    if regions is None:
        regions = constants.MS_REGIONS['cluster'].to_dict()
    return StaticParameters(mode_path, cost_path, mode, costs, values,
                            context.config('car_cost_model'), {int(k): int(v) for k, v in regions.items()},
                            context.config('passenger_long_distance_export_multiplier'))


@dataclass(frozen=True)
class StaticParameters:
    """Synpp-cached DMC settings and the corresponding MATSim export files.

    Consumers treat the parameter mappings as read-only. Use ``.parameters.copy()``
    when a caller needs an independent editable mapping.
    """

    mode_path: str
    cost_path: str
    mode_parameters: Parameters
    cost_parameters: Parameters
    parameters: Parameters
    car_cost_model: str
    ms_regions: dict[int, int]
    passenger_long_distance_export_multiplier: float

    @property
    def paths(self):
        return self.mode_path, self.cost_path
