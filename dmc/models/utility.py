"""The promoted utility equations, shared by numerical and symbolic backends."""
from dmc.parameters import Parameters
from dmc.models.specification import linear_terms


def build(context, arrays, beta, modes, *, power, maximum, exp, static=None):
    static = Parameters.from_static_context(context) if static is None else static
    distance = arrays['euclidean_distance_km']
    density = sum(beta[f'beta_destination_{name}_density'] * power(arrays[f'destination_{name}_density'], exponent) / scale
                  for name, exponent, scale in [
                      ('employee', static['employeesDensityExponent'], static['employeesDensityScale']),
                      ('population', static['populationDensityExponent'], static['populationDensityScale']),
                      ('companies', static['companiesDensityExponent'], static['companiesDensityScale'])])
    cost_factor = 1.
    if context.config('distance_cost_interaction'):
        cost_factor *= power(distance / static['referenceEuclideanDistance_km'], beta['lambda_cost_distance'])
    if context.config('income_cost_interaction') and context.config('use_income_in_dmc'):
        cost_factor *= power(arrays['income'] / static['referenceIncome'], beta['lambda_cost_income'])

    result = {}
    for mode in modes:
        age = (arrays['age'] - 40.) / static['ageScale_year']
        income = arrays['income'] / beta['income_reference_chf'] - 1.
        value = (beta[f'beta_{mode}_asc']
                 + sum(beta[f'beta_{mode}_{suffix}'] * arrays[column] for suffix, column in linear_terms(mode))
                 + beta[f'beta_{mode}_densities'] * density
                 + beta[f'age_linear_{mode}'] * age + beta[f'age_curvature_{mode}'] * age**2
                 + beta[f'income_linear_{mode}'] * income + beta[f'income_curvature_{mode}'] * income**2
                 + beta[f'short_amplitude_{mode}'] * power(maximum(1. - distance / 5., 0.), beta[f'short_power_{mode}']))
        if mode == 'car':
            time = arrays['car_travel_time_min'] + arrays['parking_searching_duration_min']
            value += beta['beta_car_travel_time_min'] * power(time / static['timeScale_min'], beta['lambda_car_travel_time'])
            value += beta['beta_cost_CHF'] * (arrays['car_cost_CHF'] + arrays['parking_cost_CHF']) * cost_factor
        elif mode == 'pt':
            for endpoint in ['origin', 'destination']:
                value += beta[f'beta_pt_{endpoint}_quality'] * power(arrays[f'{endpoint}PtQuality'], beta[f'gamma_pt_{endpoint}_quality'])
            value += pt_routing_utility(arrays, beta, power=power, maximum=maximum, exp=exp, time_scale=static['timeScale_min'])
            value += beta['beta_cost_CHF'] * arrays['pt_cost_CHF'] * cost_factor
        else:
            exponent = 'lambda_car_passenger_travel_time' if mode == 'car_passenger' else f'lambda_{mode}'
            value += beta[f'beta_{mode}_travel_time_min'] * power(arrays[f'{mode}_travel_time_min'] / static['timeScale_min'], beta[exponent])
            if mode == 'car_passenger':
                value += beta['beta_passenger_distance'] * arrays['car_passenger_distance_km'] / static['distanceScale_km']
                value += beta['beta_passenger_long_distance'] * maximum(
                    arrays['car_passenger_distance_km'] - beta['passenger_long_distance_threshold_km'], 0.)
                for endpoint, column in [('origin_home', 'passenger_origin_home'), ('origin_work', 'origin_work'),
                                         ('destination_home', 'destination_home'), ('destination_work', 'destination_work')]:
                    value += beta[f'beta_passenger_{endpoint}'] * arrays[column]
                value += beta['beta_passenger_history'] * arrays['passenger_history']
                value += beta['beta_passenger_history_any'] * arrays['passenger_history_any']
        result[mode] = value
    return result


def pt_routing_utility(arrays, beta, *, power, maximum, exp, time_scale):
    """PT time and transfer terms, shared with departure-time selection.

    Euclidean distance modulates the penalty for transfers even when the trip's
    endpoints are fixed. Person, location, monetary cost and ASC terms are separate.
    """
    value = 0.
    for name in ['in_vehicle', 'access_egress']:
        value += beta[f'beta_pt_{name}_time_min'] * power(
            arrays[f'pt_{name}_time_min'] / time_scale, beta[f'lambda_pt_{name}_time'])
    value += beta['beta_pt_transfer_time_min'] * maximum(arrays['pt_transfer_time_min'], 0.) / time_scale
    count = maximum(arrays['pt_transfers'], 0.)
    q = beta['transfer_count_power']
    transformed = ((1. + count)**q - 1.) / (2.**q - 1.)
    x = maximum(arrays['euclidean_distance_km'], 0.) / beta['transfer_peak_km']
    transformed *= 1. + beta['transfer_amplitude'] * power(x * exp(1. - x), beta['transfer_shape'])
    return value + beta['beta_pt_transfers'] * transformed
