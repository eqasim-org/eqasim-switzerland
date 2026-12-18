"""Selected force-model settings from the paired December 2026 calibration.

Both weighting experiments selected scale 1. These fixed references apply only
when the force solver is enabled; explicit scenario options take precedence.
"""
from copy import deepcopy

PREFIX = "secondary_activities.force_model."
DEFAULT_CHAIN_SOLVER = "force_model"
DEFAULT_ATTRACTOR_WEIGHT = "employees"

# These are the winning tested settings, not a claim of a global optimum.
# Keep separate entries so future calibrations can select different parameters.
CALIBRATED_PARAMETERS = {
    "employees": {
        "attractors": "employment_density",
        "split_other": [5, 9],
        "refit_facility_preferences": True,
        "canton_ids": [22],
        "density_beta.shop": 0.,
        "density_beta.leisure": 0.,
        "density_beta.other": 0.2,
        "child_escort_school_multiplier": [27., 2.],
        "errand_centres": [
            dict(x=2537879.7981663793, y=1152652.7305355913, radius_m=8000, strength_m=80.),  # Lausanne Bel-Air
            dict(x=2683189.5012603523, y=1248065.925561218, radius_m=8000, strength_m=200.),  # Zurich HB
        ],
        "shop_centres": [
            dict(x=2537879.7981663793, y=1152652.7305355913, radius_m=4000, strength_m=100.),
        ],
        "leisure_centres": [
            dict(x=2537879.7981663793, y=1152652.7305355913, radius_m=8000, strength_m=100.),
            dict(x=2683189.5012603523, y=1248065.925561218, radius_m=8000, strength_m=100.),
        ],
    },
}
CALIBRATED_PARAMETERS["companies"] = deepcopy(CALIBRATED_PARAMETERS["employees"])


def get_defaults(context, configure=True):
    """Select a copy during configure, with a consistent weighting default."""
    option = PREFIX + "attractor_weight"
    weighting = (context.config(option, default=DEFAULT_ATTRACTOR_WEIGHT) if configure
                 else context.config(option))
    if weighting not in CALIBRATED_PARAMETERS:
        raise ValueError(PREFIX + "attractor_weight must be 'companies' or 'employees'")
    return deepcopy(CALIBRATED_PARAMETERS[weighting])
