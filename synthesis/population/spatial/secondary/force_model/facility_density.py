"""Local shop and leisure attraction from the destination catalogue in LV95 metres."""
import numpy as np
from scipy.spatial import cKDTree

from .errand_centres import adjust_field, cap_vectors

OPTION = "secondary_activities.force_model.facility_density_strength"
DEFAULT_STRENGTH = 1.0
RADIUS_M = 750.
NEIGHBOURHOOD_M = 100.


def weight_destinations(destinations, strength):
    """Apply the local density preference to the original purpose-specific RDA weights."""
    if not strength:
        return destinations
    weighted = destinations.copy()
    for purpose in ("shop", "leisure"):
        data = destinations[purpose]
        xy = data["locations"]
        if len(xy):
            counts = cKDTree(xy).query_ball_point(xy, NEIGHBOURHOOD_M, return_length=True)
            # Equivalent to 1 + strength * (sqrt(counts) - 1), up to a common
            # factor that cancels when probabilities are calculated.
            scale = max(1., strength)
            factor = 1. / scale + (strength / scale) * (np.sqrt(counts) - 1.)
            weighted[purpose] = dict(data, facility_multiplier=data.get("facility_multiplier", 1.) * factor)
    return weighted


def configured_grid(grid, destinations, strength):
    if not strength:
        return grid
    empty = np.zeros((grid["nx"], grid["ny"], 2))
    pulls = {}
    for purpose in ("shop", "leisure"):
        locations = destinations[purpose]["locations"]
        if len(locations):
            # Sum unit-strength centres once, before workers filter the destination catalogue.
            centres = (dict(x=x, y=y, radius_m=RADIUS_M, strength_m=1.) for x, y in locations)
            unit_field = adjust_field(empty, grid, centres, ceiling=np.inf)
            nodes = np.nonzero(np.any(unit_field, axis=2))
            pulls[purpose] = nodes, unit_field[nodes]
    return dict(grid, facility_density_pulls=pulls, facility_density_strength=strength)


def apply_pulls(fields, grid, ceiling):
    for purpose, (nodes, pull) in grid.get("facility_density_pulls", {}).items():
        field = fields[purpose].field
        strength = grid["facility_density_strength"]
        # Rescale before adding so even very large finite strengths respect the cap.
        scale = max(1., strength)
        vectors = field[nodes] / scale + pull * (strength / scale)
        field[nodes] = cap_vectors(vectors, ceiling / scale) * scale
