"""Buffered route selection using saved itineraries and proportional timing."""

import math

import numpy as np
import shapely

from sumo import default


def configure(context):
    enabled = context.config("sumo_assignment_regional", default.sumo_assignment_regional)
    if not isinstance(enabled, bool):
        raise ValueError("sumo_assignment_regional must be true or false")
    distance = context.config("sumo_assignment_buffer", default.sumo_assignment_buffer)
    if enabled and (isinstance(distance, bool) or not math.isfinite(float(distance)) or float(distance) < 0):
        raise ValueError("sumo_assignment_buffer must be a finite nonnegative distance in metres")


def buffer_region(polygons, distance):
    values = np.asarray(polygons, dtype=object)
    if (not len(values) or not np.isin(shapely.get_type_id(values), [3, 6]).all()
            or shapely.is_empty(values).any() or not shapely.is_valid(values).all()):
        raise ValueError("Assignment region must contain valid nonempty polygons")
    distance = float(distance)
    if not math.isfinite(distance) or distance < 0:
        raise ValueError("Assignment buffer must be finite and nonnegative")
    return shapely.union_all(values).buffer(distance)
