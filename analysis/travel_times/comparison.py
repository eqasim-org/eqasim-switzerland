"""Shared pairing and quality flags for travel-time comparisons."""
import numpy as np
import pandas as pd


def pair_trips(reference, simulated):
    """Keep excluded pairs available for diagnostics, with explicit reasons."""
    frame = reference.merge(simulated, on="identifier", suffixes=("_api", "_matsim"), validate="one_to_one")
    if not np.allclose(frame.departure_time_api, frame.departure_time_matsim, rtol=0):
        raise ValueError("Departure times do not match between reference and MATSim")
    if not np.allclose(frame.euclidean_distance_km_api, frame.euclidean_distance_km_matsim, atol=1e-3, rtol=0):
        raise ValueError("Euclidean distances do not match between reference and MATSim")
    frame["error_min"] = frame.travel_time_min_matsim - frame.travel_time_min_api
    frame["error_pct"] = 100 * frame.error_min / frame.travel_time_min_api.where(frame.travel_time_min_api > 0)
    distance_error = (frame.distance_km_api - frame.distance_km_matsim).abs() / frame.distance_km_api.where(frame.distance_km_api > 0)
    frame["distance_mismatch"] = ~(distance_error <= .2)
    frame["access_egress_mismatch"] = ~((frame.access_distance_km <= .2) & (frame.egress_distance_km <= .2))
    frame["time_mismatch"] = ~(frame.error_min.abs() <= 60)
    frame["included"] = ~frame[["distance_mismatch", "access_egress_mismatch", "time_mismatch"]].any(axis=1)
    return frame
