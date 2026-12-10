"""Persist tour visit patterns for low-memory streaming selection."""
import numpy as np
import polars as pl

from mode_choice.defaults import TOUR_PATTERN_COLUMN, WORK_PURPOSES


def tour_boundaries(persons, tours):
    if not len(persons):
        return np.array([0])
    return np.r_[0, np.flatnonzero((persons[1:] != persons[:-1]) | (tours[1:] != tours[:-1])) + 1, len(persons)]


def prepare_patterns(trips):
    """Encode geometry and work anchors once, keeping complete tour membership."""
    boundaries = tour_boundaries(trips['person_id'].to_numpy(), trips['tour_index'].to_numpy())
    origins = trips.select('origin_x', 'origin_y').to_numpy()
    destinations = trips.select('destination_x', 'destination_y').to_numpy()
    locations = _encode_visits(origins, destinations, boundaries)
    work = trips['preceding_purpose'].is_in(WORK_PURPOSES).fill_null(False).to_numpy()
    patterns, registry, identifiers = [], {}, []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        origin = tuple(locations[start:end, 0].tolist())
        destination = tuple(locations[start:end, 1].tolist())
        anchors = tuple(work[start:end].tolist())
        key = (origin, destination, anchors)
        if key not in registry:
            registry[key] = len(patterns)
            patterns.append({'origins': origin, 'destinations': destination, 'work': anchors})
        identifiers.append(registry[key])
    ids = np.repeat(np.asarray(identifiers, dtype=np.int32), np.diff(boundaries))
    return trips.with_columns(pl.Series(TOUR_PATTERN_COLUMN, ids)), patterns


def prepare_plans(trips, boundaries, patterns, sampler, history):
    """Reconstruct one plan per distinct stored pattern, not one per tour."""
    identifiers = trips[TOUR_PATTERN_COLUMN].to_numpy()
    ids = identifiers[boundaries[:-1]]
    if len(ids) and (ids.min() < 0 or ids.max() >= len(patterns)):
        raise ValueError("Unknown tour pattern in batch")
    if not np.array_equal(identifiers, np.repeat(ids, np.diff(boundaries))):
        raise ValueError("A tour has inconsistent pattern identifiers")
    plans = {}
    for identifier in np.unique(ids):
        pattern = patterns[int(identifier)]
        origin = [(value, 0.) for value in pattern['origins']]
        destination = [(value, 0.) for value in pattern['destinations']]
        purposes = ['work' if value else '' for value in pattern['work']]
        plans[identifier] = sampler.prepare(origin, destination, purposes, passenger_history=history)
    result = [plans[identifier] for identifier in ids]
    if any(plan.num_trips != end - start for plan, start, end in zip(result, boundaries[:-1], boundaries[1:])):
        raise ValueError("Tour pattern length does not match batch rows")
    return result


def _encode_visits(origins, destinations, boundaries):
    """Assign first-visit location IDs for all tours in one native batch query."""
    if not np.isfinite(origins).all() or not np.isfinite(destinations).all():
        raise ValueError('Tour coordinates must be finite')
    if len(origins) > 1:
        disconnected = np.any(origins[1:] != destinations[:-1], axis=1)
        disconnected[boundaries[1:-1] - 1] = False
        if disconnected.any():
            raise ValueError('A tour contains disconnected activity locations')
    if not len(origins):
        return np.empty((0, 2), dtype=np.int32)

    # Interleave endpoints to preserve the scalar sampler's first-visit ordering.

    coordinates = np.empty((2 * len(origins), 2), dtype=np.result_type(origins.dtype, destinations.dtype))
    coordinates[0::2], coordinates[1::2] = origins, destinations
    visits = pl.DataFrame({
        '_tour': np.repeat(np.arange(len(boundaries) - 1), 2 * np.diff(boundaries)),
        '_visit': np.arange(len(coordinates)),
        '_x': coordinates[:, 0], '_y': coordinates[:, 1],
    })

    # Rank each location's first occurrence within its tour, independently of XY.

    labels = (visits.lazy()
              .with_columns(pl.col('_visit').min().over('_tour', '_x', '_y').alias('_first'))
              .select((pl.col('_first').rank('dense').over('_tour') - 1).cast(pl.Int32).alias('_location'))
              .collect())
    return labels['_location'].to_numpy().reshape(-1, 2)
