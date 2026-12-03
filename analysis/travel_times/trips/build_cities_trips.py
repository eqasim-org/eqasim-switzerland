"""Generate car-routing observations with both endpoints inside each city."""
import logging

import numpy as np
import pandas as pd
from shapely import contains_xy

logger = logging.getLogger("synpp")


def configure(context):
    context.stage("data.spatial.municipalities")
    context.config("num_cities_trips", default=20_000)
    # BFS municipality IDs: Genève, Lausanne, Zürich and Bern.
    context.config("cities_municipality_ids", default=[6621, 5586, 261, 351])
    context.config("cities_trip_distance_min_m", default=2_000)
    context.config("cities_trip_distance_max_m", default=20_000)
    context.config("random_seed")

    stages_to_check = ["matsim.output", "matsim.simulation.run", "matsim.simulation.prepare"]
    from_prepare = any(stage.__name__ in stages_to_check for stage in context.config_requested_stages)
    if from_prepare:
        context.stage("analysis.counts.matching.network_from_prepare", alias="network")
    else:
        context.stage("analysis.counts.matching.network", alias="network")


def execute(context):

    # Load the same network as the other trip generators and the municipal boundaries.

    nodes = context.stage("network").nodes
    municipalities = context.stage("data.spatial.municipalities")[0].to_crs(2056)
    municipality_ids = [int(value) for value in context.config("cities_municipality_ids")]
    num_trips = int(context.config("num_cities_trips"))
    minimum = float(context.config("cities_trip_distance_min_m"))
    maximum = float(context.config("cities_trip_distance_max_m"))
    seed = int(context.config("random_seed") or 0)

    if not municipality_ids or len(set(municipality_ids)) != len(municipality_ids):
        raise ValueError("cities_municipality_ids must be a nonempty list of distinct municipality IDs")
    if num_trips < len(municipality_ids):
        raise ValueError("num_cities_trips must provide at least one trip per municipality")
    if not np.isfinite([minimum, maximum]).all() or minimum < 0 or maximum <= minimum:
        raise ValueError("City trip distances must satisfy 0 <= minimum < maximum")

    # Divide the total evenly, assigning any remainder to the first municipalities.

    per_city, remainder = divmod(num_trips, len(municipality_ids))
    trips = []
    for index, municipality_id in enumerate(municipality_ids):
        rows = municipalities.loc[municipalities.municipality_id.eq(municipality_id)]
        if rows.empty:
            raise ValueError(f"Municipality {municipality_id} not found in data.spatial.municipalities")
        geometry = rows.geometry.union_all()
        inside = contains_xy(geometry, nodes.x.to_numpy(), nodes.y.to_numpy())
        candidates = nodes.loc[inside, ["node_id", "x", "y"]].reset_index(drop=True)
        if len(candidates) < 2:
            raise ValueError(f"Need at least two network nodes inside municipality {municipality_id}")
        count = per_city + (index < remainder)
        rng = np.random.default_rng(np.random.SeedSequence([seed, municipality_id]))
        trips.append(sample_trips(candidates, count, minimum, maximum, municipality_id, rng))
        logger.info("Generated %s trips within municipality %s (%s)",
                    count, municipality_id, rows.municipality_name.iloc[0])

    # Return the schema expected by the combined car-trip stage and the routers.

    return pd.concat(trips, ignore_index=True)


def sample_trips(nodes, count, minimum, maximum, municipality_id, rng):
    node_ids = nodes.node_id.astype(str).to_numpy()
    x, y = nodes.x.to_numpy(), nodes.y.to_numpy()
    origins, destinations = [], []
    max_attempts = max(count * 50, 10_000)
    for _ in range(max_attempts):
        origin = int(rng.integers(len(nodes)))
        distances = np.hypot(x - x[origin], y - y[origin])
        eligible = np.flatnonzero((distances >= minimum) & (distances <= maximum)
                                 & (distances > 0) & (node_ids != node_ids[origin]))
        if not len(eligible):
            continue
        origins.append(origin)
        destinations.append(int(rng.choice(eligible)))
        if len(origins) == count:
            break
    if len(origins) < count:
        raise ValueError(f"Generated {len(origins)} / {count} trips inside municipality {municipality_id}; "
                         "consider relaxing cities_trip_distance_min_m / cities_trip_distance_max_m")

    # Match the other generators: 70% peak-period draws and 30% all-day draws.

    time_rng = np.random.default_rng(int(rng.integers(0, 2**32 - 1)))
    peak = int(count * 0.7)
    departures = np.concatenate([
        time_rng.integers(int(6.5 * 3600), 10 * 3600, size=peak // 2),
        time_rng.integers(16 * 3600, 19 * 3600, size=peak - peak // 2),
        time_rng.integers(5 * 3600, 23 * 3600, size=count - peak),
    ])
    time_rng.shuffle(departures)
    return pd.DataFrame({
        "identifier": [f"cities_{municipality_id}_trip_{i + 1}" for i in range(count)],
        "origin_x": x[origins], "origin_y": y[origins],
        "destination_x": x[destinations], "destination_y": y[destinations],
        "departure_time": departures,
    })
