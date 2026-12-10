"""Assign authoritative facility links and commercial endpoints once."""
from dataclasses import replace
import numpy as np
import polars as pl
from scipy.spatial import cKDTree


class NearestPoints:
    """Index once, query in batches, and resolve equidistant points by input order."""

    def __init__(self, coordinates, threads=1):
        coordinates = np.asarray(coordinates, dtype=np.float64)
        if not len(coordinates) or not np.isfinite(coordinates).all():
            raise ValueError('Facility matching requires finite, nonempty candidate coordinates')
        # Collapse coincident points: directed parallel links and shared facilities
        # otherwise make every query look like a distance tie.
        points, self.rows = np.unique(coordinates, axis=0, return_index=True)
        self.tree = cKDTree(points)
        self.threads = threads

    def query(self, coordinates):
        coordinates = np.asarray(coordinates, dtype=np.float64)
        if not np.isfinite(coordinates).all():
            raise ValueError('Facility matching received nonfinite coordinates')
        output = np.empty(len(coordinates), dtype=np.int64)
        for start in range(0, len(coordinates), 65536):
            points = coordinates[start:start + 65536]
            if len(self.rows) == 1:
                output[start:start + len(points)] = self.rows[0]
                continue
            distances, indices = self.tree.query(points, k=2, workers=self.threads)
            nearest = self.rows[indices[:, 0]]
            tied = np.flatnonzero(distances[:, 0] == distances[:, 1])
            if len(tied):
                candidates = self.tree.query_ball_point(points[tied], np.nextafter(distances[tied, 0], np.inf),
                                                        workers=self.threads)
                for row, matches in zip(tied, candidates):
                    nearest[row] = self.rows[matches].min()
            output[start:start + len(points)] = nearest
        return output


def road_links(network):
    """Use link midpoints, as MATSim Link.getCoord(), rather than line distance."""
    links = pl.from_pandas(network.links[['link_id', 'from_node', 'to_node', 'modes']])
    links = links.with_columns(pl.col('link_id').cast(pl.String),
        pl.col('modes').str.split(',').list.eval(pl.element().str.strip_chars()).alias('allowed_modes'))
    nodes = pl.from_pandas(network.nodes[['node_id', 'x', 'y']]).with_columns(pl.col('node_id').cast(pl.String))
    for end in ('from', 'to'):
        links = links.with_columns(pl.col(end + '_node').cast(pl.String)).join(
            nodes.rename({'node_id': end + '_node', 'x': end + '_x', 'y': end + '_y'}),
            on=end + '_node', how='left', validate='m:1', maintain_order='left')
    attributes = network.link_attrs
    if not attributes.empty:
        highway = attributes.loc[attributes['name'].eq('osm:way:highway'), ['link_id', 'value']]
        values = pl.from_pandas(highway).select(pl.col('link_id').cast(pl.String),
                                               pl.col('value').cast(pl.String).alias('highway'))
        links = links.join(values, on='link_id', how='left', validate='1:1', maintain_order='left')
    else:
        links = links.with_columns(pl.lit(None, dtype=pl.String).alias('highway'))
    return links.select('link_id', 'allowed_modes', 'highway',
        ((pl.col('from_x') + pl.col('to_x')) / 2).alias('x'),
        ((pl.col('from_y') + pl.col('to_y')) / 2).alias('y')).sort('link_id')


def assign_facilities(facilities, links, threads=1):
    """Retain valid shared/border assignments; place missing ones like Java."""
    columns = [name for name in ('facility_id', 'x', 'y', 'link_id') if name in facilities.columns]
    frame = facilities.select(columns) if isinstance(facilities, pl.DataFrame) else pl.from_pandas(facilities[columns])
    if 'link_id' not in frame.columns:
        frame = frame.with_columns(pl.lit(None, dtype=pl.String).alias('link_id'))
    frame = frame.select(pl.col('facility_id').cast(pl.String), pl.col('x', 'y').cast(pl.Float64),
                         pl.col('link_id').cast(pl.String))
    if (frame['facility_id'].null_count() or frame['facility_id'].n_unique() != frame.height
            or frame.filter(~pl.all_horizontal(pl.col('x', 'y').is_finite()).fill_null(False)).height):
        raise ValueError('Facilities require unique IDs and finite coordinates')
    valid = links.filter(pl.col('allowed_modes').list.contains('car'))['link_id']
    retained = frame['link_id'].is_in(valid.implode()).fill_null(False).to_numpy()
    invalid = frame.filter(pl.col('link_id').is_not_null() & ~pl.col('link_id').is_in(valid.implode()))
    if invalid.height:
        raise ValueError(f"Facilities reference absent or forbidden car links: {invalid.head(10).to_dicts()}")
    if retained.all():
        return frame
    candidates = links.filter(pl.col('allowed_modes').list.contains('car')
        & ~pl.col('highway').fill_null('').str.contains('motorway|trunk|_link'))
    car = links.filter(pl.col('allowed_modes').list.contains('car'))
    if car['highway'].null_count() == car.height:
        raise ValueError('Facility placement requires osm:way:highway attributes on eligible road links')
    index = NearestPoints(candidates.select('x', 'y').to_numpy(), threads)
    rows = np.flatnonzero(~retained)
    matched = index.query(frame[rows].select('x', 'y').to_numpy())
    assignments = frame['link_id'].to_numpy().copy()
    assignments[rows] = candidates['link_id'].to_numpy()[matched]
    return frame.with_columns(pl.Series('link_id', assignments, dtype=pl.String))


def assign_freight(trips, facilities, links, threads=1):
    """Fill missing commercial endpoints using truck-compatible ordinary facilities."""
    eligible = links.filter(pl.col('allowed_modes').list.contains('truck'))
    candidates = facilities.filter(~pl.col('facility_id').str.starts_with('borderEndpoint:')).select('facility_id', pl.col('x').alias('facility_x'),
        pl.col('y').alias('facility_y'), 'link_id').join(
        eligible.select('link_id', 'x', 'y'), on='link_id', how='inner', validate='m:1').sort('facility_id')
    result = trips
    if not trips.is_empty():
        index = NearestPoints(candidates.select('x', 'y').to_numpy(), threads)
    for end in ('origin', 'destination'):
        key = end + '_facility_id'
        identifiers = trips[key].to_numpy().copy() if key in trips.columns else np.full(trips.height, None, dtype=object)
        missing = np.array([value is None for value in identifiers])
        if missing.any():
            identifiers[missing] = candidates['facility_id'].to_numpy()[
                index.query(trips.filter(pl.Series(missing)).select(end + '_x', end + '_y').to_numpy())]
        selected = pl.DataFrame({'facility_id': identifiers}, schema={'facility_id': pl.String}).join(
            candidates, on='facility_id', how='left', validate='m:1', maintain_order='left')
        if selected['link_id'].null_count():
            raise ValueError('Commercial activity references an absent or truck-incompatible facility')
        result = result.with_columns(selected['facility_id'].alias(end + '_facility_id'),
            selected['facility_x'].alias(end + '_x'), selected['facility_y'].alias(end + '_y'),
            selected['link_id'].alias(end + '_link_id'))
    return result


def assign_population(population, facilities, links, threads=1):
    """Expose the same facility/link assignments to every demand exporter."""
    from numbers import Real

    sites = facilities.set_index('facility_id')
    activities = population.activities.reset_index(drop=True)
    ids = activities.destination_id.map(lambda value: str(int(value)) if isinstance(value, Real) else str(value))
    home = ids.eq('-1')
    households = population.persons.set_index('person_id').household_id
    ids.loc[home] = activities.loc[home, 'person_id'].map(households).map(lambda value: f'home{int(value)}')
    activities['link_id'] = ids.map(sites.link_id)
    if activities.link_id.isna().any():
        raise ValueError('Prepared activities reference missing or unassigned facilities')

    updates = {'activities': activities}
    for kind in ('freight', 'lcv'):
        trips = getattr(population, kind + '_trips')
        if trips is None:
            continue
        matched = assign_freight(pl.from_pandas(trips), pl.from_pandas(facilities[['facility_id', 'x', 'y', 'link_id']]),
                                links, threads)
        updates[kind + '_trips'] = matched.to_pandas()
    return replace(population, **updates)


def trip_endpoints(trips, facilities):
    """Join canonical facility coordinates and links without doing any matching."""
    for end in ('origin', 'destination'):
        columns = [end + suffix for suffix in ('_x', '_y', '_link_id')]
        lookup = facilities.select(pl.col('facility_id').alias(end + '_facility_id'),
            pl.col('x').alias(end + '_x'), pl.col('y').alias(end + '_y'),
            pl.col('link_id').alias(end + '_link_id'))
        trips = trips.drop([column for column in columns if column in trips.columns]).join(
            lookup, on=end + '_facility_id', how='left', validate='m:1', maintain_order='left')
    if trips.filter(pl.any_horizontal(pl.col('origin_link_id', 'destination_link_id').is_null())).height:
        raise ValueError('Trips require valid prepared facility endpoints')
    return trips
