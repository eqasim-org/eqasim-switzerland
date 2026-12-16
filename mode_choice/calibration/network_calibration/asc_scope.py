"""A tour-coordinate view of immutable, person-batched route contributions."""
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse


class TourAscStore:
    """Replace only ASC grouping; retain trip routes, tour choice and batch order.

    The numerical calibration interface historically calls coordinates ``person``.
    This view supplies those same sparse arrays indexed by (person_id, tour_index).
    Physical person IDs remain in the underlying store. Derived grouping arrays
    are built once per assignment; no route parsing or synthesis is repeated.
    """

    asc_scope = 'tour'

    def __init__(self, store, network, *, sampled=False):
        self.source, self.directory = store, store.directory
        self.entries, self.keys, self.derived = {}, {}, {}
        divisor, counted_links = network['flow_divisor'].to_numpy(), network['weight'].to_numpy() > 0
        for path, entry in store.entries.items():
            trips = pl.read_parquet(path, columns=['person_id', 'tour_index']).with_columns(
                pl.col('person_id').cast(pl.String))
            if trips.null_count().sum_horizontal().item():
                raise ValueError('Tour ASC keys must be nonmissing')
            units = pl.struct('person_id', 'tour_index')
            indexed = trips.with_columns(units.rle_id().cast(pl.Int32).alias('_unit'))
            keys = indexed.unique('_unit', maintain_order=True).drop('_unit')
            if keys.unique().height != keys.height:
                raise ValueError('Tour ASC trips must be contiguous within each person/tour')
            self.keys[path] = keys
            self.entries[path] = {**entry, 'persons': keys.height}
            arrays = store.read(path)
            trip_unit = indexed['_unit'].to_numpy()
            if len(trip_unit) != len(arrays['trip_person']):
                raise ValueError('Tour ASC keys and routed trips are not aligned')
            people = store.person_ids(path).to_numpy()
            if not np.array_equal(people[arrays['trip_person']], trips['person_id'].to_numpy()):
                raise ValueError('Tour ASC person order disagrees with route contributions')
            available = arrays['available']
            counts = np.bincount(trip_unit[available], minlength=keys.height)
            pairs = pl.DataFrame({'unit': trip_unit[available], 'od': arrays['trip_od'][available]}).group_by(
                'unit', 'od').len().sort('unit', 'od')
            rows = pairs['unit'].to_numpy()
            derived = {'trip_person': trip_unit, 'person_trip_count': counts,
                       'person_od_rows': rows, 'person_od_cols': pairs['od'].to_numpy(),
                       'person_od_weights': pairs['len'].to_numpy() / counts[rows]}
            counted = counted_links[arrays['links']]
            derived['person_link_rows'] = np.unique(trip_unit[arrays['rows'][counted]])
            if sampled:
                # The sampled solver also needs each tour's summed station exposure.
                matrix = sparse.coo_matrix((arrays['passages'][counted]
                    * counts[trip_unit[arrays['rows'][counted]]] / divisor[arrays['links'][counted]],
                    (trip_unit[arrays['rows'][counted]], arrays['links'][counted])),
                    shape=(keys.height, network.height)).tocsr().tocoo()
                derived.update(person_link_rows=matrix.row, person_link_cols=matrix.col,
                               person_link_values=matrix.data)
            for array in derived.values():
                array.flags.writeable = False
            self.derived[path] = derived

    def read(self, path):
        key = Path(path).resolve()
        return {**self.source.read(key), **self.derived[key]}

    def person_ids(self, path):
        """Coordinate owners; several tours may belong to the same physical person."""
        return self.unit_keys(path)['person_id']

    def unit_keys(self, path):
        return self.keys[Path(path).resolve()]

    def validate_batch(self, path, prepared):
        key = Path(path).resolve()
        expected = pl.read_parquet(key, columns=['person_id', 'trip_index']).with_columns(pl.col('person_id').cast(pl.String))
        if not expected.equals(prepared.keys.with_columns(pl.col('person_id').cast(pl.String))):
            raise ValueError('Tour ASC trip keys and prepared choices disagree')
        units = self.derived[key]['trip_person']
        boundaries = np.r_[0, np.flatnonzero(np.diff(units)) + 1, len(units)]
        if not np.array_equal(boundaries, prepared.boundaries):
            raise ValueError('Tour ASC groups must match the complete mode-choice tours')

    def clear(self):
        self.source.clear()


def asc_filename(scope):
    return 'network_tour_ascs.parquet' if scope == 'tour' else 'network_person_ascs.parquet'


def asc_description(scope):
    return ('one value per person and tour, shared by that tour\'s car legs' if scope == 'tour'
            else 'one value per person, shared by all daily car legs')
