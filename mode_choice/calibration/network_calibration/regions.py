"""Nested H3 OD regions, computed once in geographic coordinates."""
from functools import lru_cache

import h3.api.numpy_int as h3
import numpy as np
import polars as pl
from pyproj import Transformer

H3_COLUMNS = ('origin_h3', 'destination_h3')


class H3Regions:
    """Index finest cells once, then use exact logical H3 parents for coarsening.

    LV95 coordinates are transformed with always_xy before calling H3's lat/lng
    API. The bounded cache reuses frequent activity coordinates across batches.
    Geometric borders of H3 parent/children are only approximately nested; the
    logical parent hierarchy used by calibration is exact.
    """

    def __init__(self, resolutions):
        self.resolutions = tuple(resolutions)
        self.transformer = Transformer.from_crs(2056, 4326, always_xy=True)
        self._cell = lru_cache(maxsize=200_000)(
            lambda lat, lon: int(h3.latlng_to_cell(lat, lon, self.resolutions[-1])))

    def cells(self, x, y):
        x, y = np.asarray(x), np.asarray(y)
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError('H3 regions require finite LV95 coordinates')
        lon, lat = self.transformer.transform(x, y, errcheck=True)
        return np.fromiter((self._cell(float(a), float(b)) for a, b in zip(lat, lon)), dtype=np.uint64, count=len(x))

    def hierarchy(self, finest):
        """Return a table and a finest-to-parent OD map for every configured level."""
        result = []
        for resolution in self.resolutions:
            columns = {}
            for name in H3_COLUMNS:
                values = finest[name]
                cells = values.unique().sort().to_numpy()
                parents = np.fromiter((h3.cell_to_parent(int(cell), resolution) for cell in cells),
                                       dtype=np.uint64, count=len(cells))
                columns[name] = values.replace_strict(dict(zip(map(int, cells), map(int, parents))), return_dtype=pl.UInt64)
            parent = pl.DataFrame(columns)
            groups = parent.unique().sort(H3_COLUMNS).with_row_index('od_index')
            mapping = parent.join(groups, on=list(H3_COLUMNS), how='left', validate='m:1',
                                  maintain_order='left')['od_index'].to_numpy()
            result.append((resolution, groups, mapping))
        return result
