"""Named region schema shared with eqasim's RegionTable (EPSG:2056)."""
import hashlib
from io import StringIO
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import make_valid
from shapely.geometry import MultiPolygon
from shapely.ops import unary_union
from shapely import wkt

from data.spatial.utils import read_outside_region

ROADS = ("motorway", "primary", "secondary", "tertiary", "residential")


def read(path, kind):
    path = Path(path)
    if path.suffix.lower() in {".parquet", ".geoparquet"}:
        table = gpd.read_parquet(path)
    elif path.suffix.lower() == ".gpkg":
        table = gpd.read_file(path)
    else:
        raise ValueError(f"Expected a GeoPackage or GeoParquet region table: {path}")
    if table.geometry.notna().any() and table.crs is None:
        raise ValueError("Region polygons require a CRS")
    table = table.to_crs(2056) if table.geometry.notna().any() else table.set_crs(2056, allow_override=True)
    validate_table(table, kind)
    return table


def read_embedded_table(text):
    """Ignore padding around embedded column names and string values."""
    table = pd.read_csv(StringIO(text), skipinitialspace=True)
    table.columns = table.columns.str.strip()
    for column in table:
        if pd.api.types.is_string_dtype(table[column]):
            table[column] = table[column].str.strip()
    return table


def build_regions(context, source, region_order):
    """Use default-value row order, with each later region cutting earlier ones."""
    source = source.reset_index(drop=True).copy()
    geometries = list(gpd.GeoSeries(
        [polygonal(wkt.loads(value)) for value in source.WKT], crs=4326).to_crs(2056))
    outside = context.config("cross_border_exclude_shapefiles")
    if outside is not None and context.config("include_external_population"):
        external = read_outside_region(outside).to_crs(2056)
        france = polygonal(unary_union([polygonal(g) for g in external.geometry]))
        if not france.is_empty:
            geometries.append(france)
            source = pd.concat([source, pd.DataFrame({"nom": ["France"], "description": ["Cross-border region"]})], ignore_index=True)

    # Order every polygon, including France, by the embedded values table.

    positions = pd.Index(region_order).get_indexer(source.nom)
    if (positions < 0).any():
        missing = source.loc[positions < 0, "nom"].tolist()
        raise ValueError(f"Regions missing from DEFAULT_VALUES: {missing}")
    indices = np.argsort(positions, kind="stable")
    source = source.iloc[indices].reset_index(drop=True)
    geometries = [geometries[index] for index in indices]

    # Keep later polygons intact while cutting their area out of earlier ones.

    disjoint = []
    for geometry in geometries:
        disjoint = [polygonal(previous.difference(geometry)) for previous in disjoint]
        disjoint.append(geometry)
    table = gpd.GeoDataFrame({"name": source.nom, "description": source.description.fillna("")}, geometry=disjoint, crs=2056)
    table = table.loc[~table.geometry.is_empty].reset_index(drop=True)
    table = pd.concat([gpd.GeoDataFrame({"name": ["global"], "description": ["Outside named regions and sparse-group fallback"]}, geometry=[None], crs=2056), table], ignore_index=True)
    return table


def polygonal(geometry):
    geometry = make_valid(geometry)
    if geometry.geom_type in {"Polygon", "MultiPolygon"}:
        return geometry
    parts = []
    for part in getattr(geometry, "geoms", []):
        result = polygonal(part)
        if not result.is_empty:
            parts.extend(result.geoms if result.geom_type == "MultiPolygon" else [result])
    return MultiPolygon(parts)


def validate_table(table, kind):
    if "name" not in table or table.name.duplicated().any():
        raise ValueError("Region names must be unique")
    if "global" not in set(table.name):
        raise ValueError("Region table must include a global row with null geometry")
    for row in table.itertuples():
        if not isinstance(row.name, str) or not row.name.strip() or row.name != row.name.strip() or any(c in row.name for c in ';\n\r'):
            raise ValueError(f"Invalid region name: {row.name!r}")
        geometry = row.geometry
        if row.name == "global":
            if geometry is not None:
                raise ValueError("global must have null geometry")
        elif geometry is None or geometry.is_empty or not geometry.is_valid or geometry.geom_type not in {"Polygon", "MultiPolygon"}:
            raise ValueError(f"Valid polygon required for {row.name}")
    if table.geometry.notna().any() and table.crs is None:
        raise ValueError("Region polygons require a CRS")
    # Require explicit values and bounds so both consumers have identical defaults.
    for road in ROADS:
        fields = [road, f"{road}_min", f"{road}_max"]
        if any(field not in table for field in fields):
            raise ValueError(f"Missing value/bounds columns for {road}")
        value, low, high = (pd.to_numeric(table[field], errors="raise").to_numpy(dtype=float) for field in fields)
        if kind == "freespeed" and ((low <= 0).any() or (value <= 0).any()):
            raise ValueError(f"Invalid freespeed values/bounds for {road}")
        if not np.isfinite([value, low, high]).all() or (low > high).any() or (low <= -1).any() or (value <= -1).any():
            raise ValueError(f"Invalid values/bounds for {road}")
    polygons = table[table.name != "global"]
    for i, geometry in enumerate(polygons.geometry):
        candidates = polygons.sindex.query(geometry, predicate="intersects")
        # Allow tiny floating point slivers after GPKG round trips.
        if any(j > i and geometry.intersection(polygons.geometry.iloc[j]).area > 1e-4 for j in candidates):
            raise ValueError("Region polygon interiors overlap")


def fingerprint(context, kind, stage_file):
    """Invalidate caches for shared helpers, embedded defaults and supplied files."""
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(Path(stage_file).read_bytes())
    for source in (context.config(f"network_regions.{kind}_file"), context.config("cross_border_exclude_shapefiles")):
        if source:
            # Outside-region inputs can also be lists; include each file's identity.
            for path in source if isinstance(source, (list, tuple)) else [source]:
                path = Path(path)
                digest.update(str(path.resolve()).encode())
                if path.suffix.lower() == ".shp":
                    for part in sorted(path.parent.glob(path.stem + ".*")):
                        digest.update(part.name.encode())
                        digest.update(part.read_bytes())
                else:
                    digest.update(path.read_bytes())
    return digest.hexdigest()
