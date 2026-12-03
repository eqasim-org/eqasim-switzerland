"""Select home cantons whose areas are substantially retained by a regional cut."""
import geopandas as gpd
from shapely import make_valid


def canton_area_coverage(extent, cantons):
    """Return covered area / full canton area, using EPSG:2056 and dissolved names."""
    if extent.crs is None or cantons.crs is None:
        raise ValueError("Cut extent and canton geometries must declare a CRS")
    boundary = extent.to_crs(2056).geometry.map(make_valid).union_all()
    regions = cantons[["canton_name_en", "geometry"]].to_crs(2056).copy()
    regions.geometry = regions.geometry.map(make_valid)
    regions = regions.dissolve(by="canton_name_en")
    if regions.geometry.is_empty.any() or regions.geometry.isna().any() or (regions.area <= 0).any():
        raise ValueError("Cantons require nonempty polygon areas")
    return (regions.geometry.intersection(boundary).area / regions.area).sort_index()


def regional_calibration_cantons(context):
    """Keep cantons with strictly more than 40% of their area inside extent_path.

    data.spatial.cantons supplies the optional French canton only when the
    external population is enabled; it follows the same area rule as Swiss ones.
    """
    extent = gpd.read_file(context.config("extent_path"))
    coverage = canton_area_coverage(extent, context.stage("data.spatial.cantons"))
    selected = coverage.index[coverage > 0.4].tolist()
    if not selected:
        raise ValueError("No canton has more than 40% of its area inside extent_path")
    return selected
