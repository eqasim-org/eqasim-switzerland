"""Cache an explicit assignment polygon or a buffer around the simulation region."""

from pathlib import Path

import geopandas as gpd
import shapely

from scripts.monitoring import monitored
from sumo import default
from sumo.functions.macro_scenario import assignment_area
from sumo.functions.cutter.tools import geometry_token


def configure(context):
    assignment_area.configure(context)
    context.config("sumo_region_geometry", default.sumo_region_geometry)
    context.config("sumo_region_layer", default.sumo_region_layer)
    context.config("sumo_region_crs", default.sumo_region_crs)
    context.config("sumo_assignment_region_geometry", default.sumo_assignment_region_geometry)
    context.config("sumo_assignment_region_layer", default.sumo_assignment_region_layer)
    if context.config("sumo_region_geometry") is None and context.config("sumo_assignment_region_geometry") is None:
        raise ValueError("Buffered assignment requires sumo_region_geometry")


@monitored
def execute(context):

    # Explicit assignment boundaries are used exactly; otherwise buffer the simulation region.

    explicit = context.config("sumo_assignment_region_geometry")
    filename = explicit or context.config("sumo_region_geometry")
    source_layer = context.config("sumo_assignment_region_layer") if explicit else context.config("sumo_region_layer")
    distance = 0 if explicit else context.config("sumo_assignment_buffer")
    source = gpd.read_file(filename, layer=source_layer)
    if source.crs is None:
        if context.config("sumo_region_crs") is None:
            raise ValueError("Assignment region needs a CRS or sumo_region_crs")
        source = source.set_crs(context.config("sumo_region_crs"))
    geometry = assignment_area.buffer_region(source.to_crs(2056).geometry, distance)
    cache = Path(context.path()).resolve()

    # Publish both the itinerary-clipping geometry and a portable network-cut layer.

    path = cache / "assignment.wkb"
    path.write_bytes(shapely.to_wkb(geometry))
    layer = cache / "assignment.gpkg"
    gpd.GeoDataFrame(geometry=[geometry], crs=2056).to_file(layer, driver="GPKG")
    return {"geometry": str(path), "crs": "EPSG:2056", "source": str(layer),
            "buffer_m": distance}


def validate(context):
    from sumo.functions.source import source_digest

    filename = context.config("sumo_assignment_region_geometry") or context.config("sumo_region_geometry")
    return [geometry_token(filename),
            source_digest("sumo.functions.macro_scenario.assignment_area")]
