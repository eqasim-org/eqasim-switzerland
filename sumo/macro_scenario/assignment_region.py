"""Cache a metric buffer around the final simulation region."""

from pathlib import Path

import geopandas as gpd
import shapely

from scripts.monitoring import monitored
from sumo.functions.macro_scenario import assignment_area
from sumo.functions.cutter.tools import geometry_token


def configure(context):
    assignment_area.configure(context)
    context.config("sumo_region_geometry", None)
    context.config("sumo_region_layer", None)
    context.config("sumo_region_crs", None)
    if context.config("sumo_region_geometry") is None:
        raise ValueError("Buffered assignment requires sumo_region_geometry")


@monitored
def execute(context):

    # Buffer polygons in metres, independently of the SUMO network's local offset.

    source = gpd.read_file(context.config("sumo_region_geometry"), layer=context.config("sumo_region_layer"))
    if source.crs is None:
        if context.config("sumo_region_crs") is None:
            raise ValueError("Assignment region needs a CRS or sumo_region_crs")
        source = source.set_crs(context.config("sumo_region_crs"))
    geometry = assignment_area.buffer_region(source.to_crs(2056).geometry, context.config("sumo_assignment_buffer"))
    cache = Path(context.path()).resolve()

    # Publish both the itinerary-clipping geometry and a portable network-cut layer.

    path = cache / "assignment.wkb"
    path.write_bytes(shapely.to_wkb(geometry))
    layer = cache / "assignment.gpkg"
    gpd.GeoDataFrame(geometry=[geometry], crs=2056).to_file(layer, driver="GPKG")
    return {"geometry": str(path), "crs": "EPSG:2056", "source": str(layer),
            "buffer_m": context.config("sumo_assignment_buffer")}


def validate(context):
    from sumo.functions.source import source_digest

    return [geometry_token(context.config("sumo_region_geometry")),
            source_digest("sumo.functions.macro_scenario.assignment_area")]
