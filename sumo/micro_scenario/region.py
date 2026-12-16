"""Read polygon boundaries and transform them into the full network coordinate frame."""

from pathlib import Path

from shapely import to_wkb

from sumo import default
from sumo.functions.config import tools as config_tools
from sumo.functions.cutter.tools import geometry_token, load_region
from scripts.monitoring import monitored
from sumo.functions.scenario.network.tools import read_network


def configure(context):
    config_tools.configure_network(context)
    context.config("sumo_region_geometry", default.sumo_region_geometry)
    context.config("sumo_region_layer", default.sumo_region_layer)
    context.config("sumo_region_crs", default.sumo_region_crs)
    context.config("sumo_network_crs", default.sumo_network_crs)
    if context.config("sumo_region_geometry") is None:
        raise ValueError(
            "Set sumo_region_geometry to a polygon file before running the cutter"
        )


@monitored
def execute(context):

    # Read the source polygon and use the network's projection and local offset.

    source = context.config("sumo_region_geometry")
    if source is None:
        raise ValueError(
            "Set sumo_region_geometry to a polygon file before running the cutter"
        )
    network = config_tools.network_path(context)
    region = load_region(
        source,
        context.config("sumo_region_layer"),
        read_network(network)["location"],
        context.config("sumo_region_crs"),
        context.config("sumo_network_crs"),
    )

    # Cache the combined polygon, retaining holes and disconnected polygon parts.

    output = Path(context.path()).resolve() / "region.network.wkb"
    output.write_bytes(to_wkb(region))
    return {
        "geometry": str(output),
        "source": str(Path(source).resolve()),
        "bounds": list(region.bounds),
    }


def validate(context):
    return geometry_token(context.config("sumo_region_geometry"))
