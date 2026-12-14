"""Extract traffic-signal nodes and their original OSM way order."""
import json
import logging
from pathlib import Path

import geopandas as gpd
from lxml import etree
import osmium
import pandas as pd
from xopen import xopen

logger = logging.getLogger(__name__)
SIGNAL_ROAD_MODES = frozenset({"car", "bus"})


def configure(context):
    context.config("add_traffic_lights", True)
    if context.config("add_traffic_lights"):
        context.stage("data.osm.clean")
        context.stage("matsim.scenario.network.convert_osm_pt2matsim")


def execute(context):

    # Read the same merged and corrected extract used by the network converter.

    if not context.config("add_traffic_lights"):
        return
    network_path, _ = context.stage("matsim.scenario.network.convert_osm_pt2matsim")
    signals, ways = read_signals(context.stage("data.osm.clean"), road_way_ids(network_path))

    # Write one point per signal and keep the node order of its car or bus ways.

    output = Path(context.path())
    signals.to_file(output / "traffic_lights.gpkg", layer="signals", index=False)
    (output / "signal_ways.json").write_text(json.dumps(ways), encoding="utf-8")
    logger.info("Extracted %d OSM signal nodes and %d associated car or bus ways.", len(signals), len(ways))
    return {"signals": str(output / "traffic_lights.gpkg"), "ways": str(output / "signal_ways.json")}


def road_way_ids(network_path):
    """Use pt2matsim's car and bus access as the source of eligible OSM ways."""
    ways = set()
    with xopen(network_path, "rb") as stream:
        for _, element in etree.iterparse(stream, tag=("node", "link"), resolve_entities=False,
                                          no_network=True, huge_tree=True):
            if element.tag == "link" and SIGNAL_ROAD_MODES.intersection(element.get("modes", "").split(",")):
                way_id = element.findtext("attributes/attribute[@name='osm:way:id']")
                if way_id:
                    ways.add(way_id)
            element.getparent().remove(element)
    return ways


def read_signals(osm_path, road_ways):
    rows, ways, eligible_nodes = {}, {}, set()

    # Scan nodes first, including when an XML input groups objects differently.

    for node in osmium.FileProcessor(str(osm_path), entities=osmium.osm.NODE):
        if node.tags.get("highway") == "traffic_signals" and node.location.valid():
            rows[node.id] = {
                "node_id": str(node.id),
                "direction": node.tags.get("traffic_signals:direction") or node.tags.get("direction"),
                "x": node.location.lon,
                "y": node.location.lat,
            }

    if rows:
        for way in osmium.FileProcessor(str(osm_path), entities=osmium.osm.WAY):
            way_id = str(way.id)
            if way_id not in road_ways:
                continue
            refs = [node.ref for node in way.nodes]
            signal_ids = rows.keys() & refs
            if not signal_ids:
                continue
            ways[way_id] = refs
            eligible_nodes.update(signal_ids)

    points = pd.DataFrame((row for node_id, row in rows.items() if node_id in eligible_nodes),
                          columns=["node_id", "direction", "x", "y"])
    signals = gpd.GeoDataFrame(points[["node_id", "direction"]],
                               geometry=gpd.points_from_xy(points.x, points.y), crs=4326)
    return signals.to_crs(2056), ways
