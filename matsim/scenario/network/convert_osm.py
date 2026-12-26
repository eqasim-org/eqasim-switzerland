import os
import shutil
import hashlib
from pathlib import Path

from matsim.config.tools import parse_boolean
from matsim.scenario.network.utils.network_handler import NetworkHandler


def configure(context):
    context.stage("matsim.scenario.network.convert_osm_pt2matsim")
    context.stage("matsim.scenario.network.convert_pt_schedule")
    context.stage("data.spatial.municipality_types") # used in speed correction
    context.stage("data.spatial.municipalities") # used in speed correction
    context.stage("data.spatial.city_centers") # endpoint-based penalty features
    context.stage("data.spatial.swiss_border") # used in speed correction and geographic toll exclusion
    context.stage("calibration.road_regions.penalty_calibration")
    context.stage("calibration.road_regions.freespeed_calibration")
    context.stage("data.spatial.simulation_region")
    
    context.config("data_path")
    context.config("osm_file", "switzerland-latest.osm.gz")
    context.config("border_offset", 50000)
    context.config("correct_links_capacity", True)
    context.config("correct_capacities_from_manual_list", True)
    context.config("minimum_speed", 1.0) #in km/h
    context.config("input_downsampling")
    context.config("add_traffic_lights", True)
    if context.config("add_traffic_lights"):
        context.stage("data.osm.traffic_lights")
    context.config("assign_elevations", True)
    context.config("simplify_network_in_eqasim", True)
    context.config("only_important_roads_outside_border", True)
    context.config("protect_bus_corridors", True)
    if _protect_bus_corridors(context):
        context.stage("matsim.scenario.network.bus_corridors")
    # Register the buffer on the stage so Synpp invalidates older 2 km networks.
    context.config("minor_road_border_buffer", 5000.0)
    # only if simplify network is true
    context.config("remove_network_loops", True)
    context.config("remove_replicate_links", False)
    context.config("remove_nodes_with_no_intersection", True)
    context.config("correct_speed", True)
    context.config("ensure_network_connectivity", True)
    # correct speed for uphill links only
    context.config("correct_speed_uphill", True)
    context.config("adjust_speed_straightness", True) # if true, it is triggered only if elevation is assigned
    context.config("adjust_speed_mountain_links", True) # if true, it is triggered only if elevation is assigned
    context.config("max_gradient_threshold", 0.1) # in percentage (10% = 0.1)
    context.config("speed_factor_uphill", 0.9) 
    # reduce capacity outside border
    context.config("capacity_factor_outside_border", 0.5)
    # whether to route the bike in the network or not
    context.config("route_bike", True)
    # Whether network nodes close to PT stops are protected from being merged away
    # by remove_nodes_with_no_intersection (only relevant if that option is true).
    context.config("protect_pt_stop_nodes", True)
    # Radius (in meters) around a PT stop within which a network node is protected.
    context.config("network_stop_protection_radius", 100.0)
    # Tolls: French extracts are filtered again geographically in NetworkHandler.
    context.stage("data.tolls.osm_links")
    context.config("include_tolls", True)
    context.config("average_tolls_prices_per_km", default = 0.12)
    context.config("only_french_tolls", True)

    # we include the network of this region, i don't know if this is the right config param to use, to check later!
    context.config("cross_border_exclude_shapefiles", default=None)
    context.config("include_external_population", default = True)


def execute(context):
    # Process a local network, preserving crossBorderSelectionCapacity before
    # the sampling-dependent short-link uplift for downstream crossing weights.
    network_path, detailed_network_file = context.stage("matsim.scenario.network.convert_osm_pt2matsim")

    # Work on a local copy: NetworkHandler merges/filters its geometries along
    # with the links and saves the matching export here for the PT mapper.
    detailed_network_path = "%s/detailed_network.csv" % context.path()
    if os.path.exists(detailed_network_file):
        shutil.copy(detailed_network_file, detailed_network_path)

    schedule_path = context.stage("matsim.scenario.network.convert_pt_schedule")["schedule"]

    bus_corridors = context.stage("matsim.scenario.network.bus_corridors") if _protect_bus_corridors(context) else set()

    network_pickle = "%s/network.pkl" % context.path() # faster to read if we need it in the pipeline, it should be read from this file from now on
    path_to_border_crossing_links = "%s/border_crossing_links.parquet" % context.path()

    return NetworkHandler(context, network_path, detailed_network_path,
                          schedule_path = schedule_path, bus_corridors=bus_corridors,
                          path_to_border_crossing_links = path_to_border_crossing_links
                          ).process_network(save_as_pickle = True, network_pickle = network_pickle)


def _protect_bus_corridors(context):
    return (parse_boolean(context.config("only_important_roads_outside_border"), "only_important_roads_outside_border")
            and parse_boolean(context.config("protect_bus_corridors"), "protect_bus_corridors"))


def validate(context):
    """Include imported network/geometry helpers in conversion cache validation."""
    digest = hashlib.sha256()
    for name in ("network_handler.py", "network_attribute_assigner.py", "link_geometry.py", "border_crossings.py",
                 "network_cleaner.py", "cleaning_audit.py", "connectivity.py",
                 "region_parameters.py", "routing_penalty.py", "speed_factors.py", "traffic_light_matcher.py"):
        digest.update((Path(__file__).parent / "utils" / name).read_bytes())
    return digest.hexdigest()
