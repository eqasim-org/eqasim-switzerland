"""Shared cross-border corrections consumed by every prepared-demand table."""
from pathlib import Path
import hashlib

from data.cross_border.count_assignment_inputs import configure_reference
from data.cross_border.car_targets import DEFAULT_CAR_CROSSING_TARGETS


def configure(context):
    for name in ("population", "facilities", "households", "vehicles"):
        context.stage(f"synthesis.prepared.crossborder.source_{name}")
    context.stage("matsim.scenario.network.final")
    context.stage("data.spatial.swiss_border")
    configure_reference(context)
    context.config("cross_border_route_repair", True)
    context.config("include_cross_border", False)
    context.config("cross_border_boundary_endpoints", True)
    context.config("cross_border_gotthard_transit_target", 5013 if context.config("include_cross_border")
                   and context.config("cross_border_boundary_endpoints") else None)
    context.config("cross_border_car_crossing_targets", DEFAULT_CAR_CROSSING_TARGETS)
    context.config("threads", volatile=True)
    context.config("java_memory", "50G", volatile=True)
    context.config("random_seed")
    context.config("input_downsampling")
    context.config("network_calibration.disutilities_code_version", "v1")
    context.stage("matsim.runtime.eqasim")
    context.stage("matsim.runtime.java")
    context.stage("matsim.config.config")
    context.stage("calibration.pt_routing.pt_routing_parameters")
    context.stage("data.pt_pricing.pt_pricing")
    context.stage("dmc.parameter_files")
    context.stage("calibration.road_regions.penalty_calibration")
    context.stage("calibration.road_regions.freespeed_calibration")
    if context.config("cross_border_route_repair"):
        context.stage("data.cross_border.road_candidates")
    if context.config("include_cross_border"):
        for name in ("destinations", "population", "generate_cross_border_traffic"):
            context.stage("data.cross_border." + name)
        if context.config("cross_border_boundary_endpoints"):
            context.stage("data.cross_border.through_crossings")
            if context.config("cross_border_route_repair"):
                context.stage("data.cross_border.sample")
    if context.config("cross_border_gotthard_transit_target") is not None:
        if not context.config("include_cross_border") or not context.config("cross_border_boundary_endpoints"):
            raise ValueError("Gotthard transit calibration requires foreign cross-border demand and boundary endpoints")
        context.stage("data.cross_border.interview_places")


def execute(context):

    # Load original tables; none of these upstream bundles may be mutated.

    source = {name: context.stage(f"synthesis.prepared.crossborder.source_{name}")
              for name in ("population", "facilities", "households", "vehicles")}

    # Assign facility links, correct crossings and balance complete journeys.

    from .processing import process
    return dict(process(context, source), diagnostics=context.path())


def validate(context):
    from matsim.simulation import cross_border_links, border_route_choice, border_road_matching, gotthard_transit
    from synthesis.prepared import facility_matching
    from matsim.scenario import population as population_writer, households as household_writer, vehicles as vehicle_writer
    import matsim.writers as xml_writers
    from matsim.config import config as shared_config, tools
    from . import processing, bridge, updates, route_export, endpoints
    digest = hashlib.sha256()
    for module in (processing, bridge, updates, route_export, cross_border_links, endpoints, facility_matching,
                   border_route_choice, border_road_matching, gotthard_transit, population_writer,
                   household_writer, vehicle_writer, xml_writers, shared_config, tools):
        digest.update(Path(module.__file__).read_bytes())
    digest.update(Path(border_route_choice.__file__).with_name("BorderRouteQueries.java").read_bytes())
    return digest.hexdigest()
