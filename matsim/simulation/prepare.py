import shutil
import os.path
import hashlib
from pathlib import Path

import matsim.runtime.eqasim as eqasim
from matsim.config import config as shared_config
from matsim.simulation.cross_border_links import patch_directional_border_links
from matsim.simulation.border_endpoints import patch_border_endpoints
from matsim.simulation.border_route_choice import repair_grouped_crossings
from matsim.simulation import gotthard_transit

import matsim.config.tools as config_tools
from mode_choice.routing import options as routing_options
from mode_choice.routing.eqasim import exports as routing_exports

from data.cross_border.count_assignment_inputs import configure_reference, assigned_reference


def configure(context):
    context.stage("matsim.config.config")
    context.stage("matsim.runtime.java")
    context.stage("matsim.runtime.eqasim")
        
    context.stage("matsim.scenario.population")
    context.stage("matsim.scenario.households")
    context.stage("matsim.scenario.vehicles")

    context.stage("matsim.scenario.facilities")
    context.stage("matsim.scenario.network.pt")

    context.stage("data.pt_pricing.pt_pricing")
    context.stage("calibration.pt_routing.pt_routing_parameters")
        
    context.stage("data.microcensus.shares")
    context.stage("dmc.parameter_files")

    context.config("input_downsampling")
    context.config("threads", volatile=True)
    context.config("java_memory", "50G", volatile=True)
    context.config("random_seed")
    context.config("use_vdf", False)
    context.config("export_detailed_network", True)
    context.config("last_iteration", 140)
    context.config("calibrate_alphas_in_matsim", True)
    context.config("alphaCalibration.level", 'canton')
    context.config("calibrate_betas_in_matsim", False)
    context.config("activate_traffic_light_delays", True)
    context.config("activate_unsignalized_intersections_delays", True)
    context.config("correct_links_capacity", True)
    context.config("minimum_speed", 1.0)
    context.config("preventwaitingtoentertraffic", False)
    context.config("writeexperiencedplans", False)
    
    context.config("output_prefix", "switzerland_")
    context.config("useScheduleBasedTransport", default = False)
    context.config("route_bike", True)
    context.config("enable_mode_choice", False)
    if context.config("enable_mode_choice"):
        routing_options.configure(context)
        if context.config("route_population_once"):
            routing_exports.configure(context)
    context.config("include_cross_border", default=False)
    configure_reference(context)
    context.stage("data.spatial.swiss_border")
    context.config("cross_border_route_repair", True)
    if context.config("cross_border_route_repair"):
        context.stage("data.cross_border.road_candidates")

    if context.config("include_cross_border"):
        context.stage("data.cross_border.destinations")
        context.config("cross_border_boundary_endpoints", True)
        if context.config("cross_border_boundary_endpoints"):
            context.stage("data.cross_border.through_crossings")
            context.stage("data.cross_border.population")
            context.stage("data.cross_border.generate_cross_border_traffic")
            if context.config("cross_border_route_repair"):
                context.stage("data.cross_border.sample")

    if context.config("cross_border_gotthard_transit_target", None) is not None:
        if not context.config("include_cross_border") or not context.config("cross_border_boundary_endpoints"):
            raise ValueError("Gotthard transit calibration requires foreign cross-border demand and boundary endpoints")
        context.stage("data.cross_border.interview_places")
        context.config("cross_border_car_crossing_targets", None)

    # network calibration
    context.config("network_calibration.activate", default=True)
    context.config("network_calibration.calibrate_disutilities", default=True)
    version = context.config("network_calibration.disutilities_code_version", default="v1")
    if version not in ("v1", "v2"):
        raise ValueError("network_calibration.disutilities_code_version must be v1 or v2")
    context.config("network_calibration.calibrate_freespeed", default=True)
    context.config("network_calibration.calibrate_agents_ascs", default=True)
    context.config("network_calibration.calibrate_subpopulations", default=True)

    context.stage("calibration.road_regions.penalty_calibration")
    context.stage("calibration.road_regions.freespeed_calibration")

    need_counts = config_tools.need_counts_file(context)
    if context.config("network_calibration.activate") and need_counts:
        context.stage("analysis.counts.target")

        
    
    if context.config("network_calibration.activate") and context.config("network_calibration.calibrate_freespeed"):
        context.stage("analysis.travel_times.APIs.target")



def execute(context):

    # Copy shared scenario inputs into this stage before preparing them.


    transit_vehicles_input_path  = context.stage("matsim.scenario.network.pt")["vehicles"]
    transit_vehicles_output_path = "%s/%stransit_vehicles.xml.gz" % (context.path(), context.config("output_prefix"))

    sample_size     = context.config("input_downsampling")

    if context.config("input_downsampling") < 1.0 and not context.config("useScheduleBasedTransport"):
        config_tools.modify_PCEs(transit_vehicles_input_path, transit_vehicles_output_path, sample_size)

    else:
        shutil.copyfile(transit_vehicles_input_path, transit_vehicles_output_path)


    vehicles_input_path = context.stage("matsim.scenario.vehicles")
    vehicles_output_path = "%s/%svehicles.xml.gz" % (context.path(), context.config("output_prefix"))
    shutil.copyfile(vehicles_input_path, vehicles_output_path)

    households_input_path = context.stage("matsim.scenario.households")
    households_output_path = "%s/%shouseholds.xml.gz" % (context.path(), context.config("output_prefix"))
    shutil.copyfile(households_input_path, households_output_path)

    # PT pricing

    sbb_path, zones_path, pricing_path = context.stage("data.pt_pricing.pt_pricing")

    sbb_output_path =  f"{context.path()}/SBB_all_distances.csv" 
    shutil.copy(sbb_path, sbb_output_path)

    zones_output_path =  f"{context.path()}/gtfs_zones.csv" 
    shutil.copy(zones_path, zones_output_path)

    pricing_output_path =  f"{context.path()}/pricingDescription.xml" 
    shutil.copy(pricing_path, pricing_output_path)

    # copy the mode shares        

    global_shares_path, cantonal_shares_path = context.stage("data.microcensus.shares")
    shutil.copyfile(global_shares_path, 
                    "%s/%sglobal_mode_shares.csv" % (context.path(), context.config("output_prefix")))
    shutil.copyfile(cantonal_shares_path, 
                    "%s/%scantonal_mode_shares.csv" % (context.path(), context.config("output_prefix")))
    
    # copy the mode choice params

    mode_params_path, cost_params_path = context.stage("dmc.parameter_files")
    mode_parameters_path = "%s/dmc_parameters.yml" % context.path()
    cost_parameters_path = "%s/cost_parameters.yml" % context.path()
    shutil.copy(mode_params_path, mode_parameters_path)
    shutil.copy(cost_params_path, cost_parameters_path)

    if context.config("export_detailed_network"):
        shutil.copyfile(
            context.stage("matsim.scenario.network.pt")["geometry"],
            "%s/%sdetailed_network.csv" % (context.path(), context.config("output_prefix")),
        )

    # Prepare facilities, population and network.

    facilities_input_path = context.stage("matsim.scenario.facilities")
    facilities_output_path = "%sfacilities.xml.gz" % context.config("output_prefix")
    
    population_input_path = context.stage("matsim.scenario.population")
    population_prepared_path = "prepared_population.xml.gz"
    
    network_input_path = context.stage("matsim.scenario.network.pt")["network"]
    network_output_path = "%snetwork.xml.gz" % context.config("output_prefix")

    # Call the basic preparation script

    eqasim.run(context, "org.eqasim.core.scenario.preparation.RunPreparation", [
        "--input-facilities-path", facilities_input_path,
        "--output-facilities-path", facilities_output_path,
        "--input-population-path", population_input_path,
        "--output-population-path", population_prepared_path,
        "--input-network-path", network_input_path,
        "--output-network-path", network_output_path,
        "--threads", context.config("threads")
    ])
    
    assert os.path.exists("%s/%sfacilities.xml.gz" % (context.path(), context.config("output_prefix")))
    assert os.path.exists("%s/prepared_population.xml.gz" % context.path())
    assert os.path.exists("%s/%snetwork.xml.gz" % (context.path(), context.config("output_prefix")))

    # Java assigns facility links by nearest coordinate only. For directional
    # cross-border facilities we patch the prepared files in Python so entry and
    # exit activities use opposite one-way links before the population is routed.

    cross_border_destinations = None
    if context.config("include_cross_border"):
        cross_border_destinations = context.stage("data.cross_border.destinations")

    border_links = patch_directional_border_links(
        cross_border_destinations,
        assigned_reference(context),
        context.stage("data.spatial.swiss_border"),
        "%s/%snetwork.xml.gz" % (context.path(), context.config("output_prefix")),
        "%s/%sfacilities.xml.gz" % (context.path(), context.config("output_prefix")),
        "%s/prepared_population.xml.gz" % context.path(),
        max_workers=context.config("threads"),
        geometry_path=context.stage("matsim.scenario.network.pt")["geometry"],
        context=context,
    )

    # Repair ambiguous grouped crossings using the actual Swiss activity links.
    # Keep these overrides local: upstream demand and facility caches are shared.
    # Foreign repairs require boundary endpoints, which align their approach with
    # the new crossing. Without them, only the Swiss one-way plans are repaired.

    if context.config("cross_border_route_repair"):
        repair_foreign = (context.config("include_cross_border")
                          and context.config("cross_border_boundary_endpoints"))
        repaired_destinations = repair_grouped_crossings(
            context, Path(context.path()) / network_output_path,
            Path(context.path()) / population_prepared_path,
            Path(context.path()) / facilities_output_path,
            context.stage("matsim.scenario.network.pt")["geometry"], border_links,
            destinations=cross_border_destinations if repair_foreign else None)
        if repair_foreign:
            cross_border_destinations = repaired_destinations

    # Replace foreign car visitors' and transit agents' approaches only after their
    # surveyed crossings have received directional links on the prepared network.
    # Give only these terminal buffers generous flow/storage capacity; the real
    # crossing links retain their capacity and remain the physical bottlenecks.

    boundary_endpoint_count = 0
    if context.config("include_cross_border") and context.config("cross_border_boundary_endpoints"):
        routing_config = config_tools.get_module(
            config_tools.read_config(context.stage("matsim.config.config")), "routing")
        network_modes = config_tools.get_param("networkModes", routing_config)
        network_modes = (network_modes.get("value") if network_modes is not None else "car")
        boundary_endpoint_count = patch_border_endpoints(
            cross_border_destinations,
            context.stage("data.cross_border.population"),
            context.stage("data.cross_border.generate_cross_border_traffic")[0],
            border_links,
            context.stage("data.spatial.swiss_border"),
            Path(context.path()) / network_output_path,
            Path(context.path()) / population_prepared_path,
            (Path(context.path()) / (context.config("output_prefix") + "detailed_network.csv")
             if context.config("export_detailed_network") else None),
            context=context,
            facilities_path=Path(context.path()) / facilities_output_path,
            network_modes=[mode.strip() for mode in network_modes.split(",") if mode.strip()],
            through_crossings=context.stage("data.cross_border.through_crossings"),
        )

    # Copy the shared config before applying this scenario's local settings.

    config_path = "%sconfig.xml" % context.config("output_prefix")
    local_config_path = os.path.join(context.path(), config_path)
    config_tools.copy_config(context.stage("matsim.config.config"), local_config_path)

    # Select the penalty implementation before routing; retain it in the exported config.

    config_tools.change_params(local_config_path, {
        "eqasim:networkParameters.costCalibration.version":
            context.config("network_calibration.disutilities_code_version"),
    }, create=True)

    shared_config.adapt_for_routing(context, local_config_path, local=True)

    # Keep calibration inputs portable before routing, using the shared copier.
    config_tools.change_params(local_config_path,
        config_tools.copy_network_calibration_files(context), create=True)

    # Calculate the stop categories

    transit_schedule_input_path = context.stage("matsim.scenario.network.pt")["schedule"]
    transit_schedule_output_path = "%stransit_schedule.xml.gz" % context.config("output_prefix")

    eqasim.run(context, "org.eqasim.switzerland.ch.scenario.RunCalculateStopCategories", [
        "--input-path", transit_schedule_input_path,
        "--output-path", transit_schedule_output_path,
    ])
    
    assert os.path.exists("%s/%stransit_schedule.xml.gz" % (context.path(), context.config("output_prefix")))


    # The real road network was checked before adding the boundary terminals.
    # MATSim's default check would remove these intentional one-way sources and
    # sinks, then abort. Keep this setting in the exported simulation config too.
    if boundary_endpoint_count:
        config_tools.change_params(local_config_path,
                                   {"routing.networkRouteConsistencyCheck": "disable"}, create=True)


    # Route the population

    population_output_path = "%s/%spopulation.xml.gz" % (context.path(), context.config("output_prefix"))

    routing_arguments = [
        "--config-path", config_path,
        "--output-path", population_output_path,
        "--threads", context.config("threads"),
        "--config:plans.inputPlansFile", population_prepared_path,
        "--eqasim-configurator", "org.eqasim.switzerland.ch_cmdp.SwitzerlandConfigurator"
    ]
    if context.config("enable_mode_choice") and context.config("route_population_once"):
        routing_arguments.extend(["--routes-path", routing_exports.population_routes(context)])
    eqasim.run(context, "org.eqasim.core.scenario.routing.RunPopulationRouting", routing_arguments)
    
    assert os.path.exists("%s/%spopulation.xml.gz" % (context.path(), context.config("output_prefix")))

    # Balance the drivers whose actual routed plans traverse the Gotthard road tunnel.

    if context.config("cross_border_gotthard_transit_target") is not None:
        points = context.stage("data.cross_border.interview_places")
        chiasso_points = points.loc[points.label.eq("road") & points.interview_place.eq(gotthard_transit.CHIASSO),
                                     "border_crossing_point_id"]
        chiasso_links = {str(border_links[facility]) for point in chiasso_points
                         for facility in (point + "_entry", point + "_exit") if facility in border_links}
        targets = context.config("cross_border_car_crossing_targets") or {}
        gotthard_transit.calibrate(
            context.path(), population_output_path, households_output_path, vehicles_output_path,
            Path(context.path()) / network_output_path, chiasso_links,
            context.config("cross_border_gotthard_transit_target"), targets.get(gotthard_transit.CHIASSO),
            sample_size, context.config("random_seed"))

    # Validate the scenario

    eqasim.run(context, "org.eqasim.core.scenario.validation.RunScenarioValidator", [
        "--config-path", config_path
    ])
    
    # Finish the portable simulation config after routing and validation.

    config_path = shared_config.adapt_for_simulation(context, local_config_path, local=True)

    # Cleanup

    os.remove("%s/prepared_population.xml.gz" % context.path())

    return config_path


def validate(context):
    # Synpp hashes this stage module, but imported helpers/source-launch Java are
    # separate files. Include them so a repair update cannot reuse stale plans.
    sources = []
    if context.config("cross_border_route_repair"):
        sources.extend(["border_route_choice.py", "BorderRouteQueries.java"])
    if context.config("cross_border_gotthard_transit_target") is not None:
        sources.append("gotthard_transit.py")
    if sources:
        digest = hashlib.sha256()
        for name in sources:
            digest.update(Path(__file__).with_name(name).read_bytes())
        return digest.hexdigest()
    return None
