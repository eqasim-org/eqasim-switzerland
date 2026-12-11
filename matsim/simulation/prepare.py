import shutil
import os.path
from pathlib import Path

import matsim.runtime.eqasim as eqasim
from matsim.config import active_modes
from matsim.config import config as shared_config

import matsim.config.tools as config_tools
from mode_choice.routing import options as routing_options
from mode_choice.routing.eqasim import exports as routing_exports
from synthesis.prepared.tables import implementation_token



def configure(context):
    context.stage("matsim.config.config")
    context.stage("matsim.runtime.java")
    context.stage("matsim.runtime.eqasim")
        
    context.stage("matsim.scenario.population")
    context.stage("matsim.scenario.households")
    context.stage("matsim.scenario.vehicles")

    context.stage("matsim.scenario.facilities")
    context.stage("matsim.scenario.network.final")
    walk = active_modes.configure(context, "walk")
    bike = active_modes.configure(context, "bike")
    if "precomputed" in (walk, bike):
        context.stage(active_modes.STAGE)
    route_bike = config_tools.parse_boolean(context.config("route_bike", True), "route_bike")
    if bike == "network" and not route_bike:
        raise ValueError("bike_routing=network requires route_bike to build bicycle links and vehicles")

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
    context.config("enable_mode_choice", False)
    if context.config("enable_mode_choice"):
        routing_options.configure(context)
        routing_exports.configure(context)
    context.config("include_cross_border", default=False)
    context.stage("synthesis.prepared.crossborder")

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


    transit_vehicles_input_path  = context.stage("matsim.scenario.network.final")["vehicles"]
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
            context.stage("matsim.scenario.network.final")["geometry"],
            "%s/%sdetailed_network.csv" % (context.path(), context.config("output_prefix")),
        )

    # Prepare facilities, population and network.

    facilities_input_path = context.stage("matsim.scenario.facilities")
    facilities_output_path = "%sfacilities.xml.gz" % context.config("output_prefix")
    
    population_input_path = context.stage("matsim.scenario.population")
    population_prepared_path = "prepared_population.xml.gz"
    
    network_input_path = context.stage("matsim.scenario.network.final")["network"]
    network_output_path = "%snetwork.xml.gz" % context.config("output_prefix")

    # The shared demand already contains final facilities, links and coordinates.

    shutil.copyfile(facilities_input_path, Path(context.path()) / facilities_output_path)
    shutil.copyfile(population_input_path, Path(context.path()) / population_prepared_path)
    shutil.copyfile(network_input_path, Path(context.path()) / network_output_path)

    # Export the shared correction audit alongside the usual prepared files.

    diagnostics = context.stage("synthesis.prepared.crossborder").get("diagnostics")
    if diagnostics:
        root = Path(diagnostics)
        for pattern in ("border_endpoints_*.csv", "gotthard_transit*", "directional_assignments.parquet"):
            for source in root.glob(pattern):
                if source.is_file():
                    shutil.copyfile(source, Path(context.path()) / source.name)
        if (root / "border_route_choice").is_dir():
            shutil.copytree(root / "border_route_choice", Path(context.path()) / "border_route_choice")

    # Copy the shared config before applying this scenario's local settings.

    config_path = "%sconfig.xml" % context.config("output_prefix")
    local_config_path = os.path.join(context.path(), config_path)
    config_tools.copy_config(context.stage("matsim.config.config"), local_config_path)
    active_modes.prepare(context, local_config_path)
    # Synchronize MATSim's network and teleportation settings before the population router runs.
    eqasim.run(context, str(Path(__file__).with_name("ConfigureActiveModes.java")),
               [str(Path(local_config_path).resolve())], memory="1G")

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

    transit_schedule_input_path = context.stage("matsim.scenario.network.final")["schedule"]
    transit_schedule_output_path = "%stransit_schedule.xml.gz" % context.config("output_prefix")

    eqasim.run(context, "org.eqasim.switzerland.ch.scenario.RunCalculateStopCategories", [
        "--input-path", transit_schedule_input_path,
        "--output-path", transit_schedule_output_path,
    ])
    
    assert os.path.exists("%s/%stransit_schedule.xml.gz" % (context.path(), context.config("output_prefix")))


    # Route the population

    population_output_path = "%s/%spopulation.xml.gz" % (context.path(), context.config("output_prefix"))

    routing_arguments = [
        "--config-path", config_path,
        "--output-path", population_output_path,
        "--threads", context.config("threads"),
        "--config:plans.inputPlansFile", population_prepared_path,
        "--eqasim-configurator", "org.eqasim.switzerland.ch_cmdp.SwitzerlandConfigurator"
    ]
    routes = None
    if context.config("enable_mode_choice"):
        routes = routing_exports.population_routes(context)
    shared_routes = context.stage("synthesis.prepared.crossborder").get("routes")
    if shared_routes:
        from synthesis.prepared.crossborder.route_export import merge_routes
        routes = merge_routes(shared_routes, routes, Path(context.path()) / "population_routes.csv")
    if routes:
        routing_arguments.extend(["--routes-path", routes])
    eqasim.run(context, "org.eqasim.core.scenario.routing.RunPopulationRouting", routing_arguments)
    
    assert os.path.exists("%s/%spopulation.xml.gz" % (context.path(), context.config("output_prefix")))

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
    return implementation_token(__file__, active_modes.__file__, routing_exports.__file__,
                                Path(__file__).with_name("ConfigureActiveModes.java"))
