import os
import shutil
import glob
from pathlib import Path
from xopen import xopen
from matsim.config import active_modes
from matsim.config.tools import (
    PT_PRICING_MODULE, copy_scenario_pt_pricing, add_pt_pricing_module,
    change_params, get_regions_path, resolve_output_file, scenario_input_parameters,
    read_config,
)
from synthesis.prepared.tables import implementation_token

def configure(context):
    context.stage("matsim.simulation.run")    
    context.stage("matsim.simulation.prepare")
    context.stage("contracts.contracts")
    context.stage("matsim.runtime.eqasim")
    context.stage("matsim.cutter.run_scenario")

    context.config("output_path")
    context.config("output_id")    
    context.config("output_prefix", "switzerland_")
    context.config("export_detailed_network", True)
    context.config("write_jar", True)
    context.config("calibrate_alphas_in_matsim", default=True)
    context.config("calibrate_betas_in_matsim", default=False)
    context.config("simulation_directory", 'simulation_output')
    context.config("extent_prefix", default="")



def execute(context):
    source_path = context.path("matsim.simulation.prepare")
    output_path = context.config("output_path")
    output_id = context.config("output_id")

    if not os.path.isdir(output_path):
        os.makedirs(output_path, exist_ok=True)

    # create target path
    target_path = "%s/%s" % (output_path, output_id)

    if os.path.exists(target_path):
        if os.path.isdir(target_path):
            print("Cleaning target directory:", target_path)
            shutil.rmtree(target_path)
        else:
            raise RuntimeError("Cannot clean target path:", target_path)

    os.mkdir(target_path)
    
    # copy scenario files to from source path target path
    file_names = [
        "%shouseholds.xml.gz" % context.config("output_prefix"),
        "%spopulation.xml.gz" % context.config("output_prefix"),
        "%sfacilities.xml.gz" % context.config("output_prefix"),
        "%snetwork.xml.gz" % context.config("output_prefix"),
        "%stransit_schedule.xml.gz" % context.config("output_prefix"),
        "%stransit_vehicles.xml.gz" % context.config("output_prefix"),
        "%svehicles.xml.gz" % context.config("output_prefix"),
        "%sconfig.xml" % context.config("output_prefix"),
        "%sglobal_mode_shares.csv" % context.config("output_prefix"),
        "%scantonal_mode_shares.csv" % context.config("output_prefix"),
        "dmc_parameters.yml",
        "cost_parameters.yml",
    ]
    
    if context.config("export_detailed_network"):
        file_names.append("%sdetailed_network.csv" % context.config("output_prefix"))
    file_names.extend(glob.glob("network_calibration_files/*", root_dir=source_path))

    for file in file_names:
        source = resolve_output_file(os.path.join(source_path, file))
        destination = os.path.join(target_path, os.path.relpath(source, source_path))
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        shutil.copyfile(source, destination)

    # copy the jar file
    if context.config("write_jar"):
        shutil.copy(
            "%s/%s" % (context.path("matsim.runtime.eqasim"), context.stage("matsim.runtime.eqasim")),
            "%s/%srun.jar" % (target_path, context.config("output_prefix"))
        )
    
    # Copy results while preserving the simulation stage's cached files.
    path_to_results =  "%s/simulation_output" % context.path("matsim.simulation.run")
    copy_scenario_pt_pricing(Path(path_to_results) / "output_config.xml", target_path, source_path)
    new_path_to_results = "%s/%s" % (target_path, context.config("simulation_directory"))
    shutil.copytree(path_to_results, new_path_to_results)

    # Export calibrated region values rather than replaying the initial defaults.
    for kind, stem in (("penalty", "penalties"), ("freespeed", "freespeed")):
        final = os.path.join(path_to_results, f"final_{kind}_regions.gpkg")
        if os.path.isfile(final):
            shutil.copyfile(final, os.path.join(target_path, "network_calibration_files", f"{stem}_regions.gpkg"))
    
    # if calibration is activated, copy the calibrated parameters
    dmc_params = "dmc_parameters.yml"
    if context.config("calibrate_alphas_in_matsim") or context.config("calibrate_betas_in_matsim"):
        calibrated_parameters_path = glob.glob("%s/*_parameters.yml" % new_path_to_results)
        if len(calibrated_parameters_path) > 0:            
            calibrated_parameters_path = max(calibrated_parameters_path, key=os.path.getctime)
            shutil.copyfile(calibrated_parameters_path, "%s/calibrated_dmc_parameters.yml" % target_path)
            dmc_params = "calibrated_dmc_parameters.yml"

    # replace the config file with the real output config file
    output_config = "%s/output_config.xml" % new_path_to_results
    config_file = "%s/%sconfig.xml" % (target_path, context.config("output_prefix"))
    shutil.copyfile(output_config, config_file)

    # Copy the active-mode inputs and keep both exported config locations portable.

    routing_inputs = active_modes.read_inputs(Path(path_to_results) / "output_config.xml",
                                             Path(path_to_results).parent, source_path)
    local_routing = active_modes.copy_scenario_files(routing_inputs, target_path)
    if local_routing:
        change_params(output_config, {key: os.path.relpath(Path(target_path) / name, new_path_to_results)
                                      for key, name in local_routing.items()}, create=True)

    # modify the config to remove absolute paths (to have a self contained directory of the scenario)
    change_params(config_path = config_file, 
                  output_path = config_file,
                  params = [*scenario_input_parameters(target_path, context.config("output_prefix")).items(),
                            *local_routing.items(),
                            ("eqasim:alphaCalibration.filePath","%scantonal_mode_shares.csv" % context.config("output_prefix")),
                            ("eqasim.modeParametersPath",dmc_params),
                            ("eqasim.costParametersPath","cost_parameters.yml"),
                            ("eqasim:networkParameters.countsFile", "network_calibration_files/target_counts.csv"
                             if os.path.isfile(os.path.join(target_path, "network_calibration_files/target_counts.csv")) else ""),
                            ("eqasim:networkParameters.freespeedCalibration.observedTripsFile", "network_calibration_files/target_travel_times.csv"
                             if os.path.isfile(os.path.join(target_path, "network_calibration_files/target_travel_times.csv")) else ""),
                            ("eqasim:networkParameters.costCalibration.regionsFile",get_regions_path(target_path, kind="penalty")),
                            ("eqasim:networkParameters.freespeedCalibration.regionsFile",get_regions_path(target_path, kind="freespeed")),
                            ] )

    add_pt_pricing_module(config_file, local=True)
    add_pt_pricing_module(output_config, Path(".."))

    # copy contract information
    contracts_path = context.stage("contracts.contracts")
    shutil.copyfile(contracts_path, "%s/CONTRACTS.html" % target_path)

    # copy the regional model results too
    regional_model_scenario_path, regional_model_results_path = context.stage("matsim.cutter.run_scenario")

    if len(regional_model_scenario_path) and context.config("extent_prefix") != "":
        target_regional_model_path = "%s/%s%s" % (target_path, context.config("extent_prefix"), context.config("simulation_directory"))
        shutil.copytree(regional_model_scenario_path, target_regional_model_path)

        # Copy separately stored regional results into the exported scenario.
        target_regional_results_path = "%s/simulation_output" % target_regional_model_path
        if (len(regional_model_results_path) and 
            not os.path.exists(target_regional_results_path) and 
            os.path.exists(regional_model_results_path)):
            shutil.copytree(regional_model_results_path, target_regional_results_path)

        # Make the exported regional scenario restart from its final simulation state.
        if os.path.isfile(os.path.join(target_regional_results_path, "output_config.xml")):
            prepare_regional_model(target_regional_model_path, context.config("extent_prefix"))

    return {}


def validate(context):
    from matsim.config import tools
    return implementation_token(__file__, tools.__file__, active_modes.__file__)



def prepare_regional_model(directory, prefix):
    """Replace exported regional inputs with final outputs, retaining input paths.

    Only files inside the exported scenario are modified; simulation caches and
    the copied simulation_output directory remain available for analysis.
    """
    directory = Path(directory).resolve()
    results = directory / "simulation_output"
    config_path = directory / f"{prefix}config.xml"
    tree = read_config(config_path)
    outputs = {
        "plans.inputPlansFile": "output_plans.xml",
        "households.inputFile": "output_households.xml",
        "facilities.inputFacilitiesFile": "output_facilities.xml",
        "network.inputNetworkFile": "output_network.xml",
        "transit.transitScheduleFile": "output_transitSchedule.xml",
        "transit.vehiclesFile": "output_transitVehicles.xml",
        "vehicles.vehiclesFile": "output_vehicles.xml",
    }

    # Resolve every output and its existing input path before replacing files.

    replacements = []
    for parameter, filename in outputs.items():
        module, name = parameter.split(".")
        field = tree.find(f"module[@name='{module}']/param[@name='{name}']")
        if field is None or not field.get("value"):
            raise ValueError(f"Missing regional input path: {parameter}")
        target = (directory / field.get("value")).resolve()
        if not target.is_relative_to(directory) or target.is_relative_to(results):
            raise ValueError(f"Regional input must be inside the exported scenario: {target}")
        source = Path(resolve_output_file(results / filename))
        replacements.append((source, target))

    # Copy final XMLs under the original names, converting compression if needed.

    for source, target in replacements:
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.suffix == target.suffix:
            shutil.copyfile(source, target)
        else:
            with xopen(source, "rb") as reader, xopen(target, "wb") as writer:
                shutil.copyfileobj(reader, writer, length=1024 * 1024)

    # Retain final mode constants and region values when the run wrote them.

    final_tree = read_config(results / "output_config.xml")
    for parameter, source in [
        ("eqasim.modeParametersPath", None),
        ("eqasim:networkParameters.costCalibration.regionsFile", results / "final_penalty_regions.gpkg"),
        ("eqasim:networkParameters.freespeedCalibration.regionsFile", results / "final_freespeed_regions.gpkg"),
    ]:
        parts = parameter.split(".")
        selector = f"module[@name='{parts[0]}']"
        selector += "".join(f"/parameterset[@type='{part}']" for part in parts[1:-1])
        selector += f"/param[@name='{parts[-1]}']"
        field = tree.find(selector)
        if field is None or field.get("value", "") in ("", "null"):
            continue
        if source is None:
            final_field = final_tree.find(selector)
            if final_field is None or final_field.get("value", "") in ("", "null"):
                continue
            source = results / final_field.get("value")
        target = (directory / field.get("value")).resolve()
        if not target.is_relative_to(directory) or target.is_relative_to(results):
            raise ValueError(f"Regional parameter file must be inside the exported scenario: {target}")
        if source.is_file() and source.resolve() != target:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)

    # Disable calibration for reruns while applying the stored network parameters.

    change_params(config_path, {
        "eqasim:calibration.activate": False,
        "eqasim:calibration.runCalibration": False,
        "eqasim:alphaCalibration.activate": False,
        "eqasim:networkParameters.activate": True,
        "eqasim:networkParameters.calibrate": "",
    }, create=True)

    # Keep the completed regional export portable, including its result config.

    routing = active_modes.copy_scenario_files(active_modes.read_inputs(config_path), directory)
    if routing:
        change_params(config_path, routing, create=True)
        change_params(results / "output_config.xml", {key: str(Path("..") / path)
                                                        for key, path in routing.items()}, create=True)

    if read_config(config_path).find(f"module[@name='{PT_PRICING_MODULE}']") is not None:
        copy_scenario_pt_pricing(config_path, directory)
        add_pt_pricing_module(config_path, local=True)
        add_pt_pricing_module(results / "output_config.xml", Path(".."))
