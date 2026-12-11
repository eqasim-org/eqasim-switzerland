"""Run the selected Java cutter; scenario assembly lives in scenario.py."""
from hashlib import sha256
import os.path
from pathlib import Path
import matsim.runtime.eqasim as eqasim
from matsim.config import active_modes, tools as config_tools
from utils.gtfs_router.lemanpass import write_java_tables as write_lemanpass_tables
from matsim.config.tools import change_params, resolve_output_file
from synthesis.prepared.tables import implementation_token
from .file_paths import FilePaths, simulation_root


SUPPORTING_INPUTS = {
    "eqasim.modeParametersPath": "dmc_parameters.yml",
    "eqasim.costParametersPath": "cost_parameters.yml",
    **{f"{config_tools.PT_PRICING_MODULE}.{parameter}": filename
       for parameter, filename in config_tools.PT_PRICING_FILES.items()
       if filename not in config_tools.TABLE_FILES.values()},
}


def configure(context):
    context.config("cutter.scenario_path", default="")
    context.config("extent_path", default="")
    context.config("extent_prefix", default="")
    context.config("use_vdf", default=False)
    context.config("cutterVersion", default="v2" if context.config("use_vdf") else "v1")
    context.config("threads", volatile=True)
    if not context.config("extent_path") or not context.config("extent_prefix"):
        return
    
    cutter_version(context)
    context.stage("matsim.runtime.java")
    context.stage("matsim.runtime.eqasim")
    context.config("java_memory", "50G", volatile=True)
    
    # If this path is provided, we just use it to get the parent model and cut it
    if not context.config("cutter.scenario_path"):
        context.stage("matsim.simulation.run")
        context.stage("matsim.simulation.prepare")
        context.stage("data.pt_pricing.pt_pricing")


def execute(context):
    if not context.config("extent_path") or not context.config("extent_prefix"):
        return ""
    version = cutter_version(context)
    
    # Read the supplied simulation or the pipeline simulation stage.
    p = simulation_root(context)
    simulation_path = os.path.join(p, "simulation_output")
    config_path = os.path.join(simulation_path, "output_config.xml")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Simulation output config does not exist: {config_path}")

    # the output path, where the scenario is created
    output_path = "%s/output" % context.path()

    # change the path of all input files to point to the output files
    # population, households, facitilies, network, transit_schedule, transit_vehicles, vehicles
    cutter_config_path = "%s/config_cutter.xml" % context.path()
    simulation_inputs = {
        parameter: resolve_output_file(os.path.join(simulation_path, filename))
        for parameter, filename in {
            "plans.inputPlansFile": "output_plans.xml",
            "households.inputFile": "output_households.xml",
            "facilities.inputFacilitiesFile": "output_facilities.xml",
            "network.inputNetworkFile": "output_network.xml",
            "transit.transitScheduleFile": "output_transitSchedule.xml",
            "transit.vehiclesFile": "output_transitVehicles.xml",
            "vehicles.vehiclesFile": "output_vehicles.xml",
        }.items()
    }

    # The Java cutter builds the mode-choice/pricing injector before scenario assembly.

    files = FilePaths(context)
    # Old exported scenarios may lack the new optional fare tables. Write empty
    # fallbacks locally; never modify the supplied parent scenario or its cache.
    pricing_fallback = Path(context.path()) / "pricing_inputs"
    pricing_fallback.mkdir(exist_ok=True)
    write_lemanpass_tables(None, pricing_fallback)
    config_tools.write_empty_pricing_tables(pricing_fallback)
    optional_pricing = set(config_tools.TABLE_FILES.values())
    optional_inputs = {f"{config_tools.PT_PRICING_MODULE}.{parameter}": filename
                       for parameter, filename in config_tools.PT_PRICING_FILES.items()
                       if filename in optional_pricing}
    for parameter, name in {**SUPPORTING_INPUTS, **optional_inputs}.items():
        try:
            source = Path(files.get(name)).resolve()
        except (FileNotFoundError, KeyError):
            if name not in optional_pricing:
                raise
            source = pricing_fallback / name
        if not source.is_file():
            raise FileNotFoundError(f"Missing cutter supporting input {parameter}: {source}")
        simulation_inputs[parameter] = str(source)
    routing_inputs = active_modes.read_inputs(config_path, Path(files.get("dmc_parameters.yml")).parent)
    simulation_inputs.update(active_modes.file_parameters(routing_inputs))

    change_params(config_path = config_path,
                  output_path = cutter_config_path,
                  params = [*simulation_inputs.items(),
                            ("controller.mobsim", "qsim"),
                            # Second: turn off calibration config
                            ("eqasim:calibration.activate", "false"),
                            ("eqasim:calibration.runCalibration","false"),
                            ("eqasim:alphaCalibration.activate","false"),
                            ("eqasim:alphaCalibration.filePath",""),
                            ("eqasim:networkParameters.activate","false"),
                            ("eqasim:networkParameters.calibrate",""),
                            ("eqasim:networkParameters.countsFile",""),
                            ("eqasim:networkParameters.costCalibration.regionsFile",""),
                            ("eqasim:networkParameters.freespeedCalibration.observedTripsFile",""),
                            ("eqasim:networkParameters.freespeedCalibration.regionsFile",""),
                            ] )


    arguments = [
        "--config-path", cutter_config_path,
        "--output-path", output_path,
        "--extent-path", context.config("extent_path"),
        "--threads", context.config("threads"),
        "--prefix", context.config("extent_prefix"),
        "--eqasim-configurator", "org.eqasim.switzerland.ch_cmdp.SwitzerlandConfigurator",
    ]
    if version == "v1":
        main_class = "org.eqasim.core.scenario.cutter.RunScenarioCutter"
        arguments.extend([
            "--events-path", resolve_output_file(os.path.join(simulation_path, "output_events.xml")),
        ])
    else:
        main_class = "org.eqasim.core.scenario.cutter.RunScenarioCutterV2"
        arguments.extend([
            "--vdf-travel-times-path", os.path.join(p, "simulation_output", "vdf.bin"),
        ])
    eqasim.run(context, main_class, arguments)

    # Keep both tables beside the cut scenario and replace the cutter's absolute inputs.

    if routing_inputs:
        local_routing = active_modes.copy_scenario_files(routing_inputs, output_path)
        config = Path(output_path) / f"{context.config('extent_prefix')}config.xml"
        change_params(config, local_routing, create=True)
    return output_path


################### Functions ####################

def cutter_version(context):
    version = str(context.config("cutterVersion")).lower().replace(".", "")
    if version not in {"v1", "v2"}:
        raise ValueError(f"Invalid cutter version: {context.config('cutterVersion')}")
    if version == "v2" and not context.config("use_vdf"):
        raise ValueError("VDF must be enabled for cutter version 2")
    return version


def validate(context):
    token = implementation_token(__file__, active_modes.__file__)
    if not (context.config("extent_path") and context.config("extent_prefix") and context.config("cutter.scenario_path")):
        return token
    root = Path(context.config("cutter.scenario_path")).expanduser().resolve()
    config = root / "simulation_output" / "output_config.xml"
    paths = active_modes.scenario_files(active_modes.read_inputs(config, root))
    files = []
    for path in paths.values():
        stat = path.stat()
        files.append((str(path), stat.st_mtime_ns, stat.st_size))
    return token, sha256(config.read_bytes()).hexdigest(), files
