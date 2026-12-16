"""Run a pipeline-prepared scenario or an existing scenario selected by config."""
import hashlib
from pathlib import Path
from urllib.parse import unquote, urlparse

import matsim.runtime.eqasim as eqasim
from matsim.config import active_modes, tools

INPUT_PATHS = {
    "plans": ("inputPlansFile",),
    "households": ("inputFile",),
    "facilities": ("inputFacilitiesFile",),
    "network": ("inputNetworkFile",),
    "transit": ("transitScheduleFile", "vehiclesFile"),
    "vehicles": ("vehiclesFile",),
    "eqasim": ("modeParametersPath", "costParametersPath"),
    tools.PT_PRICING_MODULE: tuple(tools.PT_PRICING_FILES),
    "eqasim:alphaCalibration": ("filePath",),
    "eqasim:calibration": ("filePath", "eqasimCachePath"),
    "eqasim:networkParameters": ("countsFile",),
    "eqasim:networkParameters.costCalibration": ("regionsFile",),
    "eqasim:networkParameters.freespeedCalibration": ("regionsFile", "observedTripsFile"),
}


def configure(context):
    context.config("simulation_inputs_path", "")
    if context.config("simulation_inputs_path"):
        context.config("simulation_config_path", "")
        context.config("output_prefix", "switzerland_")
        context.config("last_iteration", 140)
    else:
        context.stage("matsim.simulation.prepare")
    context.stage("matsim.runtime.java")
    context.stage("matsim.runtime.eqasim")

    context.config("java_memory", "50G", volatile=True)
    context.config("threads", volatile=True)
    context.config("use_vdf", False)
    context.config("use_dsim", False)
    context.config("use_rust_router", True)
    context.config("preventwaitingtoentertraffic", False)


def execute(context):

    # Select a prepared config or copy an existing one without rebuilding inputs.

    external = bool(context.config("simulation_inputs_path"))
    config_path = prepare_external_config(context) if external else context.stage("matsim.simulation.prepare")

    # Select the engine and its required launch switches.

    vdf = tools.parse_boolean(context.config("use_vdf"))
    dsim = tools.parse_boolean(context.config("use_dsim"))
    arguments = []
    if vdf:
        arguments = ["--generateNetworkEvents", "true"]
    elif tools.parse_boolean(context.config("preventwaitingtoentertraffic")):
        arguments = ["--preventwaitingtoentertraffic", "y"]
    if dsim and not vdf:
        arguments.extend(["--use-dsim", "true", "--config:dsim.threads", str(context.config("threads"))])
    elif external and not vdf:
        arguments.extend(["--use-dsim", "false", "--config:controller.mobsim", "qsim"])
    if not vdf:
        rust_router = tools.parse_boolean(context.config("use_rust_router"), "use_rust_router")
        arguments.extend(["--useRustRouter", str(rust_router).lower()])
    arguments.extend(["--config:global.numberOfThreads", str(context.config("threads"))])

    # Run both input modes through the same CMDP launcher and output directory.

    main_class = "org.eqasim.switzerland.ch_cmdp.RunVDFSimulation" if vdf else "org.eqasim.switzerland.ch_cmdp.RunSimulation"
    eqasim.run(context, main_class, ["--config-path", str(config_path), *arguments])

    # Verify events and return the standard simulation-stage directory.

    tools.resolve_output_file(Path(context.path()) / "simulation_output" / "output_events.xml")
    return context.path()


def external_config_path(context):
    directory = Path(context.config("simulation_inputs_path")).expanduser().resolve()
    filename = context.config("simulation_config_path") or f"{context.config('output_prefix')}config.xml"
    return (directory / filename).resolve()


def prepare_external_config(context):
    """Localize the run config and its static routing bundle."""
    source = external_config_path(context)
    target = Path(context.path()) / source.name
    if source == target.resolve():
        raise ValueError("External scenario config must be outside the simulation cache directory")
    tools.copy_config(source, target, input_paths=INPUT_PATHS)
    routing = active_modes.copy_scenario_files(active_modes.read_inputs(source, allow_remote=True), target.parent)
    tools.change_params(target, {
        **routing,
        "controller.outputDirectory": str(Path(context.path()).resolve() / "simulation_output"),
        "controller.lastIteration": context.config("last_iteration"),
    }, create=True)
    return str(target.resolve())


def validate(context):
    """Track supplied configs and referenced inputs without reading large XMLs."""
    digest = hashlib.sha256(Path(tools.__file__).read_bytes())
    digest.update(Path(active_modes.__file__).read_bytes())
    if not context.config("simulation_inputs_path"):
        return digest.hexdigest()
    source = external_config_path(context)
    digest.update(str(source).encode())
    digest.update(source.read_bytes())
    for path in active_modes.scenario_input_paths(active_modes.read_inputs(source, allow_remote=True)):
        stat = path.stat()
        digest.update(f"{path}:{stat.st_mtime_ns}:{stat.st_size}".encode())
    tree = tools.read_config(source)
    for module_path, names in INPUT_PATHS.items():
        parts = module_path.split(".")
        selector = f"module[@name='{parts[0]}']"
        selector += "".join(f"/parameterset[@type='{part}']" for part in parts[1:])
        for field in tree.findall(selector + "/param"):
            if field.get("name") not in names:
                continue
            for value in field.get("value", "").split(";"):
                if value in ("", "null"):
                    continue
                parsed = urlparse(value)
                if parsed.scheme not in ("", "file"):
                    continue
                path = Path(unquote(parsed.path)) if parsed.scheme else Path(value)
                path = (source.parent / path).resolve()
                digest.update(str(path).encode())
                if path.exists():
                    stat = path.stat()
                    digest.update(f"{stat.st_mtime_ns}:{stat.st_size}".encode())
                else:
                    digest.update(b"missing")
    return digest.hexdigest()
