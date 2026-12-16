"""Build an OSRM graph for the requested active mode and algorithm."""
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
import shutil
import subprocess

from mode_choice.routing.osm.network import configure_network_dependency, file_signature
from scripts.monitoring import monitored
from mode_choice.defaults import Defaults

STAGE = "mode_choice.routing.osm.osrm"
PROFILES = {"walk": "foot", "bike": "bicycle"}


def configure(context):
    configure_network_dependency(context)
    context.config("active_osrm_mode", Defaults.active_osrm_mode)
    context.config("active_osrm_algorithm", Defaults.active_osrm_algorithm)
    context.config("active_osrm_bin_dir", Defaults.active_osrm_bin_dir)
    context.config("active_osrm_profiles_dir", Defaults.active_osrm_profiles_dir)
    context.config("threads", volatile=True)


@monitored
def execute(context):

    # Resolve the native tools and the mode's Lua profile.

    started = perf_counter()
    extract, *preprocess = binaries(context)
    profile = profiles_dir(context) / (PROFILES[context.config("active_osrm_mode")] + ".lua")
    source = context.stage("osm_network")
    output = Path(context.path())
    output.mkdir(parents=True, exist_ok=True)
    threads = str(context.config("threads"))

    # Match the native graph format to the Python query engine.

    binding = version("osrm-bindings")
    for binary in (extract, *preprocess):
        release = subprocess.check_output([binary, "--version"], text=True).strip().removeprefix("v")
        if release != binding:
            raise ValueError(f"{binary} version {release} must match osrm-bindings {binding}")

    # Extract and preprocess the graph without copying the upstream PBF.

    subprocess.run([extract, "--threads", threads, "--profile", str(profile),
                    "--output", profile.stem, source], cwd=output, check=True)
    graph = profile.stem + ".osrm"
    for binary in preprocess:
        subprocess.run([binary, "--threads", threads, graph], cwd=output, check=True)
    context.set_info("elapsed_seconds", perf_counter() - started)
    return str(output / graph)


def validate(context):
    directory = profiles_dir(context)
    profile = directory / (PROFILES[context.config("active_osrm_mode")] + ".lua")
    return [version("osrm-bindings"), file_signature(__file__), [file_signature(binary) for binary in binaries(context)],
            file_signature(profile),
            [file_signature(path) for path in sorted((directory / "lib").rglob("*.lua"))]]


def binaries(context):
    directory = context.config("active_osrm_bin_dir")
    algorithm = context.config("active_osrm_algorithm")
    preprocess = {"CH": ("osrm-contract",), "MLD": ("osrm-partition", "osrm-customize")}
    if algorithm not in preprocess:
        raise ValueError("active_osrm_algorithm must be CH or MLD")
    paths = []
    for name in ("osrm-extract", *preprocess[algorithm]):
        command = str(Path(directory).expanduser() / name) if directory else name
        path = shutil.which(command)
        if not path:
            raise FileNotFoundError(f"Install {name} or set active_osrm_bin_dir")
        paths.append(str(Path(path).absolute()))
    return paths


def profiles_dir(context):
    directory = context.config("active_osrm_profiles_dir")
    return Path(directory).expanduser().resolve() if directory else Path(binaries(context)[0]).parent / "profiles"
