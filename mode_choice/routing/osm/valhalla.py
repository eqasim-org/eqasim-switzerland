"""Build one Swiss Valhalla graph shared by walking and cycling."""
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter
import subprocess
import sys

from mode_choice.routing.osm.network import configure_network_dependency, file_signature
from scripts.monitoring import monitored

STAGE = "mode_choice.routing.osm.valhalla"


def configure(context):
    configure_network_dependency(context)
    external = {"active_osm_external": True} if context.config("active_osm_external") else {}
    context.stage("mode_choice.routing.osm.elevation", config=external, alias="elevation")
    context.config("threads", volatile=True)


@monitored
def execute(context):

    # Create a local Valhalla configuration pointing at the generated terrain tiles.

    from valhalla import get_config

    started = perf_counter()
    output = Path(context.path())
    tiles = output / "tiles"
    tiles.mkdir(parents=True, exist_ok=True)
    configuration = get_config(tile_dir=tiles, tile_extract="", verbose=True)
    configuration["additional_data"]["elevation"] = context.stage("elevation")
    configuration["mjolnir"]["data_processing_dir"] = str(output / "build")
    configuration["mjolnir"]["shortcuts"] = False
    config_path = output / "valhalla.json"
    config_path.write_text(json.dumps(configuration, indent=2))

    # Sample the terrain and build the multimodal route graph.

    subprocess.run([sys.executable, "-m", "valhalla", "valhalla_build_tiles", "-c", str(config_path),
                    "-j", str(context.config("threads")), context.stage("osm_network")],
                   cwd=output, check=True)
    context.set_info("elapsed_seconds", perf_counter() - started)
    context.set_info("elevation_seconds", context.get_info("elevation", "elapsed_seconds"))
    return str(config_path)


def validate(context):
    return [version("pyvalhalla"), file_signature(__file__)]
