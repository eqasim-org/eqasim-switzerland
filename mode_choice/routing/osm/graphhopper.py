"""Prepare a shared GraphHopper graph and route independent ODs in Java batches."""
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import requests

from mode_choice.routing.osm.network import configure_network_dependency, file_signature
from mode_choice.routing.osm.router import SNAP_RADIUS_M, route_batches
from scripts.monitoring import monitored
from mode_choice.defaults import Defaults

STAGE = "mode_choice.routing.osm.graphhopper"
RUNNER = Path(__file__).with_name("GraphHopperBatch.java")
VERSION = "11.1"
JAR_NAME = f"graphhopper-web-{VERSION}.jar"
JAR_URL = f"https://github.com/graphhopper/graphhopper/releases/download/{VERSION}/{JAR_NAME}"
JAR_SHA256 = "8462f758d9ea49edaded557cec5c687a0a24f004ec371cd4daaeb0534824ea33"


def configure(context):
    configure_network_dependency(context)
    context.stage("matsim.runtime.java")
    context.config("active_graphhopper_jar", Defaults.active_graphhopper_jar)
    if context.config("active_graphhopper_elevation", Defaults.active_graphhopper_elevation):
        context.stage("mode_choice.routing.osm.elevation",
                      config={"active_osm_external": True} if context.config("active_osm_external") else {},
                      alias="elevation")
    configure_resources(context)


@monitored
def execute(context):

    # Resolve the Java runtime and the pinned GraphHopper distribution.

    directory = Path(context.path())
    directory.mkdir(parents=True, exist_ok=True)
    java = shutil.which(context.stage("matsim.runtime.java")["binary"])
    graph = directory / "graph"
    jar = jar_path(context, directory)
    elevation = context.config("active_graphhopper_elevation")
    artifacts = {"java": str(Path(java).absolute()), "jar": str(jar), "graph": str(graph), "elevation": elevation}

    # Import the shared Swiss graph and build the two CH profiles.

    start = perf_counter()
    source = context.stage("osm_network")
    with TemporaryDirectory(dir=directory) as temp:
        arguments = [source]
        if elevation:
            pack_hgt(Path(context.stage("elevation")), Path(temp))
            arguments.append(temp)
        subprocess.run(command(artifacts, context.config("active_graphhopper_memory"), "build",
                               context.config("threads"), *arguments), check=True)
    context.set_info("elapsed_seconds", perf_counter() - start)
    return artifacts


def validate(context):
    override = context.config("active_graphhopper_jar")
    return [VERSION, JAR_SHA256, file_signature(RUNNER), file_signature(Path(override).expanduser()) if override else None]


def pack_hgt(source, output):
    # GraphHopper's local HGT provider reads flat ZIP archives.
    for name in source.glob("*/*.hgt"):
        with ZipFile(output / (name.name + ".zip"), "w") as archive:
            archive.write(name, name.name)


def configure_resources(context):
    context.config("threads", volatile=True)
    context.config("active_graphhopper_memory", Defaults.active_graphhopper_memory, volatile=True)


def jar_path(context, directory):
    override = context.config("active_graphhopper_jar")
    if override:
        return Path(override).expanduser().resolve(strict=True)

    target = directory / JAR_NAME
    with TemporaryDirectory(dir=directory) as temp:
        source = Path(temp) / JAR_NAME
        for attempt in range(3):
            digest = sha256()
            try:
                with requests.get(JAR_URL, stream=True, timeout=(20, 60)) as response, source.open("wb") as file:
                    response.raise_for_status()
                    for block in response.iter_content(1 << 20):
                        digest.update(block)
                        file.write(block)
                break
            except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as error:
                if attempt == 2:
                    raise RuntimeError("GraphHopper download failed. Set active_graphhopper_jar to a local JAR.") from error
        if digest.hexdigest() != JAR_SHA256:
            raise ValueError(f"Unexpected checksum for {JAR_NAME}")
        source.replace(target)
    return target


def command(artifacts, memory, action, threads, *args):
    return [artifacts["java"], f"-Xmx{memory}", "-cp", artifacts["jar"], str(RUNNER.resolve()), action,
            artifacts["graph"], str(threads), *map(str, args)]


def route_trips(trips, mode, artifacts, directory, *, memory, threads, batch_size):
    return route_modes(trips, (mode,), artifacts, directory, memory=memory, threads=threads, batch_size=batch_size)


def route_modes(trips, modes, artifacts, directory, *, memory, threads, batch_size,
                beeline_limits_m=None, excluded_value=None, min_route_distance_m=0, routing_seconds=None,
                endpoint_speeds_m_per_s=None):
    profile = {("walk",): "foot", ("bike",): "bike", ("walk", "bike"): "both"}[modes]
    result_columns = 2 * len(modes)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("mode_choice_routing_batch_size must be a positive integer")

    def query(pairs, eligible=None):
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="graphhopper-", dir=directory) as tmp:
            request = Path(tmp) / "requests.bin"
            response = Path(tmp) / "routes.bin"
            timing = Path(tmp) / "timings.bin"
            if eligible is None:
                pairs.astype(">f8", copy=False).tofile(request)
            else:
                records = np.empty(len(pairs), dtype=[("coordinates", ">f8", (4,)), ("modes", "u1")])
                records["coordinates"] = pairs
                records["modes"] = np.packbits(eligible, axis=1, bitorder="little")[:, 0]
                records.tofile(request)
            log = directory / f"graphhopper-{profile}.log"
            threads_used = min(threads, len(pairs) * len(modes))
            launch = command(artifacts, memory, "route", threads_used, profile, request, response,
                             batch_size, SNAP_RADIUS_M, str(artifacts.get("elevation", False)).lower(),
                             str(eligible is not None).lower())
            launch.append(str(timing) if routing_seconds is not None else "")
            if endpoint_speeds_m_per_s is not None:
                launch.extend(str(endpoint_speeds_m_per_s[mode]) for mode in modes)
            with log.open("w") as stream:
                result = subprocess.run(launch, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"GraphHopper exited with code {result.returncode}, see {log}")
            if response.stat().st_size != len(pairs) * result_columns * 8:
                raise ValueError(f"Incomplete GraphHopper response, see {log}")
            if routing_seconds is not None:
                seconds = np.fromfile(timing, dtype=">f8")
                routing_seconds.update(zip(modes, map(float, seconds), strict=True))
            return np.fromfile(response, dtype=">f8").astype(np.float64).reshape(-1, result_columns)

    return route_batches(
        trips, modes, query, beeline_limits_m=beeline_limits_m, excluded_value=excluded_value,
        min_route_distance_m=min_route_distance_m,
    )
