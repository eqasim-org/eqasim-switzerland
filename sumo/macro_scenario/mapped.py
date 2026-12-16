"""Filter and map loading endpoints independently of macroscopic assignment."""

from pathlib import Path

from scripts.monitoring import monitored
from sumo import default
from sumo.functions.scenario.network.mapping import map_trips
from sumo.functions.scenario.tools import filter_loading_trips


def configure(context):
    context.config("threads", volatile=True)
    from sumo.functions.scenario import modes

    modes.require_mode_choice(context)
    modes.configure(context)
    context.stage("sumo.macro_scenario.demand")
    context.stage("sumo.macro_scenario.connected_network")
    context.stage("sumo.macro_scenario.calibrated_network")
    context.config("clip_trips_to_border_in_sumo", default.clip_trips_to_border_in_sumo)
    if context.config("clip_trips_to_border_in_sumo"):
        context.stage("sumo.macro_scenario.border")
    context.config("sumo_mapmatch_distance", default.sumo_mapmatch_distance)


@monitored
def execute(context):

    # Resolve the original or buffered assignment network and selected scenario demand.

    cache = Path(context.path()).resolve()
    source = context.stage("sumo.macro_scenario.demand")
    network = context.stage("sumo.macro_scenario.calibrated_network")
    if source.get("loading_count") is not None and source["loading_count"] == source.get("count"):
        # All requests load the network. Mapping reads the upstream XML without editing it.
        loading, count = source["queries"], source["count"]
    else:
        loading = cache / "loading.trips.xml.gz"
        count = filter_loading_trips(source["queries"], loading)
    if not count:
        raise ValueError(
            "No selected car/truck/LCV or other road vehicle demand to load"
        )

    # Match every endpoint to roads connected to the mode's main directed core.

    mapped = cache / "reachable.trips.xml.gz"
    border = (
        context.stage("sumo.macro_scenario.border")
        if context.config("clip_trips_to_border_in_sumo")
        else None
    )
    endpoint_mapping = map_trips(
        loading,
        mapped,
        context.stage("sumo.macro_scenario.connected_network"),
        context.config("sumo_mapmatch_distance"),
        border,
        threads=context.config("threads"),
    )
    loading = mapped

    # Expose the same mapped-demand contract to standalone config generators.

    return {
        "network": str(network),
        "trips": str(loading),
        "source_count": count,
        "queries": str(loading),
        "loading": str(loading),
        "count": count,
        "loading_count": count,
        "first_departure": source.get("first_departure"),
        "last_departure": source.get("last_departure"),
        "endpoint_mapping": endpoint_mapping,
        "boundary_split": False,
        **{key: source[key] for key in ("assignment_selection",) if key in source},
    }


def validate(context):
    from sumo.functions.source import source_digest

    return [source_digest(name) for name in (
        "sumo.functions.scenario.network.mapping",
        "sumo.functions.scenario.network.mapping_batch",
        "sumo.functions.parallel",
        "sumo.functions.scenario.tools",
    )]
