"""Normalize regional observations and SUMO directed road geometries."""

from analysis.sumo.counts import tools

from sumo import default


def configure(context):
    context.stage("analysis.sumo.counts.inputs")
    context.config("data_path")
    context.config(
        "counts_path", default.counts_path(context.config("data_path"))
    )
    context.config("only_weekday", default.only_weekday)
    context.config("sumo_counts_sources", default.sumo_counts_sources.copy())
    context.config("sumo_counts_file", default.sumo_counts_file)
    context.config("sumo_network_crs", default.sumo_network_crs)
    context.config("sumo_region_layer", default.sumo_region_layer)
    if "ch" in context.config("sumo_counts_sources"):
        context.stage("analysis.counts.cantons.ch")
        context.stage("data.spatial.swiss_border")


def execute(context):

    # Prepare observations inside the exact polygon and all-lane directed edges.

    return tools.prepare(context)


def validate(context):
    import hashlib
    from pathlib import Path

    from analysis.sumo.counts import sensors
    from analysis.counts.cantons import ch_overrides
    return [
        hashlib.sha256(Path(tools.__file__).read_bytes()).hexdigest(),
        *[hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
          for module in (sensors, ch_overrides)],
        tools.file_tokens([sensors.inventory_path(context.config('counts_path'))]),
        tools.file_tokens(tools.count_files(context)),
    ]
