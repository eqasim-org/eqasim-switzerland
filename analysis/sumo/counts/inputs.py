"""Locate an existing regional simulation without rebuilding SUMO."""

from analysis.sumo.counts import tools

from sumo import default


def configure(context):
    context.config("output_path")
    context.config("output_id")
    context.config("sumo_counts_simulation_path", default.sumo_counts_simulation_path)
    context.config("sumo_region_geometry")
    context.config("sumo_region_layer", default.sumo_region_layer)


def execute(context):

    # Resolve exported, georeferenced network and simulation outputs.

    return tools.simulation_inputs(context)


def validate(context):
    return tools.file_tokens(tools.simulation_inputs(context).values())
