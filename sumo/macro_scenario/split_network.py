"""Compatibility stage returning the assignment network without boundary splitting."""

from scripts.monitoring import monitored


def configure(context):
    context.stage("sumo.macro_scenario.assignment_network")


@monitored
def execute(context):

    # Preserve original boundary links; current consumers use assignment_network directly.

    return context.stage("sumo.macro_scenario.assignment_network")
