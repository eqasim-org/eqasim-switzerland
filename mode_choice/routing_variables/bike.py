"""Bike travel time and distance."""
from mode_choice.routing_variables import active
from scripts.monitoring import monitored


def configure(context):
    active.configure(context, "bike")


@monitored
def execute(context):

    # Route using the selected backend.

    return active.execute(context, "bike")


def validate(context):
    return active.validate(context, "bike")
