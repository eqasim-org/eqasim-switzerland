"""Expose shared cross-border-corrected vehicles tables."""

# Preserve helper imports used by serializers and local callers.
from .crossborder.source_vehicles import (
    TYPE_FIELDS,
    VEHICLE_FIELDS,
)


def configure(context):
    context.stage("synthesis.prepared.crossborder")


def execute(context):

    # Reuse the same corrected bundle for every scenario writer.

    return context.stage("synthesis.prepared.crossborder")["vehicles"]
