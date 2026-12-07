"""Expose shared cross-border-corrected facilities tables."""

# Preserve helper imports used by serializers and local callers.
from .crossborder.source_facilities import (
    _homes,
    _destinations,
    OPTIONS,
)


def configure(context):
    context.stage("synthesis.prepared.crossborder")


def execute(context):

    # Expose the authoritative facilities, including their permanent link IDs.

    return context.stage("synthesis.prepared.crossborder")["facilities"]
