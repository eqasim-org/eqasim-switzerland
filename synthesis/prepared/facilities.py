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

    # Reuse the same corrected bundle for every scenario writer.

    return context.stage("synthesis.prepared.crossborder")["facilities"]
