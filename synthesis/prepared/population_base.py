"""Expose shared cross-border-corrected population tables."""

# Preserve helper imports used by serializers and local callers.
from .crossborder.source_population import (
    _prepare_residents,
    _append_external,
    _append_cross_border,
    _normalise_tables,
    _require_cols,
    snap_to_shared_facilities,
    _prepare_freight,
)


def configure(context):
    context.stage("synthesis.prepared.crossborder")


def execute(context):

    # Reuse the same corrected bundle for every scenario writer.

    return context.stage("synthesis.prepared.crossborder")["population"]
