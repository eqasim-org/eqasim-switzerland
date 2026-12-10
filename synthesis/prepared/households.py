"""Expose shared cross-border-corrected households tables."""

# Preserve helper imports used by serializers and local callers.
from .crossborder.source_households import (
    _require_cols,
    _na_to_default,
    get_income,
    FIELDS,
    INCOME_VALUES,
)


def configure(context):
    context.stage("synthesis.prepared.crossborder")


def execute(context):

    # Reuse the same corrected bundle for every scenario writer.

    return context.stage("synthesis.prepared.crossborder")["households"]
