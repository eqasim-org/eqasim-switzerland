"""Expose shared cross-border-corrected facilities tables."""

# Preserve helper imports used by serializers and local callers.
from .crossborder.source_facilities import (
    _homes,
    _destinations,
    OPTIONS,
)


def configure(context):
    context.stage("synthesis.prepared.crossborder")
    context.stage("matsim.scenario.network.final")
    context.config("threads", volatile=True)


def execute(context):

    # Reuse the same corrected bundle for every scenario writer.

    from dataclasses import replace
    from matsim.readers import read_network
    from .facility_matching import assign_facilities, road_links

    source = context.stage("synthesis.prepared.crossborder")["facilities"]

    # Complete missing link assignments once, without changing upstream tables.

    final = context.stage("matsim.scenario.network.final")
    network = read_network(final["network"], context=context)
    matched = assign_facilities(source.facilities, road_links(network, final.get("terminals")),
                                context.config("threads"))

    # Preserve the existing table schema and expose shared assigned link IDs.

    facilities = source.facilities.copy()
    facilities["link_id"] = matched["link_id"].to_numpy()
    return replace(source, facilities=facilities)


def validate(context):
    from .tables import implementation_token
    from . import facility_matching
    return implementation_token(__file__, facility_matching.__file__)
