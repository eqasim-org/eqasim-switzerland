"""One attractor per destination and offered purpose, as in eqasim-france."""
import geopandas as gpd
import pandas as pd
import numpy as np
import logging
from ..parameters import DEFAULT_ATTRACTOR_WEIGHT

WEIGHT_OPTION = "secondary_activities.force_model.attractor_weight"


def configure(context):
    context.stage("synthesis.population.destinations")
    weighting = context.config(WEIGHT_OPTION, default=DEFAULT_ATTRACTOR_WEIGHT)
    if weighting not in ("companies", "employees"):
        raise ValueError(f"{WEIGHT_OPTION} must be 'companies' or 'employees'")


def execute(context):

    # Expand multi-purpose Swiss/French facilities into purpose-specific attractors.

    destinations = context.stage("synthesis.population.destinations").to_crs(2056)
    weights = destination_weights(destinations, context.config(WEIGHT_OPTION))
    groups = []
    for purpose in ("shop", "leisure", "other"):
        selected = destinations.loc[destinations["offers_" + purpose].fillna(False).astype(bool),
                                    ["geometry"]].copy()
        selected["activity_type"] = purpose
        selected["weight"] = weights.loc[selected.index]
        groups.append(selected)

    # Preserve metre coordinates; zero-purpose destinations supply no field.

    return gpd.GeoDataFrame(pd.concat(groups, ignore_index=True), geometry="geometry", crs=2056)


def destination_weights(destinations, weighting):
    """Retain uncensused facilities with unit mass; explicit zero jobs stay zero."""
    if weighting == "companies":
        return pd.Series(1., index=destinations.index)
    employees = pd.to_numeric(destinations.number_employees, errors="raise").astype(float)
    missing = employees.isna()
    if missing.any():
        logging.getLogger("synpp").info(
            "Force field: %d destinations without employment counts use unit weight", missing.sum())
    employees = employees.fillna(1.)
    if not np.isfinite(employees).all() or employees.lt(0).any():
        raise ValueError("Force-field employment counts must be finite and nonnegative")
    return employees
