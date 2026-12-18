"""Activity options of the external (eqasim-france) population's facilities.

eqasim-france writes <prefix>facilities.csv next to its activities: one row per
non-home location_id with offers_work, offers_education, offers_shop,
offers_leisure and offers_other, from the NOGA/NAF rules this pipeline applies
to STATENT (data/activity_purposes.py) and from the French candidate sets.
Older exports without that file fall back to the purposes performed at each
location. A facility always offers the purposes performed there.
"""

import logging
import os

import pandas as pd
from data.utils import coerce_boolean_series

logger = logging.getLogger("synpp")

OFFERS_COLUMNS = ["offers_work", "offers_education", "offers_shop", "offers_leisure", "offers_other"]
FACILITIES_SUFFIX = "_facilities.csv"


def configure(context):
    context.config("include_external_population", default = True)
    if context.config("include_external_population"):
        context.config("external_population_folder")
        context.stage("data.external_population.read_outputs")


def execute(context):
    if not context.config("include_external_population"):
        return None

    # Load the activity options written by eqasim-france, when the export has them.

    path = facilities_path(context.config("external_population_folder"))
    if path is None:
        logger.warning("No *%s in %s: the external facilities only offer the purposes performed there.",
                       FACILITIES_SUFFIX, context.config("external_population_folder"))
        offers = pd.DataFrame(columns = OFFERS_COLUMNS, dtype = bool)
    else:
        offers = pd.read_csv(path, sep = ";", usecols = ["location_id", *OFFERS_COLUMNS], dtype = {"location_id": str})
        for column in OFFERS_COLUMNS:
            offers[column] = coerce_boolean_series(offers[column], name = column)
        offers = offers.drop_duplicates("location_id").set_index("location_id")[OFFERS_COLUMNS]

    # Add the purposes performed at each location.

    _, activities, _ = context.stage("data.external_population.read_outputs")
    performed = activities[["destination_id", "purpose"]].astype(str)
    performed = performed[performed["purpose"].isin([column[len("offers_"):] for column in OFFERS_COLUMNS])]
    performed = pd.crosstab(performed["destination_id"], performed["purpose"]).gt(0)
    performed = performed.rename(columns = lambda purpose: "offers_" + purpose)
    performed = performed.reindex(columns = OFFERS_COLUMNS, fill_value = False)

    index = offers.index.union(performed.index)
    offers = offers.reindex(index, fill_value = False).astype(bool) | performed.reindex(index, fill_value = False).astype(bool)

    # Return the options by destination_id.

    offers.index.name = "destination_id"
    return offers


def validate(context):
    if not context.config("include_external_population"):
        return None
    path = facilities_path(context.config("external_population_folder"))
    if path is None:
        return "missing"
    return "%s:%d:%d" % (os.path.basename(path), os.path.getsize(path), os.path.getmtime(path))


def facilities_path(folder):
    names = sorted(name for name in os.listdir(folder) if name.endswith(FACILITIES_SUFFIX))
    return None if len(names) == 0 else os.path.join(folder, names[0])
