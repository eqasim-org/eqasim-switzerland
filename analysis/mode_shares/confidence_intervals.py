"""Pointwise survey confidence intervals, resampling respondents with all their trips."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.microcensus.shares import CANTON_GROUPS
from data.microcensus.bootstrap import compute_confidence_interval
from .target import configure as configure_survey
from .utils import FRENCH_COHORTS, ModeShareAnalyzer, load_french_target

DIMENSIONS = {
    "global": None, "distance": "distance_bin", "canton": "canton_id",
    "income": "income_class", "age": "age_class", "sex": "sex", "purpose": "purpose",
}


def configure(context):
    configure_survey(context)
    context.config("random_seed")
    context.config("analysis.mode_shares.confidence_level", default=0.95)
    context.config("analysis.mode_shares.bootstrap_samples", default=1000)


def execute(context):

    # Reuse the target analyzer's filtered observations and person weights.

    analyzer = ModeShareAnalyzer(context, group_income_classes=context.config("group_income_classes_in_analysis"))
    settings = dict(confidence_level=context.config("analysis.mode_shares.confidence_level"),
                    bootstrap_samples=context.config("analysis.mode_shares.bootstrap_samples"),
                    random_seed=context.config("random_seed"))
    intervals = {}
    for name, dimension in DIMENSIONS.items():
        observations = analyzer.get_observations(dimension, consider_external_population=False)
        if name == "canton":
            mapping = {canton: members[0] for members in CANTON_GROUPS.values() for canton in members}
            cantons = sorted(observations.canton_id.unique())
            observations[dimension] = observations[dimension].replace(mapping)
        interval = compute_confidence_interval(observations, dimension, **settings)
        if name == "canton":
            # Copy the pooled uncertainty to each original canton, just like its target.
            interval = pd.concat([interval.loc[interval.group.eq(mapping.get(canton, canton))]
                                  .assign(group=canton) for canton in cantons], ignore_index=True)
        intervals[name] = interval

    # Include the separate French survey, with precisely its own target selections.

    if context.config("include_external_population"):
        raw = context.stage("data.external_population.hts_trips.trips")
        observations = raw.rename(columns={"trip_weight": "weight"})
        external = compute_confidence_interval(observations, **settings)
        external["group"] = analyzer.ex_cst.canton_id
        intervals["canton"] = pd.concat([intervals["canton"], external], ignore_index=True)
        trips, _ = load_french_target(context)
        trips = trips.rename(columns={"person": "person_id", "main_mode": "mode", "trip_weight": "weight"})
        edges = np.array(analyzer.distance_bins, dtype=float) / 1000
        edges[-1] = np.inf
        labels = [f"{left:g}–{right:g}" if np.isfinite(right) else f"≥{left:g}"
                  for left, right in zip(edges[:-1], edges[1:])]
        trips["distance_bin"] = pd.cut(trips.distance_km, edges, labels=labels, include_lowest=True)
        overall, distance = [], []
        for cohort in FRENCH_COHORTS:
            selected = trips if cohort == "all_fr_resident_trips" else trips.loc[trips.switzerland_involved]
            overall.append(compute_confidence_interval(selected, **settings).assign(cohort=cohort))
            distance.append(compute_confidence_interval(selected, "distance_bin", **settings).assign(cohort=cohort))
        intervals["french"] = {"overall": pd.concat(overall, ignore_index=True),
                               "distance": pd.concat(distance, ignore_index=True)}

    # Save uncertainty and sample support without changing the targets themselves.

    intervals["metadata"] = {**settings, "method": "Respondent-cluster percentile bootstrap within each plotted group",
                             "weight": "Existing person/trip survey weight, repeated for each trip",
                             "coverage": "Pointwise, not simultaneous; does not reproduce the full survey sampling design",
                             "limitations": "Fewer than two contributing respondents: undefined interval. Unobserved modes have an empirical zero-width interval, not proof of zero population share.",
                             "canton_groups": CANTON_GROUPS}
    export_confidence_intervals(intervals, context.path())
    return intervals


def validate(context):
    from . import utils
    from data.microcensus import shares
    from data.microcensus import bootstrap
    return hashlib.sha256(Path(utils.__file__).read_bytes() + Path(shares.__file__).read_bytes()
                          + Path(bootstrap.__file__).read_bytes()).hexdigest()


def export_confidence_intervals(intervals, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name in DIMENSIONS:
        intervals[name].to_csv(directory / f"{name}.csv", index=False)
    for name, data in intervals.get("french", {}).items():
        data.to_csv(directory / f"french_{name}.csv", index=False)
    (directory / "methodology.json").write_text(json.dumps(intervals["metadata"], indent=2))
