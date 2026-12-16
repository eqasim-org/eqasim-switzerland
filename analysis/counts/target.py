import os
import logging
import pandas as pd
import hashlib
from pathlib import Path

from .matching.network import RoadNetwork
from .matching.counts import Counts
from .matching.matcher import TrafficDataMatcher
from .run_utils import filter_data, save_as_target
from .runs.geneva_transcality import aggregate_counts_by_link
from .construction_sites import configure_filter, filter_counts
from .cantons.ch_overrides import STATION_OSM_OVERRIDES
from .cantons.ticino import STATION_OSM_OVERRIDES as TICINO_STATION_OVERRIDES
from .cantons.thurgau import STATION_OSM_OVERRIDES as THURGAU_STATION_OVERRIDES
from .cantons.saint_gallen import MATCH_RADIUS_M as SAINT_GALLEN_MATCH_RADIUS_M

logger = logging.getLogger("synpp")
COUNT_SOURCE_WEIGHTS = {
    "zurich": 1.0,
    "geneva_transcality": 1.0,
    "lausanne_transcality": 1.0,
    "ch": 1.0,
}
DEFAULT_COUNT_WEIGHT = 0.5


def configure(context):
    configure_filter(context)
    geneva_source = context.config("analysis.counts.geneva_source", default="geneva_transcality")
    if geneva_source not in ("geneva", "geneva_transcality"):
        raise ValueError("analysis.counts.geneva_source must be 'geneva' or 'geneva_transcality'")
    context.stage("analysis.counts.cantons.aargau")
    context.stage("analysis.counts.cantons.bern")
    context.stage("analysis.counts.cantons.ch")
    # Only the selected Geneva source is required.
    context.stage(f"analysis.counts.cantons.{geneva_source}", alias="geneva_counts")
    context.stage("analysis.counts.cantons.lausanne_transcality")
    context.stage("analysis.counts.cantons.luzern")
    context.stage("analysis.counts.cantons.saint_gallen")
    context.stage("analysis.counts.cantons.vaud")
    context.stage("analysis.counts.cantons.zurich")
    context.stage("analysis.counts.cantons.annemasse")
    context.stage("analysis.counts.cantons.ticino")
    context.stage("analysis.counts.cantons.thurgau")
    context.stage("analysis.counts.cantons.fribourg")
    context.stage("analysis.counts.matching.network_from_prepare")
    context.stage("data.spatial.swiss_border")

    context.config("only_weekday", default=True)
    context.config("input_downsampling")
    context.config("include_external_population", default = True)


def execute(context):
    logger.info("Preparing calibration target from authority counts before simulation...")

    network = context.stage("analysis.counts.matching.network_from_prepare")

    # Get prepared count data
    city_order = ["aargau", "bern", "ch", "geneva", "lausanne_transcality", "luzern", "saint_gallen",
                  "vaud", "zurich", "ticino", "thurgau", "fribourg"]

    # if context.config("include_external_population"):
    #     city_order.append("annemasse")

    dfs = []
    for city in city_order:
        city_df = _load_counts_and_match(context, network, city)
        if city_df is None or city_df.empty:
            logger.info(f"\t - {city}: No usable records, skipping.")
            continue
        logger.info(f"\t - {city}: {len(city_df)} matched stations")
        city_df["weight"] = city_df["city"].map(COUNT_SOURCE_WEIGHTS).fillna(DEFAULT_COUNT_WEIGHT)
        dfs.append(city_df)
    if not dfs:
        raise RuntimeError("No counts could be matched to the prepared network.")

    df = pd.concat(dfs, ignore_index=True)
    logger.info(f"Combined matched dataset for calibration: {len(df)} records")

    # This would filter the data and remove the outliers and not correctly matched stations/complex intersections, this last part is done manually, only for ch data.
    df = filter_data(df, network, require_simulated=False)
    if df is None or df.empty:
        raise RuntimeError("No records left after filtering pre-simulation matched counts.")

    save_as_target(network, df, context.path())

    target_file = os.path.join(context.path(), "target_flow.csv")
    assert os.path.exists(target_file), f"Target file was not created at {target_file}"
    return target_file


def _load_counts_and_match(context, network, city, *, ch_minimum_months=6):
    if city in ("geneva", "geneva_transcality"):
        file_path = context.stage("geneva_counts")
        # The two sources have different columns and aggregation requirements.
        city = context.config("analysis.counts.geneva_source")

    if city == "aargau":
        file_path = context.stage("analysis.counts.cantons.aargau")
        counts = Counts(
            file_path=file_path,
            id_column="objectid",
            columns_to_keep={"flow": "flow", "flow_w": "flow_w"},
            context=context,
        )
        match_kwargs = dict(
            mode="bidirectional",
            search_radius=10,
        )
    elif city == "bern":
        file_path = context.stage("analysis.counts.cantons.bern")
        counts = Counts(
            file_path=file_path,
            id_column="objectid",
            columns_to_keep={'flow':"flow", "flow_w":"flow_w"},
            context=context,
        )
        match_kwargs = dict(
            mode="bidirectional",
            search_radius=15,
        )
    elif city == "ch":
        count_stations_file, counts_data_file, year = context.stage("analysis.counts.cantons.ch")
        counts = Counts(
            counts_data_file,
            count_stations_file,
            include_incomplete_data=True,
            minimum_months=ch_minimum_months,
            context=context,
            year=year,
        )
        match_kwargs = dict(
            mode="bidirectional",
            search_radius=80,
            prioritize_road_types=True,
            station_overrides=STATION_OSM_OVERRIDES,
        )
    elif city == "geneva":
        counts = Counts(file_path=file_path,
                        id_column="OBJECTID",
                        columns_to_keep={'mean_flow_2025':"flow", "median_flow_2025":"median_flow",
                                         "osm_id":"osm_id", "angle":"angle"},
                        context = context)
        # TrafficDataMatcher detects osm_id/angle and uses the manual match.
        match_kwargs = {}
    elif city in ("geneva_transcality", "lausanne_transcality"):
        if city == "lausanne_transcality":
            file_path = context.stage("analysis.counts.cantons.lausanne_transcality")
        counts = Counts(
            file_path=file_path,
            id_column="OBJECTID",
            columns_to_keep={column: column for column in (
                "flow", "flow_lower", "flow_upper", "osm_id", "angle",
                "source", "detector_ids", "profile_json",
            )},
            context=context,
        )
        match_kwargs = {"mode": "directional"}
    elif city == "luzern":
        if context.config("only_weekday"):
            return None
        file_path = context.stage("analysis.counts.cantons.luzern")
        counts = Counts(
            file_path=file_path,
            id_column="objectid",
            columns_to_keep={"flow": "flow"},
            context=context,
        )
        match_kwargs = dict(
            mode="bidirectional",
            search_radius=10,
        )
    elif city == "saint_gallen":
        file_path = context.stage("analysis.counts.cantons.saint_gallen")
        counts = Counts(
            file_path=file_path,
            id_column="objectid",
            columns_to_keep={"flow": "flow", "flow_w": "flow_w"},
            context=context,
        )
        match_kwargs = dict(
            mode="bidirectional",
            search_radius=SAINT_GALLEN_MATCH_RADIUS_M,
        )
    elif city == "vaud":
        file_path = context.stage("analysis.counts.cantons.vaud")
        counts = Counts(
            file_path=file_path,
            id_column="id",
            columns_to_keep={"TJM": "flow", "TJOM": "flow_w"},
            context=context,
        )
        match_kwargs = dict(
            mode="bidirectional",
            search_radius=10,
        )
    elif city == "zurich":
        file_path = context.stage("analysis.counts.cantons.zurich")
        counts = Counts(
            file_path=file_path,
            id_column="id",
            columns_to_keep={"flow": "flow", "flow_w": "flow_w",
                             "osm_id": "osm_id", "angle": "angle"},
            context=context,
        )
        # TrafficDataMatcher detects osm_id/angle and uses the manual match.
        match_kwargs = {}
    elif city == "ticino":
        file_path = context.stage("analysis.counts.cantons.ticino")
        counts = Counts(file_path=file_path, id_column="id",
                        columns_to_keep={"flow": "flow", "flow_w": "flow_w"}, context=context)
        match_kwargs = dict(mode="bidirectional", search_radius=30,
                            station_overrides=TICINO_STATION_OVERRIDES)
    elif city == "thurgau":
        file_path = context.stage("analysis.counts.cantons.thurgau")
        counts = Counts(file_path=file_path, id_column="id",
                        columns_to_keep={"flow": "flow", "flow_w": "flow_w"}, context=context)
        match_kwargs = dict(mode="bidirectional", search_radius=30,
                            station_overrides=THURGAU_STATION_OVERRIDES)
    elif city == "fribourg":
        file_path = context.stage("analysis.counts.cantons.fribourg")
        counts = Counts(file_path=file_path, id_column="id",
                        columns_to_keep={"flow": "flow", "flow_w": "flow_w"}, context=context)
        match_kwargs = dict(mode="bidirectional", search_radius=30)
    elif city == "annemasse":
        file_path = context.stage("analysis.counts.cantons.annemasse")
        counts = Counts(
            file_path=file_path,
            id_column="OBJECTID",
            columns_to_keep={"TJM": "flow"}, # we do not have the flow_w option and we still need to calibrate it, so we use the TJM as a proxy for flow_w
            context=context,
        )
        match_kwargs = dict(
            mode="bidirectional",
            search_radius=20,
        )
    else:
        raise ValueError(f"Unsupported city {city}")

    matcher = TrafficDataMatcher()
    matched = matcher.match(network=network, counts=counts, **match_kwargs)
    if city in ("geneva", "geneva_transcality"):
        counts, matched = filter_counts(context, counts, matched, network, city)
    if city in ("geneva_transcality", "lausanne_transcality") and not matched.empty:
        counts, matched = aggregate_counts_by_link(
            counts, matched, network, city=city,
            source_audit_path=os.path.join(context.path(), f"source_selection_{city}.csv"),
        )

    flow_col = "flow_w" if context.config("only_weekday") and "flow_w" in counts.counts.columns else "flow"
    station_flows = counts.counts[["id", flow_col]].rename(columns={flow_col: "flow"})

    aggregation = {
        "link_id": list,
        "distance": list,
    }
    if "is_station_override" in matched:
        aggregation["is_station_override"] = "max"
    grouped = matched.groupby("id", as_index=False).agg(aggregation)
    grouped["city"] = city

    return station_flows.merge(grouped, on="id", how="inner")


def validate(context):
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for name in ("cantons/ch_overrides.py", "run_utils.py", "matching/matcher.py",
                 "matching/station_overrides.py", "matching/road_matching.py", "cantons/ticino.py", "cantons/thurgau.py",
                 "matching/counts.py", "runs/geneva_transcality.py", "cantons/lausanne_transcality.py"):
        digest.update((root / name).read_bytes())
    return digest.hexdigest()
