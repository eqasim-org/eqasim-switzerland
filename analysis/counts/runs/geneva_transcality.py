"""Compare Transcality directional counts with MATSim flows."""

import copy
import json
import logging
import os

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely.geometry import LineString
from shapely.ops import nearest_points

from ..matching.counts import Counts
from ..matching.matcher import TrafficDataMatcher
from ..matching.plots import Plotter
from ..matching.results import save_count_results
from ..matching.detailed_statistics import point_details
from ..construction_sites import configure_filter, filter_counts, annotate_counts
from ..paths import configure_simulation_path, get_analysis_output_path, matches_found


logger = logging.getLogger("synpp")


ROAD_TYPES_TO_SHOW = [
    "motorway",
    "trunk",
    "primary",
    "motorway_link",
    "trunk_link",
    "primary_link",
    "secondary",
    "secondary_link",
    "tertiary",
]


def configure(context, *, counts_stage="analysis.counts.cantons.geneva_transcality",
              construction_sites=True):
    if construction_sites:
        configure_filter(context, for_map=True)
    else:
        context.config("analysis.counts.exclude_construction_sites", default=True)
    context.stage(counts_stage)
    context.stage("analysis.counts.matching.network")
    context.stage("analysis.counts.matching.compare")
    context.stage("data.spatial.swiss_border")
    context.config("input_downsampling")
    context.config("only_weekday", default=True)
    configure_simulation_path(context)


def execute(context, *, counts_stage="analysis.counts.cantons.geneva_transcality",
            comparison_stage="analysis.counts.matching.compare", peak_hours=None,
            city="geneva_transcality", construction_sites=True):

    # Prepare the output location and comparison period.

    if peak_hours is not None:
        city += "_peak_hour"
    period_hours = 24 if peak_hours is None else peak_hours[1] - peak_hours[0]
    period = "daily" if peak_hours is None else f"{peak_hours[0]:02d}:00–{peak_hours[1]:02d}:00"
    label = city if peak_hours is None else f"{city} {period}"
    flow_unit = "vehicles/day" if peak_hours is None else f"vehicles/{period}"
    sample_size = context.config("input_downsampling")
    output_directory = get_analysis_output_path(context)
    if peak_hours is not None:
        output_directory = os.path.join(output_directory, f"{city}_{peak_hours[0]:02d}-{peak_hours[1]:02d}")
    os.makedirs(output_directory, exist_ok=True)

    # Match detectors by OSM provenance and direction, then aggregate by link.

    counts = Counts(
        file_path=context.stage(counts_stage),
        id_column="OBJECTID",
        columns_to_keep={
            "flow": "flow",
            "flow_lower": "flow_lower",
            "flow_upper": "flow_upper",
            "osm_id": "osm_id",
            "angle": "angle",
            "source": "source",
            "detector_ids": "detector_ids",
            "profile_json": "profile_json",
        },
        context=context,
    )
    network = context.stage("analysis.counts.matching.network")
    matched = TrafficDataMatcher().match(network=network, counts=counts, mode="directional")
    if construction_sites:
        counts = annotate_counts(context, counts, matched, network, city)
    else:
        counts.count_data["construction_affected"] = False
        counts.count_data["construction_reason"] = ""
    if not matches_found(matched, city):
        return None

    # Record the actual simulation link matched to each detector.
    audit = matched[["id", "link_id", "distance", *[
        column for column in ("match_method", "angle_difference", "reference_distance") if column in matched
    ]]].copy()
    audit["simulation_link_id"] = audit["link_id"]
    audit.merge(
        counts.counts.drop(columns="geometry"), on="id", validate="one_to_one"
    ).to_csv(os.path.join(context.path(), "detector_matches.csv"), index=False)
    counts, matched = aggregate_counts_by_link(
        counts, matched, network, city=city,
        source_audit_path=os.path.join(context.path(), "source_selection.csv"),
    )

    # Compare observed totals with the simulated flows for the same period.

    comparison = context.stage(comparison_stage)
    flows = comparison.compare_flow_total_efficient(
        counts,
        matched,
        network,
        sample_size=sample_size,
        get_average=False,
        flow_col="flow",
    )
    if not matches_found(flows, city, source="simulation flow results"):
        return None

    metadata_columns = [
        "id",
        "flow_lower",
        "flow_upper",
        "source",
        "detector_ids",
        "profile_json",
        "station_ids",
        "detector_count",
        "construction_affected",
        "construction_reason",
    ]
    flows = flows.merge(counts.counts[metadata_columns], on="id", how="left")
    flows["period_hours"] = period_hours
    if peak_hours is not None:
        flows["flow_period"] = period
    flows["bounds_status"] = np.select(
        [
            flows["simulated_flow"] < flows["flow_lower"],
            flows["simulated_flow"] > flows["flow_upper"],
        ],
        ["Below lower bound", "Above upper bound"],
        default="Within bounds",
    )

    # Keep construction flags in HTML; apply exclusions to scatter plots.

    save_map(context, counts, flows, network, comparison, sample_size, output_directory, city, peak_hours, period, flow_unit)
    if construction_sites:
        counts, matched = filter_counts(context, counts, matched, network, city)
    flows = flows[flows.id.isin(counts.counts.id)].copy()
    if not matches_found(flows, city, source="construction-filtered observations"):
        return None

    plotter = Plotter()

    result_path = save_count_results(city, matched, flows, context.path())
    plotter.plot_flow(
        flows=flows,
        counts=counts,
        distance_to_border=2000,
        title=f"Observed vs Simulated Traffic Flows ({label})",
        output_file=os.path.join(output_directory, f"flow_comparaison_{city}.png"),
        show_range=True,
        show_geh=True,
        directions_represented=1,
        period_hours=period_hours,
        flow_unit=flow_unit,
    )
    plotter.plot_flow(
        flows=closest_counts_within_bounds(flows),
        counts=counts,
        distance_to_border=2000,
        title=f"Closest Counts Within Bounds vs Simulation\n({label}, optimistic comparison)",
        output_file=os.path.join(output_directory, f"flow_comparaison_{city}_closest_bounds.png"),
        show_range=True,
        show_geh=True,
        directions_represented=1,
        period_hours=period_hours,
        flow_unit=flow_unit,
    )
    plotter.plot_flow_by_road_type(
        flows,
        network,
        matched,
        counts,
        distance_to_border=0,
        title=f"Average Observed vs Simulated Flow by Highway Type\n({label}, {flow_unit})",
        output_file=os.path.join(output_directory, f"flow_by_road_type_{city}.png"),
    )
    plotter.plot_flow_by_source(
        flows,
        output_file=os.path.join(output_directory, f"flow_by_source_{city}.png"),
        title=f"Observed vs Simulated Flow by Counting Source ({label})",
        flow_unit=flow_unit,
    )
    plotter.plot_flow_bounds(
        flows,
        output_file=os.path.join(output_directory, f"flow_bounds_{city}.png"),
        title=f"{label} simulated flows relative to observed Q25–Q75 bounds",
        flow_unit=flow_unit,
    )

    return result_path


def save_map(context, counts, flows, network, comparison, sample_size, output_directory,
             city, peak_hours, period, flow_unit):
    points = Plotter.prepare_flow_map_points(counts.counts, flows).merge(
        flows[
            [
                "id",
                "flow_lower",
                "flow_upper",
                "bounds_status",
                "source",
                "detector_ids",
                "profile_json",
            ]
        ],
        on="id",
        how="left",
    )
    # Enrich only Transcality HTML; comparison metrics and calibration stay unchanged.

    detailed = comparison.get_detailed_statistics()
    tooltip_fields = list(Plotter.TRANSCALITY_FLOW_MAP_TOOLTIP_FIELDS)
    profiles = []
    for index, row in points.iterrows():
        details, simulated_profile = point_details(row.matched_link_ids, detailed, sample_size, peak_hours)
        for field, value in details.items():
            points.loc[index, field] = value
            if field not in tooltip_fields:
                tooltip_fields.insert(-1, field)
        profiles.append(Plotter.flow_profile_svg(row.profile_json, simulated_profile))
    points["daily_profile"] = profiles
    points = add_match_geometry(points, network)
    points = gpd.GeoDataFrame(points, geometry="geometry", crs=counts.counts.crs).to_crs(
        epsg=4326
    )

    colored_links, legend = prepare_flow_colored_links(
        network,
        comparison.get_link_stats(),
        sample_size,
        ROAD_TYPES_TO_SHOW,
    )
    if peak_hours is not None:
        colored_links["flow_period"] = period
        legend["label"] = f"Simulated link flow ({flow_unit}; colors clipped at P95)"
    border = gpd.GeoDataFrame(
        context.stage("data.spatial.swiss_border").to_crs(epsg=4326)
    )
    Plotter.create_map(
        colored_links.to_crs(epsg=4326),
        data_to_show=["link_id", "simulated_flow"] + (["flow_period"] if peak_hours is not None else []),
        point_gdf=[points],
        point_data_to_show=tooltip_fields,
        border=border,
        cut_network=True,
        path_color_column="_flow_color",
        path_color_legend=legend,
        show_construction=not context.config("analysis.counts.exclude_construction_sites"),
        path_to_save=os.path.join(output_directory, f"counts_on_network_{city}.html"),
    )


def add_match_geometry(points, network):
    """Keep directed link curves and metric-nearest connectors for map selection."""
    metric_points = points.to_crs(2056)
    ids = {str(link) for links in points.matched_link_ids for link in links}
    roads = network.get_link_geometries(list(ids)).to_crs(2056).set_index("link_id")
    roads.index = roads.index.astype(str)
    paths, connectors = [], []
    for _, row in metric_points.iterrows():
        shapes = [roads.loc[str(link), "geometry"] for link in dict.fromkeys(row.matched_link_ids)
                  if str(link) in roads.index]
        lines = [LineString([row.geometry, nearest_points(row.geometry, shape)[1]]) for shape in shapes]
        paths.append([path for shape in gpd.GeoSeries(shapes, crs=2056).to_crs(4326)
                      for path in Plotter.extract_paths(shape)])
        connectors.append([path for shape in gpd.GeoSeries(lines, crs=2056).to_crs(4326)
                           for path in Plotter.extract_paths(shape)])
    result = points.copy()
    result["_matched_paths"] = paths
    result["_connector_paths"] = connectors
    return result


def closest_counts_within_bounds(flows):
    """Return a plot-only copy with the count closest to simulation in its envelope.

    This is an optimistic comparison, not a replacement for observed counts.
    """
    adjusted = flows.copy()
    columns = ["simulated_flow", "flow_lower", "flow_upper"]
    values = adjusted[columns].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (adjusted["flow_lower"] > adjusted["flow_upper"]).any():
        raise ValueError("Closest-bound comparison requires finite flows and ordered bounds.")
    adjusted["flow"] = adjusted["simulated_flow"].clip(
        lower=adjusted["flow_lower"], upper=adjusted["flow_upper"]
    )
    return adjusted


def prepare_flow_colored_links(network, link_stats, sample_size, road_types):
    """Attach full-scale simulated flows and viridis colors to real link shapes."""
    roads = network.get_ways(road_types=road_types).copy()
    roads = roads.dropna(subset=["link_id"])
    roads["link_id"] = roads["link_id"].astype(str)

    simulated = link_stats[["link_id", "flow"]].copy()
    simulated["link_id"] = simulated["link_id"].astype(str)
    simulated["simulated_flow"] = pd.to_numeric(simulated["flow"], errors="coerce")
    if sample_size:
        simulated["simulated_flow"] /= sample_size
    simulated = simulated.groupby("link_id", as_index=False)["simulated_flow"].mean()
    roads = roads.merge(simulated, on="link_id", how="inner")
    roads = roads.dropna(subset=["simulated_flow"])
    if roads.empty:
        raise ValueError("No simulated link flows could be joined to network geometries.")

    upper = float(roads["simulated_flow"].quantile(0.95))
    if not np.isfinite(upper) or upper <= 0:
        upper = max(float(roads["simulated_flow"].max()), 1.0)
    colormap = plt.get_cmap("viridis")
    normalized = np.clip(roads["simulated_flow"].to_numpy() / upper, 0, 1)
    roads["_flow_color"] = [
        [int(red * 255), int(green * 255), int(blue * 255), 230]
        for red, green, blue, _ in colormap(normalized)
    ]
    roads["simulated_flow"] = roads["simulated_flow"].round(0).astype(int)
    legend = {
        "label": "Simulated link flow (vehicles/day; colors clipped at P95)",
        "lower": 0,
        "upper": upper,
        "colors": ["#440154", "#31688e", "#35b779", "#fde725"],
    }
    return gpd.GeoDataFrame(roads, geometry="geometry", crs=network.crs), legend


def aggregate_counts_by_link(counts, matched, network, *, city="geneva_transcality", source_audit_path=None):
    """Sum detector observations once per directed simulation link.

    Bounds are summed envelopes, not quantiles of the daily total. A group
    remains directional regardless of how many detectors contributed to it.
    """
    if not counts.counts["id"].is_unique or not matched["id"].is_unique:
        raise ValueError("Transcality requires one observation and one directional match per detector.")
    observations = matched.merge(
        counts.counts.drop(columns="geometry"), on="id", validate="one_to_one"
    )
    observations["simulation_link_id"] = observations["link_id"]
    if observations["simulation_link_id"].isna().any():
        raise ValueError("A Transcality match has no corresponding simulation link.")

    if city == "lausanne_transcality":
        from ..cantons.lausanne_transcality import select_sources_per_link
        observations, audit = select_sources_per_link(observations)
        if source_audit_path is not None:
            audit.to_csv(source_audit_path, index=False)

    rows, matches = [], []
    for link_id, group in observations.groupby("simulation_link_id", sort=True):
        first = group.iloc[0]
        observation_id = f"{city}:link:{link_id}"
        profile = sum_profiles(group["profile_json"])
        rows.append({
            "id": observation_id,
            "geometry": first["geometry"],
            "flow": group["flow"].sum(),
            "flow_lower": group["flow_lower"].sum(),
            "flow_upper": group["flow_upper"].sum(),
            "source": " + ".join(sorted(group["source"].unique())),
            "detector_ids": ", ".join(group["detector_ids"].astype(str)),
            "station_ids": group["id"].tolist(),
            "detector_count": len(group),
            "construction_affected": bool(group.get("construction_affected", pd.Series(False, index=group.index)).any()),
            "construction_reason": ", ".join(sorted(set(group.get("construction_reason", pd.Series(dtype=str)).dropna()) - {""})),
            "profile_json": profile,
        })
        # Retain a representative detailed segment for geometry/road metadata;
        # Keep one match per simulation link after combining detector counts.
        matches.append({
            "id": observation_id,
            "geometry": first["geometry"],
            "link_id": first["link_id"],
            "road_geometry": first["road_geometry"],
            "distance": first["distance"],
        })

    grouped_counts = copy.copy(counts)
    grouped_counts.count_data = gpd.GeoDataFrame(rows, geometry="geometry", crs=counts.counts.crs)
    grouped_counts.count_stations = grouped_counts.count_data[["id", "geometry"]].copy()
    grouped_matches = gpd.GeoDataFrame(matches, geometry="geometry", crs=matched.crs)
    logger.info("Aggregated %d Transcality detectors into %d directed simulation links.",
                len(observations), len(rows))
    return grouped_counts, grouped_matches


def sum_profiles(profiles):
    """Sum hourly profiles by hour, preserving their lower/upper envelopes."""
    totals = np.zeros((3, 24), dtype=float)
    for value in profiles:
        profile = json.loads(value)
        hours = np.asarray(profile["hour"])
        if sorted(hours.tolist()) != list(range(24)):
            raise ValueError("Each Transcality detector profile must contain hours 0–23 exactly once.")
        for index, field in enumerate(("flow", "lower", "upper")):
            values = np.asarray(profile[field], dtype=float)
            if values.shape != (24,) or not np.isfinite(values).all():
                raise ValueError(f"Invalid Transcality hourly {field} profile.")
            totals[index, hours.astype(int)] += values
    return json.dumps({"hour": list(range(24)), **{
        field: totals[index].round(2).tolist()
        for index, field in enumerate(("flow", "lower", "upper"))
    }}, separators=(",", ":"))
