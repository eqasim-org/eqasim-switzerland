"""Shared offline preparation and comparisons for additional cantonal authorities."""
import hashlib
import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from .matching.counts import Counts
from .matching.detailed_statistics import add_point_details
from .matching.matcher import TrafficDataMatcher
from .matching.plots import Plotter
from .matching.results import save_count_results
from .paths import configure_simulation_path, get_analysis_output_path, matches_found

logger = logging.getLogger("synpp")
CANTONS = ("ticino", "thurgau", "fribourg")
SEARCH_RADIUS_M = 30
ROAD_TYPES = ["motorway", "trunk", "primary", "secondary", "tertiary",
              "motorway_link", "trunk_link", "primary_link", "secondary_link"]


def configure_counts(context, city):
    context.config("data_path")
    context.config("counts_path", default=str(Path(context.config("data_path")) / "traffic_counts"))
    context.config(f"analysis.counts.{city}_year", default=2025)
    context.stage("analysis.counts.cantons.ch")


def export_counts(context, city, counts):
    """Retain genuine weekday counts and remove existing federal observations."""
    counts = counts.copy()
    valid = np.isfinite(counts[["flow", "flow_w"]]).all(axis=1) & counts.flow_w.gt(0) & counts.flow.gt(0)
    counts = counts.loc[valid & counts.geometry.notna() & ~counts.geometry.is_empty].copy()
    station_file, _, _ = context.stage("analysis.counts.cantons.ch")
    federal = pd.read_excel(station_file, skiprows=10)
    federal.columns = [str(column).split()[1] for column in federal.columns]
    xy = federal[["Ost", "Nord"]].apply(pd.to_numeric, errors="coerce")
    geometry = gpd.GeoSeries(gpd.points_from_xy(xy.Ost, xy.Nord), crs=2056)
    overlapping, _ = geometry.sindex.query(counts.to_crs(2056).geometry, predicate="dwithin", distance=10)
    duplicate = np.zeros(len(counts), dtype=bool)
    duplicate[overlapping] = True
    if city == "ticino":
        # Ticino's N_USTRA is the same official federal station identifier.
        federal_ids = pd.to_numeric(federal["Numéro"], errors="coerce").dropna().astype(int)
        duplicate |= pd.to_numeric(counts.station_id, errors="coerce").isin(federal_ids).to_numpy()
    counts.loc[duplicate].drop(columns="geometry").to_csv(Path(context.path()) / "federal_duplicates.csv", index=False)
    logger.info("%s: %d usable weekday stations; %d already covered by ASTRA.", city, len(counts), duplicate.sum())
    counts = counts.loc[~duplicate].copy()
    counts["id"] = city + ":" + counts.station_id.astype(str)
    if not counts.id.is_unique:
        raise ValueError(f"{city} has duplicate station IDs for the selected year")
    output = Path(context.path()) / "processed_data.gpkg"
    counts.to_file(output, driver="GPKG")
    counts.drop(columns="geometry").to_csv(Path(context.path()) / "processed_daily_counts.csv", index=False)
    return str(output)


def validate_counts(context, city, filenames):
    root = Path(context.config("counts_path")) / city.capitalize()
    digest = hashlib.sha256(Path(__file__).read_bytes())
    for name in filenames:
        path = root / name
        stat = path.stat()
        digest.update(f"{path}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def configure_run(context, city):
    context.stage(f"analysis.counts.cantons.{city}")
    context.stage("analysis.counts.matching.network")
    context.stage("analysis.counts.matching.compare")
    context.stage("data.spatial.swiss_border")
    context.config("input_downsampling")
    context.config("only_weekday", default=True)
    configure_simulation_path(context)


def execute_run(context, city, *, id_column="id", search_radius=SEARCH_RADIUS_M):
    """Match complete two-way stations and write the standard comparisons."""
    output = Path(get_analysis_output_path(context))
    output.mkdir(parents=True, exist_ok=True)
    counts = load_counts(context, city, id_column=id_column)
    network = context.stage("analysis.counts.matching.network")
    matched = match_counts(counts, network, search_radius=search_radius)
    audit = counts.counts[["id", "geometry"]].copy()
    audit["matched"] = audit.id.isin(matched.id)
    audit.drop(columns="geometry").to_csv(Path(context.path()) / "matching_audit.csv", index=False)
    matched.drop(columns=["geometry", "road_geometry"], errors="ignore").to_csv(
        Path(context.path()) / "matched_links.csv", index=False)
    if not matches_found(matched, city):
        return None
    comparison = context.stage("analysis.counts.matching.compare")
    flows = comparison.compare_flow_total_efficient(
        counts, matched, network, sample_size=context.config("input_downsampling"), get_average=False,
        flow_col="flow_w" if context.config("only_weekday") else "flow")
    if not matches_found(flows, city, source="simulation flow results"):
        return None
    matched = matched.loc[matched.id.isin(flows.id)].copy()
    result = save_count_results(city, matched, flows, context.path())
    plotter = Plotter()
    plotter.plot_flow(flows, counts=counts, title=f"Observed vs Simulated Traffic Flows ({city.capitalize()})",
                      output_file=str(output / f"flow_comparaison_{city}.png"),
                      show_geh=True, directions_represented=2, period_hours=24)
    plotter.plot_flow_by_road_type(flows, network, matched, counts, distance_to_border=0,
                                 title=f"Observed vs Simulated Flow by Road Type ({city.capitalize()})",
                                 output_file=str(output / f"flow_by_road_type_{city}.png"))
    points = Plotter.prepare_flow_map_points(counts.counts, flows)
    points, details = add_point_details(points, comparison.get_detailed_statistics(), context.config("input_downsampling"))
    border = context.stage("data.spatial.swiss_border").to_crs(4326)
    Plotter.create_map(network.get_ways(road_types=ROAD_TYPES).to_crs(4326),
                       data_to_show=["link_id"], point_gdf=[points.to_crs(4326)],
                       point_data_to_show=[*Plotter.FLOW_MAP_TOOLTIP_FIELDS, *details],
                       border=border, cut_network=True,
                       path_to_save=str(output / f"counts_on_network_{city}.html"))
    return result


def load_counts(context, city, *, id_column="id"):
    return Counts(file_path=context.stage(f"analysis.counts.cantons.{city}"), id_column=id_column,
                  columns_to_keep={"flow": "flow", "flow_w": "flow_w"}, context=context)


def match_counts(counts, network, *, search_radius=SEARCH_RADIUS_M):
    return TrafficDataMatcher().match(network=network, counts=counts,
                                      mode="bidirectional", search_radius=search_radius)
