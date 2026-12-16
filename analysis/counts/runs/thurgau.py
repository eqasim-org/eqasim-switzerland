"""Traffic-count comparisons for Thurgau."""
import hashlib
from pathlib import Path

from ..cantons.thurgau import STATION_OSM_OVERRIDES
from ..matching.counts import Counts
from ..matching.matcher import TrafficDataMatcher
from ..matching.plots import Plotter
from ..matching.results import save_count_results
from ..matching.detailed_statistics import add_point_details
from ..paths import configure_simulation_path, get_analysis_output_path, matches_found

ROAD_TYPES = ["motorway", "trunk", "primary", "secondary", "tertiary",
              "motorway_link", "trunk_link", "primary_link", "secondary_link"]


def configure(context):
    context.stage("analysis.counts.cantons.thurgau")
    context.stage("analysis.counts.matching.network")
    context.stage("analysis.counts.matching.compare")
    context.stage("data.spatial.swiss_border")
    context.config("input_downsampling")
    context.config("only_weekday", default=True)
    configure_simulation_path(context)


def execute(context):

    # Load the prepared observations and simulation network.

    city = "thurgau"
    output = Path(get_analysis_output_path(context))
    output.mkdir(parents=True, exist_ok=True)
    counts = Counts(file_path=context.stage("analysis.counts.cantons.thurgau"),
                    id_column="id", columns_to_keep={"flow": "flow", "flow_w": "flow_w"}, context=context)
    network = context.stage("analysis.counts.matching.network")

    # Match both directions and record the matching audit.

    matched = TrafficDataMatcher().match(network=network, counts=counts,
                                        mode="bidirectional", search_radius=30,
                                        station_overrides=STATION_OSM_OVERRIDES)
    audit = counts.counts[["id", "geometry"]].copy()
    audit["matched"] = audit.id.isin(matched.id)
    audit.drop(columns="geometry").to_csv(Path(context.path()) / "matching_audit.csv", index=False)
    matched.drop(columns=["geometry", "road_geometry"], errors="ignore").to_csv(
        Path(context.path()) / "matched_links.csv", index=False)
    if not matches_found(matched, city):
        return None

    # Compare observed and simulated daily flow.

    comparison = context.stage("analysis.counts.matching.compare")
    flows = comparison.compare_flow_total_efficient(
        counts, matched, network, sample_size=context.config("input_downsampling"), get_average=False,
        flow_col="flow_w" if context.config("only_weekday") else "flow")
    if not matches_found(flows, city, source="simulation flow results"):
        return None
    matched = matched.loc[matched.id.isin(flows.id)].copy()
    result = save_count_results(city, matched, flows, context.path())

    # Generate the GEH scatter plot, road-category plot and HTML map.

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


def validate(context):
    root = Path(__file__).parents[1]
    digest = hashlib.sha256()
    for name in ("matching/counts.py", "matching/matcher.py", "matching/plots.py",
                 "matching/results.py", "matching/detailed_statistics.py",
                 "matching/station_overrides.py", "matching/road_matching.py", "cantons/thurgau.py"):
        digest.update((root / name).read_bytes())
    return digest.hexdigest()
