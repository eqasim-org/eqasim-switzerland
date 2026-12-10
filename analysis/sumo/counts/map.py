"""Adapt SUMO comparisons to the shared interactive traffic-count map."""

import json
from urllib.parse import quote

import geopandas as gpd
import numpy as np
from matplotlib import colormaps
from shapely.geometry import LineString
from shapely.ops import nearest_points

from analysis.counts.matching.plots import Plotter


def write_map(frame, matches, roads, daily, hourly, path):
    """Use the same controls, GEH curve and selection tools as MATSim counts."""
    points = frame.rename(
        columns={"observed": "flow", "percent_difference": "pdiff", "difference": "adiff"}
    ).copy()
    # Keep the report's mean-hour, all-lane GEH unchanged.
    points["geh"] = points.geh_mean_hour
    links = matches.groupby("id").link_id.agg(list)
    points["matched_link_ids"] = [links.get(station, []) for station in points.id]
    points["match_distance_m"] = points.id.map(matches.groupby("id").distance.max())
    profiles = {station: group for station, group in hourly.groupby("id")}
    points["daily_profile"] = [
        simulated_profile(profiles[row.id])
        if row.compared and row.id in profiles else ""
        for row in points.itertuples()
    ]

    # Preserve full directed curves and connectors when a station is selected.
    roads = roads.loc[roads.link_id.isin(matches.link_id)].copy()
    points = add_match_geometry(points, roads)
    roads = roads.merge(daily, on="link_id", how="left", validate="one_to_one")
    upper = roads.simulated_flow.quantile(0.95)
    upper = max(float(upper), 1.0) if np.isfinite(upper) else 1.0
    roads["_flow_color"] = [
        [int(channel * 255) for channel in colormaps["viridis"](min(flow / upper, 1))[:3]] + [230]
        if np.isfinite(flow) else [128, 128, 128, 180]
        for flow in roads.simulated_flow
    ]

    # Only supplied fields are offered; no observed hourly profile or bounds exist.
    fields = [
        *Plotter.FLOW_MAP_TOOLTIP_FIELDS, "source", "station_id", "year", "period",
        "mode", "direction", "angle", "osm_id", "match_status", "compared",
        "matched_lanes", "match_distance_m", "daily_profile",
    ]
    fields = [field for field in fields if field in points]
    Plotter.create_map(
        roads.to_crs(4326),
        data_to_show=["link_id", "simulated_flow", "num_lanes"],
        point_gdf=points[[*fields, "geometry", "_matched_paths", "_connector_paths"]].to_crs(4326),
        point_data_to_show=fields,
        path_to_save=str(path),
        path_color_column="_flow_color",
        path_color_legend={
            "label": "SUMO link flow (vehicles/day; colors clipped at P95)",
            "lower": 0, "upper": upper,
            "colors": ["#440154", "#31688e", "#35b779", "#fde725"],
        },
        # A self-contained style URL works with Pydeck's key-free CARTO provider.
        map_style="data:application/json," + quote(json.dumps({
            "version": 8,
            "sources": {"swisstopo": {
                "type": "raster", "tileSize": 256, "maxzoom": 18,
                "tiles": ["https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.pixelkarte-grau/default/current/3857/{z}/{x}/{y}.jpeg"],
                "attribution": "&copy; swisstopo",
            }},
            "layers": [{"id": "swisstopo", "type": "raster", "source": "swisstopo"}],
        })),
    )


def add_match_geometry(points, roads):
    """Attach selected edge paths and metric-nearest station connectors."""
    metric = points.to_crs(2056)
    shapes = roads.to_crs(2056).set_index("link_id").geometry
    paths, connectors = [], []
    for row in metric.itertuples():
        selected = [shapes[link] for link in row.matched_link_ids if link in shapes]
        segments = [LineString([row.geometry, nearest_points(row.geometry, shape)[1]])
                    for shape in selected]
        paths.append([path for shape in gpd.GeoSeries(selected, crs=2056).to_crs(4326)
                      for path in Plotter.extract_paths(shape)])
        connectors.append([path for shape in gpd.GeoSeries(segments, crs=2056).to_crs(4326)
                           for path in Plotter.extract_paths(shape)])
    result = points.copy()
    result["_matched_paths"] = paths
    result["_connector_paths"] = connectors
    return result


def simulated_profile(profile):
    """Small hourly SVG showing simulation only, without invented observations."""
    hours = profile.hour.to_numpy(dtype=float)
    flow = profile.simulated_flow.to_numpy(dtype=float)
    finite = np.isfinite(hours) & np.isfinite(flow)
    hours, flow = hours[finite], flow[finite]
    if not len(hours):
        return ""
    maximum = max(float(flow.max()), 1.0)
    line = " ".join(f"{40 + (hour + 0.5) / 24 * 290:.1f},{130 - value / maximum * 100:.1f}"
                    for hour, value in sorted(zip(hours, flow)))
    ticks = "".join(f'<text x="{40 + hour / 24 * 290:.1f}" y="148" text-anchor="middle">{hour}</text>'
                    for hour in (0, 6, 12, 18, 24))
    return (
        '<svg viewBox="0 0 340 160" role="img" aria-label="SUMO simulated hourly flow" '
        'style="background:white;font:10px sans-serif;fill:#333">'
        '<text x="40" y="16">SUMO simulated flow (vehicles/hour)</text>'
        '<path d="M40 30V130H330" fill="none" stroke="#555"/>'
        f'<text x="3" y="37">{maximum:.0f}</text><text x="25" y="133">0</text>'
        f'<polyline points="{line}" fill="none" stroke="#d95f02" stroke-width="2"/>'
        f'{ticks}</svg>'
    )
