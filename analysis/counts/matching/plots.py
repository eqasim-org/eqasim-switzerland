#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr 29 09:34:19 2025

@author: dabdelkader
"""

import json
from html import escape
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns        
import pandas as pd
import geopandas as gpd
from .counts import Counts
from .detailed_statistics import DETAIL_COLOR_LABELS, SWISS_RATIO, FOREIGN_SHARE
from .network import RoadNetwork
import numpy as np
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import pydeck as pdk
import folium
from typing import Union
from sklearn.metrics import r2_score
from .road_matching import ROAD_TYPE_PRIORITY
from shapely.ops import unary_union
from shapely.geometry import GeometryCollection, LineString, MultiLineString

import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
FLOW_MAP_TOOLTIP_FIELDS = [
    "id",
    "matched_link_ids",
    "flow",
    "simulated_flow",
    "pdiff",
    "adiff",
    "geh",
]
TRANSCALITY_FLOW_MAP_TOOLTIP_FIELDS = [
    *FLOW_MAP_TOOLTIP_FIELDS,
    "flow_lower",
    "flow_upper",
    "bounds_status",
    "source",
    "detector_ids",
    "daily_profile",
]
FLOW_MAP_FIELD_LABELS = {
    "construction_affected": "Construction affected",
    "construction_reason": "Construction flag reason",
    "link_id": "Link ID",
    "id": "Station",
    "matched_link_ids": "Matched link ID(s)",
    "flow": "Traffic count (vehicles/day)",
    "simulated_flow": "Simulated flow (vehicles/day)",
    "pdiff": "Percentage difference (%)",
    "adiff": "Absolute difference (vehicles/day)",
    "geh": "GEH",
    "flow_lower": "Daily lower bound (vehicles/day)",
    "flow_upper": "Daily upper bound (vehicles/day)",
    "bounds_status": "Simulation vs. observed bounds",
    "source": "Source",
    "detector_ids": "Detector ID(s)",
    "daily_profile": "Observed daily profile",
    "crossborder_share_pct": "Cross-border share of MATSim car flow (%)",
    "crossborder_flow": "Cross-border agent flow (vehicles/day)",
    "swiss_resident_share_pct": "Swiss residents among cross-border car users (%)",
    "from_stop_name": "From stop",
    "to_stop_name": "To stop",
    "lines": "Line(s)",
    "crossborder_pt_flow": "Cross-border PT riders/day",
    "crossborder_pt_share_pct": "Cross-border share of PT riders (%)",
    "from_stop_total_activity": "MATSim total boardings+alightings, from stop (all agents/day)",
    "to_stop_total_activity": "MATSim total boardings+alightings, to stop (all agents/day)",
    "stop_name": "Stop",
    "official_total_activity": "MATSim total boardings+alightings (all agents/day)",
}



def GEH(x_d, y_d, return_vector=False, directions_represented=2, period_hours=24):
    """Compute hourly GEH from period totals and represented direction count.

    ``directions_represented`` is 1 for directional observations (for example,
    Geneva and Zurich) and 2 for observations aggregated across both road
    directions. It may be either a scalar or one value per observation.
    """
    directions = np.asarray(directions_represented, dtype=float)
    if np.any(~np.isfinite(directions)) or np.any(directions <= 0):
        raise ValueError("directions_represented must contain positive values")

    duration = np.asarray(period_hours, dtype=float)
    if np.any(~np.isfinite(duration)) or np.any(duration <= 0):
        raise ValueError("period_hours must contain positive values")
    x = np.asarray(x_d, dtype=float) / duration / directions
    y = np.asarray(y_d, dtype=float) / duration / directions
    geh_values = np.sqrt(2 * (x - y) ** 2 / (x + y + 1e-6))
    if return_vector:
        return geh_values
    geh_within_3 = int(np.sum(geh_values <= 3))
    geh_within_5 = int(np.sum(geh_values <= 5))
    geh_within_7 = int(np.sum(geh_values <= 7))
    geh_within_10 = int(np.sum(geh_values <= 10))
    n_points = len(geh_values)
    geh_within_3_pct = (geh_within_3 / n_points) * 100
    geh_within_5_pct = (geh_within_5 / n_points) * 100
    geh_within_7_pct = (geh_within_7 / n_points) * 100
    geh_within_10_pct = (geh_within_10 / n_points) * 100
    return geh_within_3_pct, geh_within_5_pct, geh_within_7_pct, geh_within_10_pct

def SGV(x_d,y_d):
    f = 10_000
    n_points = len(x_d)
    x = x_d / 2 # this is because these counts or for two directions
    y = y_d / 2 # this is because these counts or for two directions
    sqv = 1/( 1 + np.sqrt(  (y-x)**2/(f*x)  ) )
    sqv_09_pct = round(np.sum(sqv >= 0.9) / n_points * 100, 1)
    sqv_085_pct = round(np.sum(sqv >= 0.85) / n_points * 100, 1)
    sqv_08_pct = round(np.sum(sqv >= 0.8) / n_points * 100, 1)
    sqv_07_pct = round(np.sum(sqv >= 0.7) / n_points * 100, 1)
    return sqv_09_pct, sqv_085_pct, sqv_08_pct, sqv_07_pct

class Plotter:
    FLOW_MAP_TOOLTIP_FIELDS = FLOW_MAP_TOOLTIP_FIELDS
    TRANSCALITY_FLOW_MAP_TOOLTIP_FIELDS = TRANSCALITY_FLOW_MAP_TOOLTIP_FIELDS

    @staticmethod
    def prepare_flow_map_points(points, flows, directions_represented=None):
        """Combine station locations and comparison metrics for an HTML map."""
        required = {"id", "flow", "simulated_flow", "pdiff", "adiff"}
        missing = required.difference(flows.columns)
        if missing:
            raise ValueError(
                "Flow map data is missing required columns: "
                + ", ".join(sorted(missing))
            )

        flow_columns = ["id", "flow", "simulated_flow", "pdiff", "adiff"]
        for optional_column in ("directions_represented", "matched_link_ids", "link_id", "period_hours", "flow_period", "construction_affected", "construction_reason"):
            if optional_column in flows.columns:
                flow_columns.append(optional_column)
        result = points[["id", "geometry"]].merge(
            flows[flow_columns],
            on="id",
            how="inner",
        )
        if "matched_link_ids" not in result.columns:
            if "link_id" in result.columns:
                result["matched_link_ids"] = result["link_id"].map(
                    lambda value: list(value)
                    if isinstance(value, (list, tuple, np.ndarray))
                    else [value]
                )
            else:
                result["matched_link_ids"] = [[] for _ in range(len(result))]

        if directions_represented is None:
            directions_represented = (
                result["directions_represented"]
                if "directions_represented" in result.columns
                else 2
            )
        result["directions_represented"] = directions_represented
        # Combining daily authorities with Transcality creates NaNs for stages
        # that do not provide duration metadata. Preserve explicit peak windows.
        result["period_hours"] = (
            result["period_hours"].fillna(24) if "period_hours" in result else 24
        )
        result["geh"] = GEH(
            result["flow"],
            result["simulated_flow"],
            return_vector=True,
            directions_represented=directions_represented,
            period_hours=result["period_hours"],
        )
        return gpd.GeoDataFrame(result, geometry="geometry", crs=points.crs)

    def plot_flow(self, flows, counts:Counts=None, output_file:str=None, 
                        distance_to_border:int=5000, title:str=None, show_range=False, show_geh=False,
                        remove_near_border=False, directions_represented=None,
                        period_hours=24, flow_unit="vehicles/day"):
        flows = flows.copy()
        flows = flows.sort_values("flow")
        
        if show_range:
            if not {"flow_lower", "flow_upper"}.issubset(flows.columns):
                flows = flows.merge(
                    counts.counts[["id", "flow_lower", "flow_upper"]],
                    on="id",
                    how="left",
                )
            flow_lower = flows.flow_lower
            flow_upper = flows.flow_upper
                            
        x = flows.flow
        y = flows.simulated_flow

        if remove_near_border:
            border_points = counts.get_near_border_ids(distance_to_border)
            flows = flows[~flows["id"].isin(border_points["id"])]
            x = flows.flow
            y = flows.simulated_flow
            logger.info(f"Points within {distance_to_border} meters to borders are removed from flow comparison plot!")

        if flows.empty:
            logger.warning("No count stations remain for the flow comparison plot; skipping it.")
            return

        # Create the figure
        plt.figure(figsize=(8, 8))
        
        # Scatter plot with better styling
        plt.scatter(x, y, alpha=0.6, edgecolor='k', linewidth=0.5, s=60, c='steelblue', label='Count stations')
        if show_range:
            xerr = [np.maximum(x - flow_lower,0), np.maximum(flow_upper - x,0)]
            plt.errorbar(
                x,
                y,
                xerr=xerr,
                fmt="o",
                ecolor="gray",
                alpha=0.6,
                label=f"Observed Q25–Q75 envelope ({flow_unit})",
            )
            
        # Plot 1:1 line
        max_val = max(x.max(), y.max()) * 1.05
        plt.plot([0, max_val], [0, max_val], 'k--', lw=1.5, label='1:1 Reference Line')
        
        # Optional: linear trend line (regression)
        slope = np.sum(x * y) / np.sum(x * x) 
        plt.plot(x, slope * x, color='crimson', lw=2, linestyle='-', label=f'Trend: y={slope:.2f} x')
        
        # Get R2
        r2 = r2_score(x,y) if len(x) >= 2 else np.nan
        
        include_border = False
        if counts is not None and distance_to_border>0:
            border_points = counts.get_near_border_ids(distance_to_border)
            border_flow = flows[flows["id"].isin(border_points["id"])]
            if not border_flow.empty:
                plt.scatter(border_flow.flow, border_flow.simulated_flow , 
                            alpha=0.6, s=10, c='orange', label=f"Within {distance_to_border} m to borders")            
                # Optional: linear trend line (regression)
                in_flow = flows[~flows["id"].isin(border_points["id"])].reset_index(drop=True)
                if len(in_flow) >= 2:
                    slope = np.sum(in_flow.flow * in_flow.simulated_flow) / np.sum(in_flow.flow * in_flow.flow)

                    plt.plot(x, slope * x, color='darkmagenta', lw=2, linestyle='-', label=f'Trend without borders: y={slope:.2f} x')
                    r2_in = r2_score(in_flow.flow, in_flow.simulated_flow)
                    include_border = True
            
        # Add R2 Score
        plt.text( 0.02 * max_val, 0.6 * max_val, 
                 f"$R^2$ = {r2:.3f}\n$R^2_{{\\mathrm{{in}}}}$ = {r2_in:.3f}" if include_border else f"$R^2$ = {r2:.3f}",            # text
                 fontsize=14,
                 color='crimson',
                 bbox=dict(facecolor='white', edgecolor='gray', boxstyle='round,pad=0.3')  # white box
                 )
        
        # Add GEH statistics
        if show_geh:
            if directions_represented is None:
                directions = (
                    flows.loc[x.index, "directions_represented"]
                    if "directions_represented" in flows.columns
                    else 2
                )
            else:
                directions = directions_represented
            geh = GEH(x, y, directions_represented=directions, period_hours=period_hours)
            plt.text( 0.7 * max_val, 0.02 * max_val, 
                    f"GEH ≤ 3: {geh[0]:.1f}%\nGEH ≤ 5: {geh[1]:.1f}%\nGEH ≤ 7: {geh[2]:.1f}%\nGEH ≤ 10: {geh[3]:.1f}%" ,  # text
                    fontsize=14,
                    color='steelblue',
                    bbox=dict(facecolor='white', edgecolor='gray', boxstyle='round,pad=0.3')  # white box
                    )
            
            # SQV here is calibrated for daily totals, not peak-period totals.
            if period_hours == 24:
                sqv = SGV(x,y)
                plt.text(0.7 * max_val, 0.25 * max_val,
                         f"SQV ≥ 0.9: {sqv[0]}%\nSQV ≥ 0.85: {sqv[1]}%\nSQV ≥ 0.8: {sqv[2]}%\nSQV ≥ 0.7: {sqv[3]}%",
                         fontsize=14, color='darkmagenta',
                         bbox=dict(facecolor='white', edgecolor='gray', boxstyle='round,pad=0.3'))
        
        # Axis labels and title
        plt.xlabel(f"Observed Flow ({flow_unit})", fontsize=15, labelpad=13)
        plt.ylabel(f"Simulated Flow ({flow_unit}, full population)", fontsize=15, labelpad=13)
        plt.title("Observed vs Simulated Traffic Flows" if title is None else title, fontsize=17)
        
        # Add grid, legend        
        plt.tick_params(axis='both', which='major', labelsize=13)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.legend(fontsize=14, loc='upper left')
        plt.tight_layout()
        if output_file is not None:
            plt.savefig(output_file, dpi=100, bbox_inches="tight")
        plt.close()

    def plot_flow_by_source(self, flows, output_file=None, title=None, flow_unit="vehicles/day"):
        """Compare daily totals with a separate color for each counting source."""
        data = flows.dropna(subset=["flow", "simulated_flow", "source"])
        # Exclude this mixed-source link aggregate from the source scatter only.
        data = data[~data["source"].eq("ASTRA_LOOPS + CANTON_LOOPS_EDGE_BASED")]
        if data.empty:
            return
        source_colors = {
            "CAMERA": "#0072B2",
            "ASTRA_LOOPS": "#D55E00",
            "CANTON_LOOPS_EDGE_BASED": "#009E73",
            "CANTON_LOOPS_LANE_BASED": "#CC79A7",
        }
        palette = plt.get_cmap("tab20")
        figure, axis = plt.subplots(figsize=(11, 9))
        for index, (source, group) in enumerate(data.groupby("source", sort=True)):
            axis.scatter(
                group["flow"], group["simulated_flow"],
                color=source_colors.get(source, palette(index % 20)),
                marker="D" if " + " in source else "o",
                s=35, alpha=0.75, edgecolors="white", linewidths=0.4,
                label=f"{source} (n={len(group)})",
            )
        maximum = max(data["flow"].max(), data["simulated_flow"].max(), 1) * 1.05
        axis.plot([0, maximum], [0, maximum], "k--", linewidth=1, label="1:1 reference")
        axis.set(xlim=(0, maximum), ylim=(0, maximum),
                 xlabel=f"Observed flow ({flow_unit})",
                 ylabel=f"Simulated flow ({flow_unit}, scaled to full population)",
                 title=title or "Observed vs Simulated Flow by Counting Source")
        axis.grid(linestyle="--", alpha=0.3)
        axis.legend(fontsize=9, loc="upper left")
        figure.tight_layout()
        if output_file:
            figure.savefig(output_file, dpi=150, bbox_inches="tight")
        plt.close(figure)

    def plot_flow_bounds(self, flows, output_file=None, title=None, flow_unit="vehicles/day"):
        """Plot observed daily envelopes and classify simulated totals."""
        required = {"flow", "flow_lower", "flow_upper", "simulated_flow"}
        missing = required.difference(flows.columns)
        if missing:
            raise ValueError(
                "Flow-bound plot is missing columns: " + ", ".join(sorted(missing))
            )

        data = flows.dropna(subset=list(required)).sort_values("flow").reset_index(drop=True)
        if data.empty:
            logger.warning("No complete observations are available for the flow-bound plot.")
            return
        data["bounds_status"] = np.select(
            [
                data["simulated_flow"] < data["flow_lower"],
                data["simulated_flow"] > data["flow_upper"],
            ],
            ["Below lower bound", "Above upper bound"],
            default="Within bounds",
        )
        colors = {
            "Within bounds": "#009E73",
            "Below lower bound": "#0072B2",
            "Above upper bound": "#D55E00",
        }

        x = np.arange(len(data))
        figure, axis = plt.subplots(figsize=(16, 8))
        axis.fill_between(
            x,
            data["flow_lower"].to_numpy(),
            data["flow_upper"].to_numpy(),
            color="lightgray",
            alpha=0.65,
            label=f"Observed Q25–Q75 envelope ({flow_unit})",
        )
        axis.plot(x, data["flow"], color="black", linewidth=1.2, label="Observed")
        for status, subset in data.groupby("bounds_status"):
            axis.scatter(
                subset.index,
                subset["simulated_flow"],
                s=18,
                alpha=0.8,
                color=colors[status],
                label=f"{status} (n={len(subset)})",
            )
        within_share = data["bounds_status"].eq("Within bounds").mean() * 100
        axis.set_title(
            title or f"Simulated flow relative to observed bounds ({within_share:.1f}% within)"
        )
        axis.set_xlabel("Count observations sorted by observed flow")
        axis.set_ylabel(flow_unit)
        axis.grid(axis="y", linestyle="--", alpha=0.35)
        axis.legend()
        figure.tight_layout()
        if output_file:
            figure.savefig(output_file, dpi=150, bbox_inches="tight")
        plt.close(figure)
        
    def plot_flow_by_road_type(self, flows, network, matched, counts = None,
                                     distance_to_border = 0, 
                                     title:str=None,
                                     output_file:str=None):
        flows = flows.copy()
        flows = flows.merge(matched[["id","link_id"]], on="id", how="left"
                    ).merge(network.links[["link_id","highway"]], on="link_id",how="left")
        flows = flows[flows.highway.notna()]
        if "is_station_override" in flows:
            mixed = flows.groupby("id").highway.transform("nunique").gt(1)
            flows.loc[flows.is_station_override.fillna(False) & mixed, "highway"] = "mixed"
        # A station total is one observation, even when several measured links
        # share its type. Mixed footprints cannot be allocated to each road type.
        flows = flows.drop_duplicates(subset=["id", "highway"])
        
        highway_to_plot = (*ROAD_TYPE_PRIORITY[:14], "mixed")
        flows = flows[flows.highway.isin(highway_to_plot)]
        
        if counts is not None and distance_to_border>0:
            border_points = counts.get_near_border_ids(distance_to_border)
            flows = flows[~flows["id"].isin(border_points["id"])]
            logger.info(f"Points within {distance_to_border} meters to borders are excluded from bars plot!")
        
        # Count the number of entries per highway
        highway_counts = flows['highway'].value_counts().to_dict()
        
        # Compute averages and reshape for plotting
        df_avg = flows.groupby('highway')[['flow', 'simulated_flow']].mean().reset_index()
        df_melted = df_avg.melt(id_vars='highway', 
                                var_name='Flow Type', 
                                value_name='Average Flow')
        
        df_melted = df_melted.sort_values("Average Flow", ascending=False)
        # Plot
        plt.figure(figsize=(12,6))
        ax = sns.barplot(data=df_melted, x='highway', y='Average Flow', hue='Flow Type')
        
        # Add counts above the group of bars for each highway
        # Get unique highway types in the same order as x-axis
        highway_order = df_avg['highway'].tolist()
        xticks = ax.get_xticks()
        
        # Add text labels
        for tick, highway in zip(xticks, highway_order):
            count = highway_counts.get(highway, 0)
            ax.text(tick,             # x-position (center of group)
                    df_melted[df_melted['highway'] == highway]['Average Flow'].max() + 0.05,  # y-position just above highest bar
                    f'n={count}', 
                    ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        # Customize plot        
        plt.title("Average Observed and Simulated Flow by Highway Type" if title is None else title, 
                  fontsize=17, pad = 12)
        plt.xlabel("Highway Type", fontsize=15, labelpad = 12)
        plt.ylabel("Average Flow", fontsize=15, labelpad = 12)
        plt.xticks(rotation=30)
        plt.tick_params(axis='both', which='major', labelsize=14)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.legend(fontsize=15)
        plt.tight_layout()
        if output_file is not None:
            plt.savefig(output_file, dpi=100, bbox_inches="tight")
        plt.close()
                

        
    
    def plot_network_with_counts(self, counts: Counts = None, 
                                       matched: gpd.GeoDataFrame = None, 
                                       network: RoadNetwork=None,
                                       output: str = None, 
                                       lw:float=1,
                                       markersize:float=6, 
                                       figsize:tuple=(50, 50),
                                       dpi:int=200, 
                                       return_matched_links:bool = False,
                                       road_types = ['motorway', 'trunk', 'primary', 
                                                     'motorway_link', 'trunk_link',
                                                     'primary_link', 'secondary', 
                                                     'secondary_link', 'tertiary'],
                                       cut:bool = False,
                                       highlight_stations=None):
             
        if road_types=="all":
            roads = network.get_geometry()
        elif road_types=="default":
            road_types = ['motorway', 'trunk', 'primary', 'motorway_link', 'trunk_link',
                          'primary_link', 'secondary', 'secondary_link']
            roads = network.get_ways(road_types=road_types)
        else:
            roads = network.get_ways(road_types=road_types)
        
        if cut:
            west,south,east,north = counts.counts.total_bounds              
            roads = roads.cx[west-200:east+200, south-200:north+200]                    
        
        fig, ax = plt.subplots(figsize=figsize)
        roads.plot(ax=ax, color='gray', linewidth=lw)
        
        if matched is not None:
            matched_ids = matched.link_id.unique()
            matched_links = network.get_link_geometries(
                matched_ids
            )
            matched_links.plot(ax=ax, color='blue', linewidth=2*lw)
            
        if counts is not None:
            counts.counts.plot(ax=ax, color='red', markersize=markersize)
            if highlight_stations is not None:
                stations = counts.counts[counts.counts['id'].isin(highlight_stations)]
                stations.plot(ax=ax, color='lime', markersize=3*markersize, alpha=0.4)

        plt.axis('off')
        if output is not None:
            plt.savefig(output, dpi=dpi, bbox_inches='tight')
        plt.close()
        
        if return_matched_links:
            return matched_links
    
    @staticmethod
    def extract_coords(geom):
        if isinstance(geom, LineString):
            return list(geom.coords)
        return []

    @staticmethod
    def extract_paths(geom):
        """Return independent paths without drawing connectors between parts."""
        if isinstance(geom, LineString):
            return [list(geom.coords)]
        if isinstance(geom, (MultiLineString, GeometryCollection)):
            return [
                path
                for part in geom.geoms
                for path in Plotter.extract_paths(part)
            ]
        return []

    @staticmethod
    def _prepare_path_data(data, data_to_show):
        if "path" in data:
            prepared = data[["path", *data_to_show]].copy()
            return prepared[prepared.path.map(len) > 1].reset_index(drop=True)
        if "geometry" not in data:
            raise ValueError("Dataframe should contain 'path' or 'geometry'.")

        if data.geometry.geom_type.eq("LineString").all():
            prepared = data[[*data_to_show]].copy()
            prepared.insert(
                0, "path", data.geometry.map(lambda geometry: list(geometry.coords))
            )
            return prepared[prepared.path.map(len) > 1].reset_index(drop=True)

        records = []
        for _, row in data[["geometry", *data_to_show]].iterrows():
            properties = {field: row[field] for field in data_to_show}
            for path in Plotter.extract_paths(row.geometry):
                if len(path) > 1:
                    records.append({"path": path, **properties})
        return pd.DataFrame(records, columns=["path", *data_to_show])

    @staticmethod
    def _tooltip_value(value):
        if value is None:
            return None
        if isinstance(value, (list, tuple, np.ndarray)):
            formatted = [Plotter._tooltip_value(item) for item in value]
            formatted = [item for item in formatted if item is not None]
            return ", ".join(formatted) if formatted else None
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass
        return escape(str(value))

    @staticmethod
    def _build_tooltip_html(row, fields):
        rows = []
        fields = sorted(fields, key=lambda field: field != "daily_profile")
        category_fields = [field for field in fields if field.endswith("(raw vehicle passages)")]
        category_max = max([float(row[field]) for field in category_fields
                            if field in row and pd.notna(row[field])] or [1]) or 1
        for field in fields:
            if field not in row:
                continue
            if field == "daily_profile":
                profile = row[field]
                if isinstance(profile, str) and profile:
                    rows.append(
                        '<tr><td colspan="2"><b>Daily traffic profile (vehicles/hour):</b><br>'
                        + profile
                        + "</td></tr>"
                    )
                continue
            value = Plotter._tooltip_value(
                round(float(row[field]), 2) if field == "geh" and pd.notna(row[field]) else row[field]
            )
            if field == SWISS_RATIO and value is None:
                value = "Undefined (zero French + cross-border, or missing statistics)"
            if field == FOREIGN_SHARE and value is None:
                value = "Undefined (zero total cars, or missing statistics)"
            if value is None:
                continue
            if field in category_fields:
                label = field.removeprefix("MATSim ").removesuffix(" (raw vehicle passages)").removeprefix("cars ")
                width = max(0, min(100, float(row[field]) / category_max * 100))
                rows.append(f'<tr><td>{escape(label.capitalize())}</td><td>'
                            f'<div class="counts-stat"><div class="counts-stat-track">'
                            f'<div style="width:{width:.2f}%"></div></div>'
                            f'<span>{float(row[field]):,.0f}</span></div></td></tr>')
                continue
            label = FLOW_MAP_FIELD_LABELS.get(
                field, DETAIL_COLOR_LABELS.get(field, field.replace("_", " ").title())
            )
            if "flow_period" in row and pd.notna(row["flow_period"]):
                label = label.replace("vehicles/day", f"vehicles/{row['flow_period']}")
                if field in ("flow_lower", "flow_upper"):
                    label = label.replace("Daily", str(row["flow_period"]))
            rows.append(f"<tr><td><b>{escape(label)}:</b></td><td>{value}</td></tr>")
        return "<table>" + "".join(rows) + "</table>"

    @staticmethod
    def flow_profile_svg(profile, simulated_profile=None):
        """Render a trusted Transcality hourly profile as compact tooltip SVG."""
        if isinstance(profile, str):
            try:
                profile = json.loads(profile)
            except json.JSONDecodeError:
                return ""
        if not isinstance(profile, dict):
            return ""

        hours = np.asarray(profile.get("hour", []), dtype=float)
        flow = np.asarray(profile.get("flow", []), dtype=float)
        lower = np.asarray(profile.get("lower", []), dtype=float)
        upper = np.asarray(profile.get("upper", []), dtype=float)
        if not (len(hours) and len(hours) == len(flow) == len(lower) == len(upper)):
            return ""
        finite = np.isfinite(hours) & np.isfinite(flow) & np.isfinite(lower) & np.isfinite(upper)
        hours, flow, lower, upper = hours[finite], flow[finite], lower[finite], upper[finite]
        if not len(hours):
            return ""

        simulated_hours = np.asarray((simulated_profile or {}).get("hour", []), dtype=float)
        simulated_flow = np.asarray((simulated_profile or {}).get("flow", []), dtype=float)
        if len(simulated_hours) != len(simulated_flow):
            raise ValueError("Simulated profile hours and flows must have equal lengths.")
        valid_simulated = np.isfinite(simulated_hours) & np.isfinite(simulated_flow)
        simulated_hours, simulated_flow = simulated_hours[valid_simulated], simulated_flow[valid_simulated]

        width, height = 340, 155
        left, right, top, bottom = 42, 8, 28, 24
        plot_width = width - left - right
        plot_height = height - top - bottom
        maximum = max(float(np.max(upper)), float(np.max(flow)),
                      float(np.max(simulated_flow)) if len(simulated_flow) else 0, 1.0)

        def point(hour, value):
            x = left + ((hour + 0.5) / 24) * plot_width
            y = top + (1 - value / maximum) * plot_height
            return f"{x:.1f},{y:.1f}"

        band = " ".join(
            [point(hour, value) for hour, value in zip(hours, upper)]
            + [point(hour, value) for hour, value in zip(hours[::-1], lower[::-1])]
        )
        line = " ".join(point(hour, value) for hour, value in zip(hours, flow))
        simulated_line = " ".join(point(hour, value) for hour, value in zip(simulated_hours, simulated_flow))
        simulation_svg = (
            f'<polyline points="{simulated_line}" fill="none" stroke="#d95f02" stroke-width="2"/>'
            '<line x1="218" y1="10" x2="230" y2="10" stroke="#d95f02" stroke-width="2"/>'
            '<text x="233" y="13" font-size="9" fill="#333">MATSim motor flow</text>'
        ) if len(simulated_flow) else ""
        ticks = "".join(
            f'<text x="{left + hour / 24 * plot_width:.1f}" y="{height - 7}" '
            f'text-anchor="middle" font-size="9" fill="#333">{hour}</text>'
            for hour in (0, 6, 12, 18, 24)
        )
        return (
            f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
            'style="background:white;border-radius:3px">'
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#555"/>'
            f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#555"/>'
            f'<polygon points="{band}" fill="#bdbdbd" fill-opacity="0.65"/>'
            f'<polyline points="{line}" fill="none" stroke="#2166ac" stroke-width="2"/>'
            f'{simulation_svg}'
            f'<text x="3" y="{top+7}" font-size="9" fill="#333">{maximum:.0f}</text>'
            f'<text x="3" y="{height-bottom+3}" font-size="9" fill="#333">0</text>'
            f'{ticks}'
            '<rect x="42" y="6" width="12" height="7" fill="#bdbdbd" fill-opacity="0.65"/>'
            '<text x="57" y="13" font-size="9" fill="#333">Q25–Q75</text>'
            '<line x1="123" y1="10" x2="135" y2="10" stroke="#2166ac" stroke-width="2"/>'
            '<text x="138" y="13" font-size="9" fill="#333">Observed</text>'
            "</svg>"
        )

    @staticmethod
    def _flow_metric_settings(point_gdf):
        """Color-metric dropdown entries for create_map's point layer. Each
        metric needs 'label'/'lower'/'upper'/'step'; a metric additionally
        carrying quality_inner/quality_outer/quality_unit also appears in the
        "Accuracy centers" dropdown (see _inject_flow_metric_controls) - that
        only makes sense for metrics that represent an error against a known
        target, so metrics without it (e.g. crossborder_share_pct, which
        isn't compared against a ground truth here) are colorable but are
        left out of the accuracy-center dropdown."""

        valid_points = [
            gdf for gdf in point_gdf
            if gdf is not None and not gdf.empty
        ]
        if not valid_points:
            return {}

        settings = {}

        accuracy_columns = {"pdiff", "adiff", "geh"}
        if all(accuracy_columns.issubset(gdf.columns) for gdf in valid_points):
            absolute_differences = pd.concat(
                [pd.to_numeric(gdf["adiff"], errors="coerce") for gdf in valid_points]
            ).abs()
            maximum = absolute_differences.max()
            if pd.isna(maximum) or maximum <= 0:
                absolute_bound = 1.0
            else:
                magnitude = 10 ** np.floor(np.log10(maximum))
                absolute_bound = float(np.ceil(maximum / magnitude) * magnitude)

            settings.update({
                "pdiff": {
                    "label": "Percentage difference (%)",
                    "lower": -100.0,
                    "upper": 100.0,
                    "step": 1,
                    "quality_inner": 10.0,
                    "quality_outer": 20.0,
                    "quality_unit": "%",
                },
                "adiff": {
                    "label": "Absolute difference (vehicles/day)",
                    "lower": -absolute_bound,
                    "upper": absolute_bound,
                    "step": max(1.0, absolute_bound / 100),
                    "quality_inner": 1000.0,
                    "quality_outer": 2000.0,
                    "quality_unit": "vehicles/day",
                },
                "geh": {
                    "label": "GEH",
                    "lower": 0.0,
                    "upper": 25.0,
                    "step": 0.1,
                    "quality_inner": 5.0,
                    "quality_outer": 10.0,
                    "quality_unit": "",
                },
            })

        if all("crossborder_share_pct" in gdf.columns for gdf in valid_points):
            share_values = pd.concat(
                [pd.to_numeric(gdf["crossborder_share_pct"], errors="coerce") for gdf in valid_points]
            )
            maximum = share_values.max()
            upper = 100.0 if pd.isna(maximum) or maximum <= 0 else float(min(100.0, np.ceil(maximum / 10.0) * 10.0))

            settings["crossborder_share_pct"] = {
                "label": FLOW_MAP_FIELD_LABELS["crossborder_share_pct"],
                "lower": 0.0,
                "upper": upper,
                "step": 1,
            }

        for field, label in DETAIL_COLOR_LABELS.items():
            if not any(field in gdf for gdf in valid_points):
                continue
            values = pd.concat([pd.to_numeric(gdf[field], errors="coerce")
                                for gdf in valid_points if field in gdf])
            finite = values[np.isfinite(values)]
            maximum = finite.max() if not finite.empty else 0
            # This is a ratio, not a share of all cars: it can exceed 100%.
            upper = max(100.0 if field in (SWISS_RATIO, FOREIGN_SHARE) else 1.0, float(np.ceil(maximum)))
            settings[field] = {"label": label, "lower": 0.0, "upper": upper, "step": 1}

        periods = {str(value) for gdf in valid_points if "flow_period" in gdf
                   for value in gdf["flow_period"].dropna().unique()}
        if len(periods) == 1 and "adiff" in settings:
            unit = "vehicles/" + next(iter(periods))
            settings["adiff"]["label"] = f"Absolute difference ({unit})"
            settings["adiff"]["quality_unit"] = unit
        return settings

    @staticmethod
    def _prepare_count_modes(points, tooltip_fields):
        """Precompute reversible map-only count choices using the shared GEH."""
        points = points.copy()
        required = {"flow", "simulated_flow", "flow_lower", "flow_upper", "pdiff", "adiff", "geh"}
        if not required.issubset(points.columns):
            return points, False
        values = points[["flow", "simulated_flow", "flow_lower", "flow_upper"]].apply(
            pd.to_numeric, errors="coerce"
        )
        valid = np.isfinite(values).all(axis=1) & (values >= 0).all(axis=1)
        valid &= values.flow_lower <= values.flow_upper
        if not valid.any():
            return points, False
        originals, closest = [], []
        for index, row in points.iterrows():
            fields = ["flow", "pdiff", "adiff", "geh", "_tooltip_html", "_details_html"]
            originals.append({field: row[field] for field in fields})
            if not valid.loc[index]:
                closest.append(None)
                continue
            adjusted = row.copy()
            adjusted["flow"] = float(np.clip(row.simulated_flow, row.flow_lower, row.flow_upper))
            adjusted["adiff"] = float(row.simulated_flow - adjusted["flow"])
            adjusted["pdiff"] = (
                adjusted["adiff"] / adjusted["flow"] * 100 if adjusted["flow"] > 0
                else (0.0 if row.simulated_flow == 0 else None)
            )
            adjusted["geh"] = float(GEH(
                [adjusted["flow"]], [row.simulated_flow], return_vector=True,
                directions_represented=row.get("directions_represented", 2),
                period_hours=row.get("period_hours", 24),
            )[0])
            adjusted["_details_html"] = (
                "<b>Closest count within bounds (optimistic comparison)</b><br>"
                + Plotter._build_tooltip_html(adjusted, tooltip_fields)
                + "<br><b>Original traffic count:</b> " + escape(str(row["flow"]))
            )
            adjusted["_tooltip_html"] = Plotter._build_tooltip_html(adjusted, FLOW_MAP_TOOLTIP_FIELDS)
            closest.append({field: adjusted[field] for field in fields})
        points["_original_count"] = originals
        points["_closest_count"] = closest
        return points, True

    @staticmethod
    def _inject_flow_metric_controls(path_to_save, metric_settings, has_count_bounds=False,
                                     has_construction=False, show_construction=True):
        if not metric_settings:
            return

        controls = """
<details id="counts-map-controls" open>
  <summary>Map settings</summary>
  <div class="counts-settings-body">
  <label id="counts-connectors-control" class="counts-checkbox-row" hidden><input id="counts-show-connectors" type="checkbox"> Show matched-link connectors</label>
  __CONSTRUCTION_CONTROL__
  <div class="counts-quality-section">
    <label><input id="counts-filter-enabled" type="checkbox"> Filter count points</label>
    <div id="counts-filter-parameters" class="counts-filter-parameters" inert><div>
    <label for="counts-filter-metric">Filter metric</label>
    <select id="counts-filter-metric" disabled></select>
    <label for="counts-filter-sign">Comparison</label>
    <select id="counts-filter-sign" disabled>
      <option value="higher">Higher than (&gt;)</option>
      <option value="lower">Lower than (&lt;)</option>
    </select>
    <label for="counts-filter-value">Value (in the selected metric's units)</label>
    <input id="counts-filter-value" type="number" step="any" value="5" disabled>
    <div id="counts-filter-error" style="display:none">Enter a finite threshold.</div>
    <div>Uses displayed, signed differences; points without this metric are hidden when filtering.</div>
    </div></div>
  </div>
  __COUNT_MODE_CONTROL__
  <div class="counts-control-title">Count point colors</div>
  <label for="counts-color-metric">Metric</label>
  <select id="counts-color-metric"></select>
  <div class="counts-bound-row">
    <div class="counts-bound-group">
      <label for="counts-lower-bound">Lower</label>
      <input id="counts-lower-bound" type="number">
    </div>
    <div class="counts-bound-group">
      <label for="counts-upper-bound">Upper</label>
      <input id="counts-upper-bound" type="number">
    </div>
  </div>
  <div class="counts-color-ramp"></div>
  <div class="counts-ramp-labels">
    <span id="counts-lower-label"></span>
    <span id="counts-upper-label"></span>
  </div>
  <div id="counts-bound-error">Lower bound must be smaller than upper bound.</div>
  <div class="counts-quality-section">
    <div class="counts-quality-title">Accuracy centers</div>
    <label for="counts-quality-metric">Center metric</label>
    <select id="counts-quality-metric"></select>
    <div class="counts-quality-row">
      <label><input id="counts-show-green" type="checkbox" checked> Green</label>
      <label for="counts-green-threshold">Below</label>
      <input id="counts-green-threshold" type="number" min="0">
      <span id="counts-green-unit"></span>
    </div>
    <div class="counts-quality-row">
      <label><input id="counts-show-gold" type="checkbox" checked> Gold</label>
      <label for="counts-gold-threshold">Below</label>
      <input id="counts-gold-threshold" type="number" min="0">
      <span id="counts-gold-unit"></span>
    </div>
    <div id="counts-quality-error">Thresholds must be non-negative numbers.</div>
  </div>
  </div>
</details>
<section id="counts-point-details" hidden aria-label="Station details">
  <div id="counts-details-resize" role="separator" aria-orientation="vertical"
       aria-label="Resize station details" tabindex="0" title="Drag left to widen; use left/right arrows"></div>
  <button id="counts-details-close" type="button">Back to map settings</button>
  <h3>Station details</h3>
  <div id="counts-details-content"></div>
</section>
"""
        controls = controls.replace("__COUNT_MODE_CONTROL__", """
  <div class="counts-mode-row"><span>Traffic counts</span>
    <label class="counts-mode-switch">
      <input id="counts-count-mode" type="checkbox" role="switch" aria-label="Use closest counts within bounds">
      <span class="counts-mode-options"><span>Original</span><span>Closest</span></span>
    </label>
  </div>
  <div>Points without valid bounds remain unchanged. Daily profiles show original observations.</div>
""" if has_count_bounds else "")
        controls = controls.replace("__CONSTRUCTION_CONTROL__", (
            '<label class="counts-checkbox-row"><input id="counts-show-construction" type="checkbox" '
            + ('checked' if show_construction else '')
            + '> Show construction-affected counts</label>'
            '<div>Map display only; does not change calibration targets or saved statistics.</div>'
        ) if has_construction else "")
        if "geh" in metric_settings:
            controls += Path(__file__).with_name("geh_curve.html.template").read_text(encoding="utf-8")
        style = """
<style>
#counts-map-controls, #counts-point-details {
  position: absolute;
  z-index: 20;
  top: 12px;
  right: 12px;
  width: min(400px, calc(100vw - 24px));
  max-height: calc(100vh - 24px);
  overflow-y: auto;
  box-sizing: border-box;
  padding: 12px;
  border-radius: 7px;
  background: rgba(255, 255, 255, 0.95);
  box-shadow: 0 2px 10px rgba(0, 0, 0, 0.28);
  color: #222;
  font: 13px/1.35 Arial, sans-serif;
}
#counts-map-controls[hidden], #counts-point-details[hidden] { display: none; }
#counts-point-details { width: min(560px, calc(100vw - 24px)); max-width: calc(100vw - 24px); overflow: hidden; padding-left: 18px; }
#counts-details-content { max-height: calc(100vh - 145px); overflow: auto; }
#counts-details-resize { position: absolute; left: 0; top: 0; bottom: 0; width: 8px; cursor: ew-resize; touch-action: none; z-index: 1; background: #3688bc22; }
#counts-details-resize:hover, #counts-details-resize:focus-visible { background: #3688bc88; }
.counts-checkbox-row { display: block; margin: 7px 0; }
.counts-checkbox-row[hidden] { display: none; }
.counts-mode-row { display: flex; align-items: center; gap: 8px; margin: 12px 0 6px; }
.counts-mode-switch { position: relative; flex: 1; cursor: pointer; }
.counts-mode-switch input { position: absolute; opacity: 0; width: 100%; height: 100%; margin: 0; cursor: pointer; }
.counts-mode-options { display: flex; position: relative; isolation: isolate; border-radius: 18px; background: #e7edf2; padding: 3px; }
.counts-mode-options::before { content: ""; position: absolute; top: 3px; bottom: 3px; left: 3px; width: calc(50% - 3px); background: #fff; border-radius: 15px; box-shadow: 0 1px 4px #0003; z-index: -1; transition: transform .2s; }
.counts-mode-options > span { flex: 1; text-align: center; padding: 5px 0; }
.counts-mode-switch input:checked + .counts-mode-options::before { transform: translateX(100%); }
.counts-mode-switch input:focus-visible + .counts-mode-options { outline: 2px solid #3688bc; }
#counts-map-controls summary { cursor: pointer; font-weight: 700; }
.counts-settings-body { margin-top: 12px; }
.counts-filter-parameters {
  display: grid;
  grid-template-rows: 0fr;
  visibility: hidden;
  transition: grid-template-rows 0.2s ease, visibility 0.2s;
}
.counts-filter-parameters > div { min-height: 0; overflow: hidden; }
.counts-filter-parameters.expanded { grid-template-rows: 1fr; visibility: visible; }
#counts-point-details table { width: 100%; overflow-wrap: anywhere; }
#counts-point-details td { vertical-align: top; padding: 3px; }
#counts-point-details td:first-child:not([colspan]) { width: 55%; white-space: nowrap; padding-right: 12px; overflow-wrap: normal; }
#counts-point-details svg { width: 100%; max-width: 100%; height: auto; }
@media (max-width: 560px) {
  #counts-point-details td:first-child:not([colspan]) { white-space: normal; }
}
#counts-details-close { cursor: pointer; padding: 6px 10px; }
.counts-stat { display: flex; align-items: center; gap: 8px; }
.counts-stat-track { flex: 1; min-width: 60px; height: 8px; border-radius: 5px; background: #e7edf2; overflow: hidden; }
.counts-stat-track > div { height: 100%; border-radius: 5px; background: #3688bc; }
.counts-stat span { min-width: 45px; text-align: right; font-variant-numeric: tabular-nums; }
@media (prefers-reduced-motion: reduce) {
  .counts-filter-parameters { transition: none; }
}
#counts-map-controls .counts-control-title {
  margin-bottom: 8px;
  font-size: 15px;
  font-weight: 700;
}
#counts-map-controls select {
  width: 100%;
  box-sizing: border-box;
  margin: 3px 0 9px;
  padding: 5px;
}
#counts-map-controls .counts-bound-row {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
}
#counts-map-controls .counts-bound-group {
  min-width: 0;
}
#counts-map-controls .counts-bound-group label {
  display: block;
  margin-bottom: 3px;
}
#counts-map-controls input[type="number"] {
  min-width: 0;
  width: 100%;
  box-sizing: border-box;
  padding: 4px;
}
#counts-map-controls .counts-color-ramp {
  height: 13px;
  margin-top: 10px;
  border: 1px solid #777;
  background: linear-gradient(to right, rgb(33,102,172), rgb(247,247,247), rgb(178,24,43));
}
#counts-map-controls .counts-ramp-labels {
  display: flex;
  justify-content: space-between;
  font-size: 11px;
}
#counts-bound-error {
  display: none;
  margin-top: 6px;
  color: #b2182b;
  font-size: 11px;
}
#counts-map-controls .counts-quality-section {
  margin-top: 10px;
  padding-top: 9px;
  border-top: 1px solid #bbb;
}
#counts-map-controls .counts-quality-title {
  margin-bottom: 6px;
  font-weight: 700;
}
#counts-map-controls .counts-quality-row {
  display: grid;
  grid-template-columns: minmax(78px, 1fr) auto minmax(58px, 72px) auto;
  align-items: center;
  gap: 5px;
  margin-top: 5px;
}
#counts-map-controls .counts-quality-row > label:first-child {
  white-space: nowrap;
}
#counts-quality-error {
  display: none;
  margin-top: 6px;
  color: #b2182b;
  font-size: 11px;
}
</style>
"""
        script = r"""
<script>
(function () {
  const metricSettings = __METRIC_SETTINGS__;
  const select = document.getElementById("counts-color-metric");
  const countMode = document.getElementById("counts-count-mode");
  const constructionToggle = document.getElementById("counts-show-construction");
  const filterEnabled = document.getElementById("counts-filter-enabled");
  const filterMetric = document.getElementById("counts-filter-metric");
  const filterSign = document.getElementById("counts-filter-sign");
  const filterValue = document.getElementById("counts-filter-value");
  const filterError = document.getElementById("counts-filter-error");
  const filterParameters = document.getElementById("counts-filter-parameters");
  const settingsPanel = document.getElementById("counts-map-controls");
  const detailsPanel = document.getElementById("counts-point-details");
  const detailsContent = document.getElementById("counts-details-content");
  const detailsClose = document.getElementById("counts-details-close");
  const showConnectors = document.getElementById("counts-show-connectors");
  let selectedPointId = null;
  const lowerInput = document.getElementById("counts-lower-bound");
  const upperInput = document.getElementById("counts-upper-bound");
  const lowerLabel = document.getElementById("counts-lower-label");
  const upperLabel = document.getElementById("counts-upper-label");
  const error = document.getElementById("counts-bound-error");
  const showGreen = document.getElementById("counts-show-green");
  const showGold = document.getElementById("counts-show-gold");
  const greenThresholdInput = document.getElementById("counts-green-threshold");
  const goldThresholdInput = document.getElementById("counts-gold-threshold");
  const qualityError = document.getElementById("counts-quality-error");
  const qualityMetricSelect = document.getElementById("counts-quality-metric");
  const greenUnit = document.getElementById("counts-green-unit");
  const goldUnit = document.getElementById("counts-gold-unit");
  const deck = typeof deckInstance === "undefined" ? null : deckInstance;
  __GEH_CURVE_SCRIPT__
  const bounds = JSON.parse(JSON.stringify(metricSettings));
  const qualityBounds = JSON.parse(JSON.stringify(metricSettings));
  const resizeHandle = document.getElementById("counts-details-resize");
  let resizeStart = null;
  function resizeDetails(width) {
    const maximum = Math.max(0, window.innerWidth - 24);
    detailsPanel.style.width = Math.min(maximum, Math.max(Math.min(360, maximum), width)) + "px";
  }
  resizeHandle.addEventListener("pointerdown", function (event) {
    if (event.button !== 0) return;
    event.preventDefault();
    event.stopPropagation();
    resizeStart = {x: event.clientX, width: detailsPanel.getBoundingClientRect().width};
    resizeHandle.setPointerCapture(event.pointerId);
  });
  resizeHandle.addEventListener("pointermove", function (event) {
    if (!resizeStart) return;
    event.preventDefault();
    event.stopPropagation();
    resizeDetails(resizeStart.width + resizeStart.x - event.clientX);
  });
  function finishResize(event) {
    resizeStart = null;
    if (resizeHandle.hasPointerCapture(event.pointerId)) resizeHandle.releasePointerCapture(event.pointerId);
  }
  resizeHandle.addEventListener("pointerup", finishResize);
  resizeHandle.addEventListener("pointercancel", finishResize);
  resizeHandle.addEventListener("lostpointercapture", function () { resizeStart = null; });
  resizeHandle.addEventListener("keydown", function (event) {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    resizeDetails(detailsPanel.getBoundingClientRect().width + (event.key === "ArrowLeft" ? 40 : -40));
  });
  detailsClose.addEventListener("click", function () {
    selectedPointId = null;
    updateMatchOverlays();
    detailsPanel.hidden = true;
    detailsContent.innerHTML = "";
    settingsPanel.hidden = false;
    settingsPanel.open = true;
  });
  if (deck) {
    deck.setProps({onClick: function (info) {
      if (!info.object || !info.layer ||
          !(info.layer.id.startsWith("counts-points-") || info.layer.id.startsWith("counts-quality-"))) return;
      // HTML is escaped/generated in Python, not taken from arbitrary station markup.
      detailsContent.innerHTML = info.object._details_html || info.object._tooltip_html || "";
      selectedPointId = info.object.id;
      updateMatchOverlays();
      settingsPanel.open = false;
      settingsPanel.hidden = true;
      detailsPanel.hidden = false;
      detailsPanel.scrollTop = 0;
    }});
  }
  // Keep unfiltered records so every control change can restore hidden points.
  const pointData = new Map();
  if (deck && deck.props && deck.props.layers) {
    deck.props.layers.forEach(function (layer) {
      if (layer.id.startsWith("counts-points-") || layer.id.startsWith("counts-quality-")) {
        pointData.set(layer.id, layer.props.data);
      }
    });
  }

  function matchDirectionArrows(paths) {
    const viewport = typeof deck.getViewports === "function" ? deck.getViewports()[0] : null;
    if (!viewport) return [];
    return paths.flatMap(function (path) {
      const points = path.map(function (point) { return viewport.project(point); });
      const distances = [0];
      for (let i = 1; i < points.length; i++) {
        distances.push(distances[i - 1] + Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]));
      }
      const total = distances[distances.length - 1];
      if (!Number.isFinite(total) || total <= 0) return [];
      const count = Math.min(512, Math.max(1, Math.floor(total / 90)));
      const size = Math.min(16, total / 3);
      const arrows = [];
      let segment = 1;
      for (let i = 0; i < count; i++) {
        const offset = (i + 0.5) * total / count;
        while (segment < points.length - 1 && distances[segment] < offset) segment++;
        const start = points[segment - 1], end = points[segment];
        const length = distances[segment] - distances[segment - 1];
        const fraction = (offset - distances[segment - 1]) / length;
        const tip = [start[0] + (end[0] - start[0]) * fraction, start[1] + (end[1] - start[1]) * fraction];
        if (tip[0] < -32 || tip[0] > viewport.width + 32 || tip[1] < -32 || tip[1] > viewport.height + 32) continue;
        const dx = (end[0] - start[0]) / length, dy = (end[1] - start[1]) / length;
        const left = [tip[0] - size * dx - size * 0.6 * dy, tip[1] - size * dy + size * 0.6 * dx];
        const right = [tip[0] - size * dx + size * 0.6 * dy, tip[1] - size * dy - size * 0.6 * dx];
        arrows.push({path: [left, tip, right].map(function (point) { return viewport.unproject(point); })});
      }
      return arrows;
    });
  }
  if (deck) {
    const previousViewChange = deck.props.onViewStateChange;
    deck.setProps({onViewStateChange: function (event) {
      const result = previousViewChange ? previousViewChange(event) : undefined;
      if (selectedPointId !== null) requestAnimationFrame(updateMatchOverlays);
      return result;
    }});
  }

  function updateMatchOverlays() {
    if (!deck || !deck.props || !deck.props.layers) return;
    const points = deck.props.layers.filter(function (layer) {
      return layer.id.startsWith("counts-points-") && layer.props.visible !== false;
    }).flatMap(function (layer) { return layer.props.data; });
    const selected = points.find(function (point) { return point.id === selectedPointId; });
    const connectors = showConnectors.checked ? points.flatMap(function (point) {
      return (point._connector_paths || []).map(function (path) { return {path: path}; });
    }) : [];
    deck.setProps({layers: deck.props.layers.map(function (layer) {
      if (layer.id === "counts-match-connectors") return layer.clone({data: connectors});
      if (layer.id === "counts-selected-link") return layer.clone({data: selected
        ? (selected._matched_paths || []).map(function (path) { return {path: path}; }) : []});
      if (layer.id === "counts-selected-direction") return layer.clone({data: selected
        ? matchDirectionArrows(selected._matched_paths || []) : []});
      if (layer.id === "counts-selected-point") return layer.clone({data: selected ? [selected] : []});
      return layer;
    })});
  }
  document.getElementById("counts-connectors-control").hidden = !Array.from(pointData.values())
    .some(function (data) { return data.some(function (point) { return point._matched_paths; }); });
  showConnectors.addEventListener("change", updateMatchOverlays);

  function addOption(target, key, label) {
    const option = document.createElement("option");
    option.value = key;
    option.textContent = label;
    target.appendChild(option);
  }

  Object.keys(metricSettings).forEach(function (key) {
    addOption(select, key, metricSettings[key].label);
  });
  ["geh", "adiff", "pdiff"].forEach(function (key) {
    if (metricSettings[key]) addOption(filterMetric, key, metricSettings[key].label);
  });
  Object.keys(metricSettings).forEach(function (key) {
    const setting = metricSettings[key];
    if (setting.quality_inner === undefined || setting.quality_outer === undefined) {
      return;
    }
    addOption(qualityMetricSelect, key, metricSettings[key].label);
  });

  let activeMetric = select.value;
  let activeQualityMetric = qualityMetricSelect.value;

  function interpolate(first, second, fraction) {
    return first.map(function (value, index) {
      return Math.round(value + (second[index] - value) * fraction);
    });
  }

  function colorFor(value, lower, upper) {
    const numeric = Number(value);
    if (value === null || value === undefined || !Number.isFinite(numeric)) {
      return [128, 128, 128, 180];
    }
    const clipped = Math.max(lower, Math.min(upper, numeric));
    const position = (clipped - lower) / (upper - lower);
    const blue = [33, 102, 172, 230];
    const white = [247, 247, 247, 230];
    const red = [178, 24, 43, 230];
    return position <= 0.5
      ? interpolate(blue, white, position * 2)
      : interpolate(white, red, (position - 0.5) * 2);
  }

  function loadBounds() {
    const setting = bounds[activeMetric];
    lowerInput.value = setting.lower;
    upperInput.value = setting.upper;
    lowerInput.step = setting.step;
    upperInput.step = setting.step;
    lowerLabel.textContent = setting.lower;
    upperLabel.textContent = setting.upper;
  }

  function loadQualityBounds() {
    const setting = qualityBounds[activeQualityMetric];
    greenThresholdInput.value = setting.quality_outer;
    goldThresholdInput.value = setting.quality_inner;
    greenThresholdInput.step = setting.step;
    goldThresholdInput.step = setting.step;
    greenUnit.textContent = setting.quality_unit;
    goldUnit.textContent = setting.quality_unit;
  }

  function recolor() {
    if (!deck || !deck.props || !deck.props.layers) {
      return;
    }
    const lower = Number(lowerInput.value);
    const upper = Number(upperInput.value);
    const valid = Number.isFinite(lower) && Number.isFinite(upper) && lower < upper;
    error.style.display = valid ? "none" : "block";
    if (!valid) {
      return;
    }

    bounds[activeMetric].lower = lower;
    bounds[activeMetric].upper = upper;
    lowerLabel.textContent = lower;
    upperLabel.textContent = upper;

    const layers = deck.props.layers.map(function (layer) {
      if (!layer.id.startsWith("counts-points-")) {
        return layer;
      }
      return layer.clone({
        getFillColor: function (datum) {
          return colorFor(datum[activeMetric], lower, upper);
        },
        updateTriggers: {
          getFillColor: [activeMetric, lower, upper]
        }
      });
    });
    deck.setProps({layers: layers});
  }

  function updateQualityMarkers() {
    if (!deck || !deck.props || !deck.props.layers) {
      return;
    }
    const greenThreshold = Number.parseFloat(greenThresholdInput.value);
    const goldThreshold = Number.parseFloat(goldThresholdInput.value);
    const valid = Number.isFinite(greenThreshold) && greenThreshold >= 0
      && Number.isFinite(goldThreshold) && goldThreshold >= 0;
    qualityError.style.display = valid ? "none" : "block";
    if (!valid) {
      return;
    }

    qualityBounds[activeQualityMetric].quality_outer = greenThreshold;
    qualityBounds[activeQualityMetric].quality_inner = goldThreshold;

    const layers = deck.props.layers.map(function (layer) {
      let threshold;
      let enabled;
      let color;
      if (layer.id.startsWith("counts-quality-green-")) {
        threshold = greenThreshold;
        enabled = showGreen.checked;
        color = [0, 170, 90, 255];
      } else if (layer.id.startsWith("counts-quality-gold-")) {
        threshold = goldThreshold;
        enabled = showGold.checked;
        color = [255, 193, 7, 255];
      } else {
        return layer;
      }
      return layer.clone({
        getFillColor: function (datum) {
          const difference = Number(datum[activeQualityMetric]);
          return enabled && datum[activeQualityMetric] != null && Number.isFinite(difference)
            && Math.abs(difference) < threshold
            ? color
            : [0, 0, 0, 0];
        },
        updateTriggers: {
          getFillColor: [activeQualityMetric, enabled, threshold]
        }
      });
    });
    deck.setProps({layers: layers});
  }

  if (constructionToggle) {
    constructionToggle.addEventListener("change", function () {
      if (!deck || !deck.props || !deck.props.layers) return;
      deck.setProps({layers: deck.props.layers.map(function (layer) {
        return layer.id.endsWith("-construction")
          ? layer.clone({visible: constructionToggle.checked}) : layer;
      })});
      updateMatchOverlays();
      updateGehCurve();
    });
  }

  function updatePointData() {
      filterParameters.classList.toggle("expanded", filterEnabled.checked);
      filterParameters.inert = !filterEnabled.checked;
      [filterMetric, filterSign, filterValue].forEach(function (input) {
        input.disabled = !filterEnabled.checked;
      });
      const threshold = Number(filterValue.value);
      const valid = filterValue.value.trim() !== "" && Number.isFinite(threshold);
      filterError.style.display = filterEnabled.checked && !valid ? "block" : "none";
      if (filterEnabled.checked && !valid) return;
      if (!deck || !deck.props || !deck.props.layers) return;
      const layers = deck.props.layers.map(function (layer) {
        if (!pointData.has(layer.id)) return layer;
        const data = pointData.get(layer.id).map(function (datum) {
          const state = countMode && countMode.checked
            ? (datum._closest_count || datum._original_count) : datum._original_count;
          return state ? Object.assign({}, datum, state) : datum;
        }).filter(function (datum) {
          if (!filterEnabled.checked) return true;
          const value = datum[filterMetric.value];
          if (value === null || value === undefined || value === "" || !Number.isFinite(Number(value))) return false;
          return filterSign.value === "higher" ? Number(value) > threshold : Number(value) < threshold;
        });
        return layer.clone({data: data});
      });
      deck.setProps({layers: layers});
      recolor();
      updateQualityMarkers();
      updateMatchOverlays();
      updateGehCurve();
  }
  if (countMode) countMode.addEventListener("change", updatePointData);
  filterEnabled.addEventListener("change", updatePointData);
  filterMetric.addEventListener("change", updatePointData);
  filterSign.addEventListener("change", updatePointData);
  filterValue.addEventListener("input", updatePointData);

  select.addEventListener("change", function () {
    activeMetric = select.value;
    loadBounds();
    recolor();
  });
  qualityMetricSelect.addEventListener("change", function () {
    activeQualityMetric = qualityMetricSelect.value;
    loadQualityBounds();
    updateQualityMarkers();
  });
  lowerInput.addEventListener("input", recolor);
  upperInput.addEventListener("input", recolor);
  showGreen.addEventListener("change", updateQualityMarkers);
  showGold.addEventListener("change", updateQualityMarkers);
  greenThresholdInput.addEventListener("input", updateQualityMarkers);
  goldThresholdInput.addEventListener("input", updateQualityMarkers);

  loadBounds();
  loadQualityBounds();
  recolor();
  updateQualityMarkers();
  updateGehCurve();
})();
</script>
"""
        script = script.replace(
            "__METRIC_SETTINGS__", json.dumps(metric_settings, separators=(",", ":"))
        )
        script = script.replace(
            "__GEH_CURVE_SCRIPT__",
            Path(__file__).with_name("geh_curve.js").read_text(encoding="utf-8"),
        )

        path = Path(path_to_save)
        html = path.read_text(encoding="utf-8")
        html = html.replace("</head>", style + "\n</head>", 1)
        html = html.replace("</body>", controls + "\n</body>", 1)
        html = html.replace("</html>", script + "\n</html>", 1)
        path.write_text(html, encoding="utf-8")

    @staticmethod
    def _inject_path_color_legend(path_to_save, settings):
        if not settings:
            return
        colors = settings.get(
            "colors", ["#440154", "#31688e", "#35b779", "#fde725"]
        )
        gradient = ", ".join(colors)
        label = escape(str(settings.get("label", "Link color")))
        lower = escape(f"{settings.get('lower', 0):,.0f}")
        upper = escape(f"{settings.get('upper', 0):,.0f}")
        legend = f"""
<div id="counts-link-flow-legend">
  <div class="counts-link-flow-title">{label}</div>
  <div class="counts-link-flow-ramp" style="background:linear-gradient(to right,{gradient})"></div>
  <div class="counts-link-flow-labels"><span>{lower}</span><span>{upper}</span></div>
</div>
<style>
#counts-link-flow-legend {{
  position:absolute; z-index:20; left:12px; bottom:24px; width:260px;
  box-sizing:border-box; padding:10px; border-radius:7px;
  background:rgba(255,255,255,0.95); box-shadow:0 2px 10px rgba(0,0,0,0.28);
  color:#222; font:12px/1.3 Arial,sans-serif;
}}
.counts-link-flow-title {{ margin-bottom:6px; font-weight:700; }}
.counts-link-flow-ramp {{ height:12px; border:1px solid #777; }}
.counts-link-flow-labels {{ display:flex; justify-content:space-between; margin-top:2px; }}
</style>
"""
        path = Path(path_to_save)
        html = path.read_text(encoding="utf-8")
        html = html.replace("</body>", legend + "\n</body>", 1)
        path.write_text(html, encoding="utf-8")

    
    @staticmethod    
    def create_map(df:Union[gpd.GeoDataFrame,list],
                   data_to_show=["link_id"], 
                   point_gdf: Union[gpd.GeoDataFrame,list] = None,
                   point_data_to_show=None,
                   border: gpd.GeoDataFrame =  None,
                   path_to_save=None, 
                   cut_network = False,
                   path_color_column=None,
                   path_color_legend=None,
                   show_construction=True,
                   map_style=None):
        
        point_data_to_show = point_data_to_show or []

        # Make points and paths lists.
        if point_gdf is None:
            point_gdf = []
        elif not isinstance(point_gdf, list):
            point_gdf = [point_gdf]
        if not isinstance(df, list):
            df = [df]

        # Separate layers let deck.gl hide affected points (including picking
        # and accuracy centers) without discarding their data or count modes.
        split_points = []
        has_construction = False
        for points in point_gdf:
            if points is not None and "construction_affected" in points:
                affected = points.construction_affected.fillna(False).astype(bool)
                has_construction |= bool(affected.any())
                split_points.extend([points[~affected].copy(), points[affected].copy()])
            else:
                split_points.append(points)
        point_gdf = split_points
        if has_construction:
            point_data_to_show = list(dict.fromkeys([
                *point_data_to_show, "construction_affected", "construction_reason"
            ]))
        metric_settings = Plotter._flow_metric_settings(point_gdf)

        # cut df to point gdf (just plot the regional network
        if cut_network:
            geo_union = []
            for points in point_gdf:
                if points is not None and not points.empty:
                    geo_union.extend(points.geometry)

            if geo_union:
                geo_union = (gpd.GeoSeries([unary_union(geo_union)],crs="EPSG:4326")
                            .to_crs("EPSG:2056")
                            .buffer(1_000)
                            .to_crs("EPSG:4326"))
                xmin, ymin, xmax, ymax = geo_union.total_bounds
                for i in range(len(df)):
                    df[i] = df[i].cx[xmin:xmax, ymin:ymax]

        # Preserve every real vertex and keep multipart geometries as
        # independent paths rather than joining them with artificial chords.
        prepared_paths = []
        for dfi in df:
            path_fields = list(data_to_show)
            if path_color_column and path_color_column in dfi.columns:
                path_fields.append(path_color_column)
            prepared_paths.append(Plotter._prepare_path_data(dfi, path_fields))
        df = prepared_paths
        for path_data in df:
            path_data["_tooltip_html"] = path_data.apply(
                lambda row: Plotter._build_tooltip_html(row, data_to_show), axis=1
            )

        layers = []
        for i, dfi in enumerate(df):
            # Define the PathLayer
            path_layer = pdk.Layer(
                "PathLayer",
                dfi,
                pickable=True,
                auto_highlight=True,      
                get_path="path",
                get_width=1.5,
                get_color=(
                    path_color_column
                    if path_color_column and path_color_column in dfi.columns
                    else ([0,0,255] if i==0 else [199, 21, 133])
                ),
                highlight_color=[255, 0, 0],      
                width_min_pixels=1 if i==0 else 2,
            )
            
            layers.append(path_layer)
        
        # Add optional point layers. The initial view uses percentage
        # difference and browser controls can switch the accessor dynamically.
        def color_map(value, lower, upper):
            if pd.isna(value) or not np.isfinite(value):
                return [128, 128, 128, 180]
            clipped = np.clip(value, lower, upper)
            normalized = (clipped - lower) / (upper - lower)
            color = plt.get_cmap("bwr")(normalized)
            return [
                int(color[0] * 255),
                int(color[1] * 255),
                int(color[2] * 255),
                230,
            ]

        initial_metric = next(iter(metric_settings), None)
        has_count_bounds = False
        if point_gdf:
            colors = [[255, 0, 0], [0, 102, 51], [128, 0, 128]]
            for i, gdf in enumerate(point_gdf):
                if gdf is not None and not gdf.empty:
                    affected_layer = "construction_affected" in gdf and bool(gdf.construction_affected.all())
                    layer_key = f"{i}-construction" if affected_layer else str(i)
                    visible = show_construction or not affected_layer
                    gdf = gdf.copy().reset_index(drop=True)
                    gdf["coordinates"] = gdf.geometry.apply(
                        lambda geometry: [geometry.x, geometry.y]
                    )
                    if initial_metric:
                        settings = metric_settings[initial_metric]
                        gdf["color"] = gdf[initial_metric].apply(
                            lambda value: color_map(
                                value, settings["lower"], settings["upper"]
                            )
                        )

                    gdf["_details_html"] = gdf.apply(
                        lambda row: Plotter._build_tooltip_html(row, point_data_to_show), axis=1
                    )
                    hover_fields = FLOW_MAP_TOOLTIP_FIELDS if "geh" in gdf else point_data_to_show
                    gdf["_tooltip_html"] = gdf.apply(
                        lambda row: Plotter._build_tooltip_html(row, hover_fields), axis=1
                    )
                    gdf, layer_has_bounds = Plotter._prepare_count_modes(gdf, point_data_to_show)
                    has_count_bounds |= layer_has_bounds
                    point_layer = pdk.Layer(
                        "ScatterplotLayer",
                        gdf,
                        id=f"counts-points-{layer_key}",
                        visible=visible,
                        pickable=True,
                        get_position="coordinates",
                        get_fill_color="color" if "color" in gdf else colors[i % len(colors)],
                        get_radius=2,
                        radius_min_pixels=6,
                    )
                    layers.append(point_layer)

                    if "pdiff" in gdf.columns:
                        absolute_pdiff = pd.to_numeric(
                            gdf["pdiff"], errors="coerce"
                        ).abs()
                        transparent = [0, 0, 0, 0]
                        gdf["quality_green_color"] = [
                            [0, 170, 90, 255] if difference < 20 else transparent
                            for difference in absolute_pdiff
                        ]
                        gdf["quality_gold_color"] = [
                            [255, 193, 7, 255] if difference < 10 else transparent
                            for difference in absolute_pdiff
                        ]
                        layers.append(
                            pdk.Layer(
                                "ScatterplotLayer",
                                gdf,
                                id=f"counts-quality-green-{layer_key}",
                                visible=visible,
                                pickable=False,
                                get_position="coordinates",
                                get_fill_color="quality_green_color",
                                get_radius=1,
                                radius_min_pixels=4,
                                radius_max_pixels=4,
                            )
                        )
                        layers.append(
                            pdk.Layer(
                                "ScatterplotLayer",
                                gdf,
                                id=f"counts-quality-gold-{layer_key}",
                                visible=visible,
                                pickable=False,
                                get_position="coordinates",
                                get_fill_color="quality_gold_color",
                                get_radius=1,
                                radius_min_pixels=3,
                                radius_max_pixels=3,
                            )
                        )
        
        # plot the border
        if border is not None:            
            border["coordinates"] = border.geometry.exterior.apply(lambda x: list(x.coords))
            polygon_layer = pdk.Layer( "PolygonLayer",
                                        border,
                                        get_polygon="coordinates",
                                        get_fill_color=[0, 0, 0, 0],  # Semi-transparent green
                                        stroked=True,
                                        get_line_color=[0, 0, 0],
                                        line_width_min_pixels=2,
                                        pickable=False)
            layers.append(polygon_layer)
            
        if any(points is not None and "_matched_paths" in points for points in point_gdf):
            layers.extend([
                pdk.Layer("PathLayer", [], id="counts-match-connectors", get_path="path",
                          get_color=[220, 35, 45, 220], width_min_pixels=1.5, pickable=False),
                pdk.Layer("PathLayer", [], id="counts-selected-link", get_path="path",
                          get_color=[255, 140, 0, 255], width_min_pixels=6, pickable=False),
                pdk.Layer("PathLayer", [], id="counts-selected-direction", get_path="path",
                          get_color=[85, 40, 0, 255], width_min_pixels=3, pickable=False),
                pdk.Layer("ScatterplotLayer", [], id="counts-selected-point", get_position="coordinates",
                          filled=False, stroked=True, get_line_color=[255, 140, 0, 255],
                          line_width_min_pixels=3, radius_min_pixels=11, pickable=False),
            ])

        # Calculate the view center from all real vertices in the first layer.
        coordinates = [coordinate for path in df[0].path for coordinate in path]
        if not coordinates:
            coordinates = [[point.x, point.y] for points in point_gdf
                           if points is not None for point in points.geometry]
        if not coordinates:
            coordinates = [[8.23, 46.8]]
        mean_x = np.mean([coordinate[0] for coordinate in coordinates])
        mean_y = np.mean([coordinate[1] for coordinate in coordinates])
    
        view_state = pdk.ViewState(
            longitude=mean_x,
            latitude=mean_y,
            zoom=12,
            pitch=0,
        )
    
        # Every layer provides only the rows applicable to its own objects.
        tooltip = {
            "html": "{_tooltip_html}",
            "style": {"color": "white", "background-color": "black", "padding": "10px"}
        }
    
        # Keep Voyager as the default while allowing another public background.
        r = pdk.Deck(
            layers=layers,
            initial_view_state=view_state,
            tooltip=tooltip,
            map_style=(map_style if map_style is not None
                       else "https://basemaps.cartocdn.com/gl/voyager-gl-style/style.json")
        )
    
        # Save the map as an HTML file and add browser-side controls.
        if path_to_save:
            r.to_html(path_to_save, notebook_display=False)
            Plotter._inject_flow_metric_controls(path_to_save, metric_settings, has_count_bounds,
                                                has_construction, show_construction)
            Plotter._inject_path_color_legend(path_to_save, path_color_legend)
            logger.info(f"Map saved to {path_to_save}")
        else:
            return r
        

        
        
        
        
