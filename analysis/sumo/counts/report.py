"""Transparent regional count comparisons, including unmatched observations."""

import json
from html import escape
from pathlib import Path
from numbers import Real

import geopandas as gpd
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from analysis.sumo.counts.map import write_map


def comparison(observations, matches, audit, daily, minimum_daily_flow=240.0):
    if (isinstance(minimum_daily_flow, bool) or not isinstance(minimum_daily_flow, Real)
            or not np.isfinite(minimum_daily_flow) or minimum_daily_flow < 0):
        raise ValueError('sumo_counts_min_daily_flow must be finite and nonnegative')
    joined = matches.merge(daily, on="link_id", how="left", validate="many_to_one")
    grouped = (
        joined.groupby("id")
        .agg(
            simulated_flow=("simulated_flow", lambda s: s.sum(min_count=len(s))),
            edge_ids=("link_id", lambda s: ",".join(s)),
            matched_lanes=("num_lanes", "sum"),
        )
        .reset_index()
    )
    result = observations.merge(audit, on="id", validate="one_to_one").merge(
        grouped, on="id", how="left", validate="one_to_one"
    )
    result['inside_region'] = result.get('inside_region', True)
    result['minimum_daily_flow'] = float(minimum_daily_flow)
    result['comparison_exclusion'] = np.select(
        [~result.inside_region, ~np.isfinite(result.observed) | result.observed.lt(0),
         result.observed.eq(0), ~result.match_status.eq('matched'),
         ~np.isfinite(result.simulated_flow), result.simulated_flow.le(0),
         result.observed.le(minimum_daily_flow), result.simulated_flow.le(minimum_daily_flow)],
        ['outside_region', 'invalid_observed_flow', 'zero_observed_flow', 'unmatched',
         'missing_simulated_flow', 'zero_simulated_flow', 'low_observed_flow', 'low_simulated_flow'], default='')
    result["compared"] = result.comparison_exclusion.eq('')
    result["difference"] = result.simulated_flow - result.observed
    result["percent_difference"] = np.where(
        result.observed > 0, 100 * result["difference"] / result.observed, np.nan
    )
    denom = result.observed + result.simulated_flow
    result["geh_daily"] = np.sqrt(
        np.divide(
            2 * result["difference"] ** 2,
            denom,
            where=denom > 0,
            out=np.zeros(len(result)),
        )
    )
    result.loc[~result.compared, "geh_daily"] = np.nan
    result["geh_mean_hour"] = result.geh_daily / np.sqrt(24)
    return result


def statistics(frame):
    rows = []
    for name, group in [("all", frame), *list(frame.groupby("source"))]:
        good = group.loc[group.compared]
        rows.append(
            dict(
                source=name,
                observations=len(group),
                matched=int(group.match_status.eq("matched").sum()),
                compared=len(good),
                mae=float(good["difference"].abs().mean()) if len(good) else None,
                rmse=float(np.sqrt((good["difference"] ** 2).mean()))
                if len(good)
                else None,
                observed_total=float(good.observed.sum()),
                simulated_total=float(good.simulated_flow.sum()),
                mean_hour_geh_below_5_pct=float(100 * good.geh_mean_hour.lt(5).mean())
                if len(good)
                else None,
            )
        )
    return rows


def draw(frame, path, minimum_daily_flow=240.0):
    good = frame.loc[frame.compared]
    fig = Figure(figsize=(14, 10), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)
    for source, group in good.groupby("source"):
        axes[0, 0].scatter(
            group.observed, group.simulated_flow, label=source, alpha=0.65, s=22
        )
    maximum = max([1, *good.observed.tolist(), *good.simulated_flow.tolist()])
    axes[0, 0].plot([0, maximum], [0, maximum], color="gray", linestyle="--")
    axes[0, 0].legend()
    axes[0, 0].set(
        xlabel="Observed vehicles/day (all lanes)",
        ylabel="SUMO vehicles/day (all lanes)",
        title=f"Regional observations · both flows > {minimum_daily_flow:g} vehicles/day",
    )
    geh = np.sort(good.geh_mean_hour.to_numpy())
    axes[0, 1].plot(
        geh, np.arange(1, len(geh) + 1) / max(1, len(geh)) * 100, color="#137c8b"
    )
    axes[0, 1].axvline(5, color="gray", linestyle="--")
    axes[0, 1].set(
        xlabel="GEH of mean hourly flow (daily total / 24)",
        ylabel="Cumulative observations (%)",
        title="Mean-hour GEH distribution",
    )
    counts = frame.groupby(["source", "match_status"]).size().unstack(fill_value=0)
    counts.plot.bar(ax=axes[1, 0], stacked=True, rot=0)
    axes[1, 0].set(title="Matching coverage · all regional observations", ylabel="Observations")
    worst = good.nlargest(15, "geh_mean_hour").iloc[::-1]
    axes[1, 1].barh(worst.id, worst.geh_mean_hour, color="#b54747")
    axes[1, 1].set(xlabel="Mean-hour GEH", title="Largest discrepancies (retained)")
    fig.suptitle("Regional SUMO | Traffic-count comparison", fontsize=19, weight="bold")
    fig.savefig(path, dpi=150)
    fig.clear()


def generate(context):
    from analysis.sumo.counts.tools import inside_region

    inputs = context.stage('analysis.sumo.counts.inputs')
    prepared = context.stage("analysis.sumo.counts.prepare")
    matched = context.stage("analysis.sumo.counts.matching")
    flows = context.stage("analysis.sumo.counts.flows")
    observations = gpd.read_parquet(prepared["observations"])
    # Recheck cached stations against the current polygon at report generation too.
    observations['inside_region'] = inside_region(observations, inputs['region'], context.config('sumo_region_layer'))
    matches = pd.read_parquet(matched["matches"])
    daily = pd.read_parquet(flows["daily"])
    minimum = context.config('sumo_counts_min_daily_flow')
    frame = comparison(observations, matches, pd.read_csv(matched["audit"]), daily, minimum)
    destination = (
        Path(context.config("output_path"))
        / str(context.config("output_id"))
        / "analysis/sumo/counts"
    )
    destination.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination / "comparison.csv", index=False)
    frame.to_file(destination / "comparison.gpkg", driver="GPKG")
    matches.to_csv(destination / "matched_edges.csv", index=False)
    hourly = pd.read_parquet(flows["hourly"])
    hourly = (
        matches[["id", "link_id"]]
        .merge(hourly, on="link_id")
        .groupby(["id", "hour"], as_index=False)
        .simulated_flow.sum()
    )
    hourly.to_csv(destination / "simulated_hourly.csv", index=False)
    regional = frame.loc[frame.inside_region]
    stats = statistics(regional)
    (destination / "statistics.json").write_text(json.dumps(stats, indent=2) + "\n")
    draw(regional, destination / "comparison.png", minimum)
    roads = gpd.read_parquet(prepared["roads"])
    plotted = frame.loc[frame.compared].copy()
    plot_matches = matches.loc[matches.id.isin(plotted.id)]
    write_map(plotted, plot_matches, roads, daily, hourly, destination / "map.html")
    notes = [
        "Only observation locations covered by the configured regional polygon are retained.",
        f"Plots, the interactive map and agreement metrics require BOTH observed and simulated daily flows to be strictly greater than {minimum:g} vehicles/day ({minimum / 24:g} vehicles/hour averaged over 24 hours). Excluded observations remain in comparison.csv with comparison_exclusion reasons. Matching coverage includes all regional observations.",
        "ASTRA sensor locations and reviewed branch definitions take priority over approximate station coordinates. All measured branches must match; lane sensors sharing one edge contribute its flow once. Reviewed footprints may include mainline and entry/exit branches. Other two-way observations require an opposite pair. Each edge includes ALL lanes: no per-lane division.",
        "Vaud direction 0 totals are not added to directions 1/2. Lausanne directional records are not also compared as combined totals.",
        "SUMO flow = entered + departed per edge, over 00:00–24:00 by default. This is an edge-entry approximation, not an exact detector at the station position.",
        "No additional sample expansion is applied: scenario upsampling has already occurred.",
        "Observed counts may include vehicle classes absent from the selected SUMO demand. Sources/years and unspecified Lausanne day type remain explicit.",
        "Cross-source stations may overlap; source-specific statistics should be preferred. Apart from the explicit region and minimum-flow selection, no observations are removed based on disagreement.",
        "Mean-hour GEH uses daily totals divided by 24; it is not a comparison to measured hourly profiles.",
    ]
    text = "".join("<li>" + escape(note) + "</li>" for note in notes)
    table = pd.DataFrame(stats).to_html(index=False, float_format=lambda x: f"{x:,.2f}")
    (destination / "index.html").write_text(
        f'<!doctype html><meta charset="utf-8"><title>SUMO counts</title><style>body{{font:16px system-ui;max-width:1250px;margin:30px auto}}img,iframe{{width:100%}}iframe{{height:650px;border:0}}td,th{{padding:8px}}</style><h1>Regional SUMO traffic counts</h1>{table}<img src="comparison.png"><iframe src="map.html"></iframe><ul>{text}</ul><p><a href="comparison.csv">All observations and matching audit</a> · <a href="matched_edges.csv">Edge matches</a> · <a href="simulated_hourly.csv">Simulated hourly profiles</a></p>'
    )
    return dict(
        directory=str(destination),
        report=str(destination / "index.html"),
        statistics=stats,
    )
