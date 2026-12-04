"""Transparent regional count comparisons, including unmatched observations."""

import json
from html import escape
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from analysis.sumo.counts.map import write_map


def comparison(observations, matches, audit, daily):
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
    result["compared"] = (
        result.match_status.eq("matched") & result.simulated_flow.notna()
    )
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


def draw(frame, path):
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
        title="Matched observations · no discrepancy filtering",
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
    axes[1, 0].set(title="Matching coverage", ylabel="Observations")
    worst = good.nlargest(15, "geh_mean_hour").iloc[::-1]
    axes[1, 1].barh(worst.id, worst.geh_mean_hour, color="#b54747")
    axes[1, 1].set(xlabel="Mean-hour GEH", title="Largest discrepancies (retained)")
    fig.suptitle("Regional SUMO | Traffic-count comparison", fontsize=19, weight="bold")
    fig.savefig(path, dpi=150)
    fig.clear()


def generate(context):
    prepared = context.stage("analysis.sumo.counts.prepare")
    matched = context.stage("analysis.sumo.counts.matching")
    flows = context.stage("analysis.sumo.counts.flows")
    observations = gpd.read_parquet(prepared["observations"])
    matches = pd.read_parquet(matched["matches"])
    daily = pd.read_parquet(flows["daily"])
    frame = comparison(observations, matches, pd.read_csv(matched["audit"]), daily)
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
    stats = statistics(frame)
    (destination / "statistics.json").write_text(json.dumps(stats, indent=2) + "\n")
    draw(frame, destination / "comparison.png")
    roads = gpd.read_parquet(prepared["roads"])
    write_map(frame, matches, roads, daily, hourly, destination / "map.html")
    notes = [
        "Only observation locations covered by the configured regional polygon are retained.",
        "Directional measurements use one directed edge; two-way measurements require an opposite pair. Declared one-way approaches with zero opposite counts use a single edge. Each edge includes ALL lanes: no per-lane division.",
        "Vaud direction 0 totals are not added to directions 1/2. Lausanne directional records are not also compared as combined totals.",
        "SUMO flow = entered + departed per edge, over 00:00–24:00 by default. This is an edge-entry approximation, not an exact detector at the station position.",
        "No additional sample expansion is applied: scenario upsampling has already occurred.",
        "Observed counts may include vehicle classes absent from the selected SUMO demand. Sources/years and unspecified Lausanne day type remain explicit.",
        "Cross-source stations may overlap; source-specific statistics should be preferred. No stations are removed based on observed/simulated disagreement.",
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
