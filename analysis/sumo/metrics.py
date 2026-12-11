"""Explicit denominators and output semantics for the simulation overview."""

import math
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from scripts.monitoring.quality.sumo import (
    simulation_statistics, summary_statistics, trip_statistics,
)
from sumo.functions.scenario.tools import elements


def percent(numerator, denominator):
    return 100 * numerator / denominator if numerator is not None and denominator else None


def teleport_statistics(path, inserted, expected):
    """Count events separately from distinct vehicles; require a complete log."""
    path = Path(path)
    vehicles, edges, exits = Counter(), Counter(), set()
    if path.is_file():
        with path.open(errors="replace") as stream:
            for line in stream:
                match = re.search(r"\bTeleporting vehicle ['\"](.+?)['\"]", line)
                if match:
                    vehicles[match[1]] += 1
                    edge = re.search(r"from edge ['\"](.+?)['\"]", line)
                    if edge:
                        edges[edge[1]] += 1
                match = re.search(r"\bVehicle ['\"](.+?)['\"] teleports beyond arrival edge", line)
                if match:
                    exits.add(match[1])
    complete = path.is_file() and expected is not None and sum(vehicles.values()) == expected
    return {
        "events": expected,
        "events_per_100_inserted": percent(expected, inserted),
        "logged_events": sum(vehicles.values()) if path.is_file() else None,
        "complete_warning_log": complete,
        "affected_vehicles": len(vehicles) if complete else None,
        "affected_vehicles_pct": percent(len(vehicles), inserted) if complete else None,
        "beyond_arrival_vehicles": len(exits) if complete else None,
        "top_origin_edges": [{"edge": edge, "events": count} for edge, count in edges.most_common(10)],
    }


def count_agreement(path):
    frame = pd.read_csv(path)
    good = frame.loc[frame.compared.eq(True)].copy()
    rows = []
    for source, group in [("all", good), *good.groupby("source")]:
        error = group.simulated_flow - group.observed
        total = float(group.observed.sum())
        rows.append({
            "source": source, "compared": len(group),
            "geh_below_5_pct": percent(int(group.geh_mean_hour.lt(5).sum()), len(group)),
            "geh_5_to_10_pct": percent(int((group.geh_mean_hour.ge(5) & group.geh_mean_hour.lt(10)).sum()), len(group)),
            "geh_at_least_10_pct": percent(int(group.geh_mean_hour.ge(10).sum()), len(group)),
            "wmape_pct": percent(float(error.abs().sum()), total),
            "signed_bias_pct": percent(float(error.sum()), total),
            "mae_vehicles_day": float(error.abs().mean()) if len(group) else None,
            "rmse_vehicles_day": float((error.pow(2).mean()) ** .5) if len(group) else None,
        })
    return {"observations": len(frame), "compared": len(good),
            "minimum_daily_flow": float(frame.minimum_daily_flow.iloc[0]) if len(frame) and 'minimum_daily_flow' in frame else None,
            "comparison_coverage_pct": percent(len(good), len(frame)), "by_source": rows}


def delay_tails(path):
    """Expose rare severe delays and day-zero peak periods with bounded histograms."""
    counts, maxima = Counter(), Counter()
    windows = [("Morning: inserted 07:00–10:00", 7 * 3600, 10 * 3600),
               ("Evening: inserted 16:00–19:00", 16 * 3600, 19 * 3600)]
    totals = [Counter(), Counter()]
    histograms = [Counter(), Counter()]
    for trip in elements(path, ("tripinfo",)):
        depart, arrival = float(trip.get("depart", -1)), float(trip.get("arrival", -1))
        counts["inserted_after_24h"] += depart >= 86400
        if depart < 0 or arrival < 0 or trip.get("vaporized"):
            continue
        loss = float(trip.get("timeLoss", 0))
        insertion = float(trip.get("departDelay", 0))
        duration = float(trip.get("duration", 0))
        counts["valid_arrivals"] += 1
        counts["time_loss_gt_15min"] += loss > 900
        counts["time_loss_gt_1h"] += loss > 3600
        counts["insertion_delay_gt_1min"] += insertion > 60
        for key, value in (("time_loss", loss), ("insertion_delay", insertion), ("duration", duration)):
            maxima[key] = max(maxima[key], value)
        for i, (_, begin, end) in enumerate(windows):
            if begin <= depart < end:
                totals[i]["count"] += 1
                totals[i]["loss"] += loss
                histograms[i][round(loss)] += 1
    rows = []
    for (label, _, _), total, histogram in zip(windows, totals, histograms):
        cumulative, p95 = 0, None
        for seconds, frequency in sorted(histogram.items()):
            cumulative += frequency
            if cumulative >= math.ceil(.95 * total["count"]):
                p95 = seconds
                break
        rows.append({"period": label, "vehicles": total["count"],
                     "mean_time_loss_s": total["loss"] / total["count"] if total["count"] else None,
                     "p95_time_loss_s": p95})
    return {"counts": dict(counts), "maxima_seconds": dict(maxima),
            "time_loss_gt_1h_pct": percent(counts["time_loss_gt_1h"], counts["valid_arrivals"]),
            "peak_periods": rows}


def collect(results, counts):
    results, counts = Path(results), Path(counts)
    statistics = simulation_statistics(results / "statistics.xml.gz")
    summary = summary_statistics(results / "summary.xml.gz")
    trips = trip_statistics(results / "tripinfo.xml.gz")
    tails = delay_tails(results / "tripinfo.xml.gz")
    final = summary["final"]

    def value(key):
        text = final.get(key)
        return float(text) if text is not None and math.isfinite(float(text)) else None

    inserted = statistics.get("vehicles", {}).get("inserted", value("inserted"))
    loaded = statistics.get("vehicles", {}).get("loaded", value("loaded"))
    teleports = teleport_statistics(results / "warnings.log", inserted,
                                    statistics.get("teleports", {}).get("total"))
    completed = trips["states"].get("completed", 0)
    missing_arrivals = trips["states"].get("unfinished", 0)
    notes = [
        "Count GEH uses daily all-lane totals divided by 24, summed across represented directions; it is not peak-hour validation.",
        "Count agreement uses only regional observations with BOTH observed and simulated daily flows above the configured minimum; excluded records and the threshold remain in the count comparison audit.",
        "Source stations can overlap. WMAPE is sum(abs(simulated-observed))/sum(observed); signed bias uses signed errors. These compare observations, not network demand totals.",
        "Teleport events/inserted and distinct affected vehicles/inserted are different measures; affected fractions require the complete warnings log.",
        "Time loss includes junction delays and driving below desired speed, including standing; do not add waiting time to time loss. Departure delay is waiting before insertion.",
        "Delay means and quantiles cover tripinfo records with valid arrival times only; quantiles have one-second resolution. They include vehicles that teleported and later arrived.",
        "Completion counters cover the whole run, including departures after midnight; the traffic-count comparison defaults to 00:00–24:00.",
        "Low teleport rates indicate numerical stability, not validation of travel times or OD demand."
    ]
    if missing_arrivals:
        notes.append(
            f"{missing_arrivals} inserted tripinfo records have negative arrival times. The log records "
            f"{teleports['beyond_arrival_vehicles']} vehicles teleporting beyond their arrival edge. "
            "SUMO's arrived counter can include such exits; these records are excluded from completed-trip delay quantiles."
        )
    return {
        "vehicles": {
            "loaded": loaded, "inserted": inserted,
            "inserted_pct_of_loaded": percent(inserted, loaded),
            "summary_arrived": value("arrived"), "summary_arrived_pct": percent(value("arrived"), inserted),
            "valid_arrival_trip_records": completed, "valid_arrival_records_pct": percent(completed, inserted),
            "negative_arrival_records": missing_arrivals,
            "running_at_end": value("running"), "waiting_insertion_at_end": value("waiting"),
            "discarded": value("discarded"), "simulation_end_seconds": value("time"),
        },
        "teleports": {**teleports, "causes": statistics.get("teleports", {})},
        "completed_trip_metrics": trips["completed_metrics"],
        "delay_tails": tails,
        "peak_vehicles": summary["peak"], "safety": statistics.get("safety", {}),
        "count_agreement": count_agreement(counts / "comparison.csv"),
        "notes": notes,
    }


def render(data):
    """Compact cards and detailed tables with units and denominators visible."""
    from html import escape

    def fmt(value, digits=1):
        return "unavailable" if value is None else f"{value:,.{digits}f}"

    vehicles, teleports = data["vehicles"], data["teleports"]
    agreement = data["count_agreement"]
    overall = agreement["by_source"][0]
    cards = [
        ("Inserted vehicles", fmt(vehicles["inserted"], 0), "Full simulation run"),
        ("Valid arrival records", fmt(vehicles["valid_arrival_records_pct"], 3) + "%", "Tripinfo records / inserted vehicles"),
        ("Vehicles teleported", fmt(teleports["affected_vehicles_pct"], 4) + "%", f"{fmt(teleports['affected_vehicles'], 0)} distinct / inserted vehicles"),
        ("Teleport events", fmt(teleports["events"], 0), fmt(teleports["events_per_100_inserted"], 4) + " events per 100 inserted"),
        ("Mean-hour GEH < 5", fmt(overall["geh_below_5_pct"]) + "%", f"{agreement['compared']} compared observations"),
        ("Mean-hour GEH ≥ 10", fmt(overall["geh_at_least_10_pct"]) + "%", "All-lane daily totals / 24"),
        ("Time loss > 1 hour", fmt(data["delay_tails"]["time_loss_gt_1h_pct"], 3) + "%", "Fraction of valid-arrival trip records"),
    ]
    card_html = "".join(f'<div class="metric"><span>{escape(label)}</span><strong>{escape(value)}</strong><small>{escape(note)}</small></div>'
                        for label, value, note in cards)
    delay_rows = ""
    for key, label in [("duration", "Travel duration"), ("timeLoss", "Time loss below desired speed"),
                       ("waitingTime", "Standing / waiting time"), ("departDelay", "Departure insertion delay")]:
        values = data["completed_trip_metrics"].get(key, {})
        delay_rows += f'<tr><td>{label} (s)</td>' + "".join(f'<td>{fmt(values.get(k))}</td>' for k in ("mean", "p50", "p95")) + '</tr>'
    count_table = pd.DataFrame(agreement["by_source"]).rename(columns={
        "source": "Source", "compared": "N", "geh_below_5_pct": "GEH < 5 (%)",
        "geh_5_to_10_pct": "GEH 5–10 (%)", "geh_at_least_10_pct": "GEH ≥ 10 (%)",
        "wmape_pct": "WMAPE (%)", "signed_bias_pct": "Signed bias (%)",
        "mae_vehicles_day": "MAE (veh/day)", "rmse_vehicles_day": "RMSE (veh/day)",
    }).to_html(index=False, border=0, na_rep="unavailable", float_format=lambda x: f"{x:,.1f}")
    notes = "".join(f"<li>{escape(note)}</li>" for note in data["notes"])
    tails = data["delay_tails"]
    peak_table = pd.DataFrame(tails["peak_periods"]).rename(columns={
        "period": "Actual insertion period (day 0)", "vehicles": "Vehicles",
        "mean_time_loss_s": "Mean time loss (s)", "p95_time_loss_s": "P95 time loss (s)",
    }).to_html(index=False, border=0, na_rep="unavailable", float_format=lambda x: f"{x:,.1f}")
    exceptions = ""
    if teleports["beyond_arrival_vehicles"]:
        exceptions = f'<p class="note">{teleports["beyond_arrival_vehicles"]} vehicles exited while teleporting beyond their destination edge; their arrival records require separate treatment.</p>'
    return f'''<section id="overview"><h2>Simulation health and count agreement</h2>
<div class="metrics">{card_html}</div>
<p>Comparison coverage: {agreement['compared']}/{agreement['observations']} observations ({fmt(agreement['comparison_coverage_pct'])}%).
At simulation end: {fmt(vehicles['running_at_end'], 0)} vehicles running;
{fmt(vehicles['waiting_insertion_at_end'], 0)} waiting for insertion.
SUMO's arrived counter: {fmt(vehicles['summary_arrived'], 0)} ({fmt(vehicles['summary_arrived_pct'], 3)}% of inserted).
Negative-arrival trip records: {vehicles['negative_arrival_records']}.</p>
{exceptions}
<h3>Trip durations and delays</h3><p>{vehicles['valid_arrival_trip_records']:,} valid-arrival trip records; means, median and 95th percentile.</p>
<div class="table"><table><thead><tr><th>Measure</th><th>Mean</th><th>Median</th><th>P95</th></tr></thead><tbody>{delay_rows}</tbody></table></div>
<p>{tails['counts'].get('time_loss_gt_1h', 0):,} valid-arrival trips lost more than one hour.
Largest time loss: {fmt(tails['maxima_seconds'].get('time_loss'))} s;
largest insertion delay: {fmt(tails['maxima_seconds'].get('insertion_delay'))} s.
{tails['counts'].get('inserted_after_24h', 0):,} vehicles were inserted after simulation hour 24.</p>
<div class="table">{peak_table}</div>
<h3>Traffic-count fit by source</h3><div class="table">{count_table}</div>
<details><summary>Definitions and limitations</summary><ul>{notes}</ul></details>
<p><a href="performance.json">Download metrics and definitions</a></p></section>'''
