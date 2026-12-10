"""A portable HTML entry point for the two existing SUMO-related analyses."""

import json
from html import escape
from pathlib import Path
from urllib.parse import quote

import pandas as pd

from analysis.mode_shares.export import export_mode_shares
from analysis.sumo.metrics import render


def generate(destination, counts, mode_shares, performance=None):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    mode_shares = export_mode_shares(mode_shares, destination / "mode_shares")
    overview = render(performance) if performance is not None else ""
    if performance is not None:
        (destination / "performance.json").write_text(json.dumps(performance, indent=2, allow_nan=False) + "\n")

    def relative(path):
        return quote(Path(path).relative_to(destination).as_posix())

    # Link relative paths so the whole report folder can be downloaded together.
    counts_report = relative(counts["report"])
    modes_report = relative(mode_shares["report"])
    counts_map = relative(Path(counts["directory"]) / "map.html")
    counts_plot = relative(Path(counts["directory"]) / "comparison.png")
    # Keep the optional French comparisons out of the combined SUMO report.
    figures = sorted((path for path in mode_shares["figures"]
                      if Path(path).relative_to(mode_shares["directory"]).parts[0] != "french"), key=lambda value: (
        Path(value).name != "global_mode_shares.png", value
    ))
    gallery = "\n".join(
        f'<figure><figcaption>{escape(Path(path).stem.replace("_", " ").title())}</figcaption>'
        f'<a href="{relative(path)}"><img loading="lazy" src="{relative(path)}" '
        f'alt="{escape(Path(path).stem.replace("_", " "), quote=True)}"></a></figure>'
        for path in figures
    )

    # Summaries keep the underlying counts, cohorts and calculations unchanged.
    statistics = pd.DataFrame(counts["statistics"]).rename(columns={
        "source": "Source", "observations": "Observations", "matched": "Matched",
        "compared": "Compared", "mae": "MAE (veh/day)", "rmse": "RMSE (veh/day)",
        "mean_hour_geh_below_5_pct": "Mean-hour GEH < 5 (%)",
    })
    columns = ["Source", "Observations", "Matched", "Compared", "MAE (veh/day)",
               "RMSE (veh/day)", "Mean-hour GEH < 5 (%)"]
    table = statistics[columns].to_html(index=False, border=0, float_format=lambda x: f"{x:,.1f}")
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SUMO scenario analysis</title><style>
body{{margin:0;background:#f3f6f8;color:#20323d;font:16px/1.55 system-ui,sans-serif}}
main{{max-width:1240px;margin:32px auto;padding:0 20px 40px}}
h1,h2{{color:#163f50}} nav{{display:flex;gap:20px;flex-wrap:wrap}}
a{{color:#006c83}}section{{margin-top:26px;padding:24px;background:white;border-radius:12px}}
.note{{color:#526874}}.table{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;font-size:14px}}
td,th{{text-align:right;padding:9px;border-bottom:1px solid #dce5ea}}
td:first-child,th:first-child{{text-align:left}}img{{max-width:100%;height:auto}}
iframe{{width:100%;height:760px;border:1px solid #dce5ea;border-radius:8px}}
figure{{margin:24px 0}}figcaption{{font-weight:600;margin-bottom:8px}}
.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px}}
.metric{{background:#edf4f7;padding:16px;border-radius:9px}}.metric span,.metric small{{display:block}}
.metric strong{{display:block;font-size:28px;color:#163f50;margin:5px 0}}.metric small{{color:#526874}}
</style></head><body><main>
<h1>SUMO scenario analysis</h1>
<nav><a href="#overview">Key metrics</a><a href="#counts">Regional traffic counts</a><a href="#mode-shares">Eqasim mode shares</a></nav>
{overview}
<section id="counts"><h2>Regional traffic counts</h2>
<p>Observed all-lane counts compared with the regional SUMO simulation.
Directional observations use one directed edge; two-way observations use an opposite edge pair.</p>
<div class="table">{table}</div>
<p class="note">GEH compares mean hourly flows from daily totals, rather than measured hourly profiles.
Sources can overlap: source totals are not network traffic totals.</p>
<p><a href="{counts_report}">Full counts report and matching audit</a> ·
<a href="{counts_map}">Open interactive counts map</a></p>
<img loading="lazy" src="{counts_plot}" alt="Regional SUMO traffic-count comparison">
<iframe loading="lazy" src="{counts_map}" title="Regional SUMO traffic counts"></iframe>
</section>
<section id="mode-shares"><h2>Eqasim mode shares</h2>
<p>These figures reuse <code>analysis.mode_shares</code> with the modes chosen in eqasim's
prepared population, before filtering demand to the modes simulated in SUMO. They include
the existing survey comparisons and national and demographic summaries.</p>
<p><a href="{modes_report}">Open interactive mode shares and select a region</a></p>
{gallery}</section>
</main></body></html>
"""
    path = destination / "index.html"
    path.write_text(page, encoding="utf-8")
    manifest = {
        "report": "index.html", "counts_report": counts_report, "counts_map": counts_map,
        "mode_shares_report": modes_report, "mode_shares_source": "eqasim",
        "mode_shares_figures": [relative(path) for path in figures],
        "performance": "performance.json" if performance is not None else None,
    }
    (destination / "report.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {"directory": str(destination), "report": str(path),
            "counts": counts["report"], "mode_shares": mode_shares["report"]}
