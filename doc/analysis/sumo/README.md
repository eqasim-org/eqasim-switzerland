# SUMO scenario analysis

Run both analyses and generate one report:

```bash
uv run -m synpp config_dib_sumo.yml --run analysis.sumo.run
```

The entry point is `<output_path>/<output_id>/analysis/sumo/index.html`.
It embeds the traffic-count figures and map and the existing eqasim mode-share
figures, with links to both detailed interactive reports. All links are relative:
copy the entire `analysis/sumo/` output folder to view it locally.
The combined report omits the optional French mode-share figures.

The report opens with simulation-health and count-fit metrics, cached in
`analysis.sumo.performance`: inserted vehicles, arrival-record coverage, final
running/insertion queues, teleport events and distinct affected-vehicle fractions,
and mean/median/P95 travel duration, time loss, standing time and insertion delay.
Severe-delay fractions, maximum delays and day-zero morning/evening time-loss
summaries expose tails that daily averages can hide. Peak cohorts use actual
insertion times, rather than desired departure times.
Count agreement includes GEH bands, WMAPE, signed bias, MAE and RMSE by source.
`performance.json` provides the values, denominators and definitions.

Telemetry is read from the same exported simulation as the counts analysis.
Distinct teleport fractions require a complete warnings log; missing data remain
unavailable. SUMO's final arrival count can include exits during teleportation, so
the report also shows valid-arrival trip records and warns about negative arrival
times. Delay quantiles use valid-arrival records only and one-second resolution.
Time loss already includes standing time. Full-run performance and the default
00:00–24:00 count comparison have different time scopes; GEH here uses daily
all-lane totals divided by 24, not observed hourly profiles.

```mermaid
flowchart TD
    exported[Exported regional SUMO simulation] --> inputs[analysis.sumo.counts.inputs]
    inputs --> prepare[analysis.sumo.counts.prepare]
    observations[Observed traffic counts] --> prepare
    prepare --> matching[analysis.sumo.counts.matching]
    matching --> flows[analysis.sumo.counts.flows]
    inputs --> flows
    flows --> counts[analysis.sumo.counts]
    prepared[Prepared eqasim population with chosen modes] --> existing[analysis.mode_shares.run: from_eqasim=true]
    survey[Survey and geography inputs] --> existing
    existing --> modes[mode_choice.mode_shares]
    counts --> run[analysis.sumo.run: combined report]
    counts --> performance[analysis.sumo.performance]
    inputs --> performance
    performance --> run
    modes --> run
```

## Stages

- `analysis.sumo.counts`: [regional counts, matching and comparisons](counts/README.md).
  This replaces the previous `analysis.sumo_counts` namespace; its configuration
  options keep their `sumo_counts_` names. Outputs are under `analysis/sumo/counts/`.
- `mode_choice.mode_shares` (`mode_choice/mode_shares.py`): calls the existing
  `analysis.mode_shares.run` with `analysis.mode_shares.from_eqasim: true` for this
  dependency. Its figures, data and spatial report are shared with
  `analysis.mode_choice.run`. No duplicate mode-share calculations are maintained.
  This does not read MATSim simulation results or use the SUMO car/truck-only
  demand as the mode-share denominator.
- `analysis.sumo.run`: combines both results into `index.html` and `report.json`,
  copying the shared mode-share outputs into `analysis/sumo/mode_shares/` so the
  report remains portable. The previous `analysis.sumo.mode_shares` stage has moved
  to `mode_choice.mode_shares`; its stage implementation is no longer in an
  `__init__.py` file.

The existing mode-share cohorts and survey weights are preserved. Static figures
include the original national and demographic comparisons; the spatial report
allows selecting a canton, municipality or custom area. Counts remain restricted
to the modeled SUMO region. Both analyses reuse prepared inputs and completed
simulation results; neither SUMO nor MATSim is a dependency of this analysis.

For counts alone, use `--run analysis.sumo.counts`; for mode shares alone, use
`--run mode_choice.mode_shares`. Population mode choice must already have been
performed for the modeled scenario. Normal Synpp execution may build missing or
invalidated prepared inputs; use the existing cache/debug workflow when explicitly
analyzing a completed scenario whose source code has subsequently changed.
