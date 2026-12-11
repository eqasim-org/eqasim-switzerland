# Population mode-choice analysis

`analysis.mode_choice.run` (also `analysis.mode_choice`) publishes mode shares
and link-count diagnostics under `<output_path>/<output_id>/analysis/mode_choice`.
The report reuses the production mode-share renderer through
`analysis.mode_choice.population_mode_shares`. Its calibration
diagnostics remain separate stages: `analysis.mode_choice.mode_shares`,
`analysis.mode_choice.counts`, and `analysis.mode_choice.agent_ascs`. Open the resulting `index.html`; the report folder
is portable, with relative image/data links. Shared population figures are copied
under `population_mode_shares/`; calibration mode shares remain under `mode_shares/`.
Personal ASC figures and statistics live under `agent_ascs/`.

Count reports include separate Lausanne Transcality, Geneva Transcality and CH
panels. By default, their station selection and plots reuse the production
`analysis.counts.run` filters. An unfiltered calibration-link report remains
available under `counts/all_targets/`, with source membership when available.

New count targets save `target_sources.csv` beside `target_flow.csv`; analysis
discovers it through the completed run's recorded target stage. For older runs,
`analysis.mode_choice.count_sources_path` can point to a verified reconstruction
with `source`, `linkId`, `count` (veh/h/lane) and `weight` columns. Source/link
pairs must be unique. Missing provenance is reported, never inferred spatially.

For an already completed run, provide its exact `mode_choice.run` cache directory:

```sh
uv run -m synpp config_dib_sumo.yml --run analysis.mode_choice.run \
  --config analysis.mode_choice.result_path /path/to/mode_choice.run__HASH.cache
```

This path requires `choices.parquet`, `calibration.json`, and (for counts)
`network_flows.parquet`. Personal adjustments come from `network_person_ascs.parquet`.
The reader follows the exact recorded tour batches and input artifacts; it never
chooses the newest population cache. With an explicit result path, the combined
report runs six analysis stages only. It cannot run mode choice, route trips,
estimate parameters or rebuild the scenario. Missing recorded inputs raise an
error. With an empty result path, normal pipeline dependencies remain active.

The population comparison stage, `analysis.mode_choice.population_mode_shares`,
joins the saved choices to the recorded `mode_choice.data.prepare` attributes.
It applies the same population filters and the shared `ModeShareAnalyzer`,
`analysis.mode_shares.simulated.summarize` and `analysis.mode_shares.run` renderer
used by MATSim/eqasim analysis. Age, sex, income and residence therefore come from
the population on which the saved model was applied, not a later scenario.

For a copied or recovered result without a completed Synpp record, place an
`analysis_manifest.json` beside its choices. It has this schema:

```json
{
  "schema_version": 1,
  "batches": ["/exact/path/to/tours_batch_num0.parquet"],
  "stage_results": {
    "mode_choice.data.prepare": "/exact/cache/mode_choice.data.prepare__HASH.p",
    "analysis.mode_shares.target": "/exact/cache/analysis.mode_shares.target__HASH.p",
    "data.spatial.swiss_border": "/exact/cache/data.spatial.swiss_border__HASH.p",
    "data.spatial.cantons": "/exact/cache/data.spatial.cantons__HASH.p",
    "data.spatial.municipalities": "/exact/cache/data.spatial.municipalities__HASH.p",
    "data.external_population.constants": "/exact/cache/data.external_population.constants.p"
  },
  "settings": {
    "include_external_population": true,
    "group_income_classes_in_analysis": false
  }
}
```

Relative paths resolve against the result directory. Keep these artifacts
available and unchanged. Optional `input_versions` records (`path`, `size`,
`mtime_ns`) reject changed source files before regenerating plots. Normal completed
run directories resolve the same references through their parent `pipeline.json`;
a survey target outside the ancestry is accepted only when uniquely compatible
with the population's recorded dependencies.

Set `analysis.mode_choice.output_path` to write to a specific report directory.
Otherwise the usual `<output_path>/<output_id>/analysis/mode_choice` location is used.
For a repeatable analysis-only configuration:

```yaml
working_directory: /path/to/report_cache
run:
  - analysis.mode_choice.run
config:
  output_path: /path/to/output
  output_id: scenario
  analysis.mode_choice.result_path: /path/to/saved_result
  analysis.mode_choice.output_path: /path/to/report
```

Run it with `uv run -m synpp config_mode_choice_report.yml`. Valid intermediate
analysis results are reused; the requested index is republished. The local
`config_mode_choice_report.yml` selects the saved results of job 23385593 and its
existing report directory.

## Mode shares

The population report stage reuses `analysis.mode_shares.run` in eqasim mode,
with Swiss-resident trips and the corresponding Swiss survey comparisons.
The combined report includes its national, demographic and distance figures and
links to its interactive spatial report. These population summaries describe the
prepared scenario before SUMO mode filtering. Calibration diagnostics below use
their own mode-choice-eligible cohort and remain separately labelled.

The mode-share stage joins final trip choices to the compact prepared batches
in Polars and aggregates national, canton and distance-bin shares. Its figures
use the existing mode-share palette. National bars compare microcensus targets,
the fitted mixed-calibration shares, and the final network-calibrated choices.
The mixed national baseline uses the final `global_refinement` shares when
available. Older runs combine the canton fits using the analyzed population's
canton trip counts. Both describe the mixed result before network calibration.
Canton figures show final-minus-target percentage points; distance figures show
final shares without inventing a distance-specific target.

The cohort is **mode-choice eligible trips**, with the calibration minimum
Euclidean distance filter. It includes eligible Swiss residents only. French
residents are excluded from every mode-share panel, including canton comparisons
and the interactive report; French-specific figures are not published. Fixed loop, border, airport, freight and LCV trips are omitted. Counts are
trip-weighted, not tour-weighted. Survey targets and mixed-fit summaries come
from the completed run's calibration report. Network calibration can move shares
away from their earlier microcensus fit.

Files include `global_mode_shares.png`, `cantonal_mode_shares.png`,
`mode_shares_by_distance.png` and CSV tables of the corresponding shares.

## Traffic counts

The count stage reads `network_flows.parquet`, already computed during network
calibration from the selected car drivers' routed passages plus all fixed routed
background demand, including freight, LCV, airport and border traffic. French-resident
vehicles remain included in these network counts: they contribute to observed traffic,
even though they are excluded from the population figures. Repeated passages and population expansion have already been applied;
the analysis does not expand again. Passengers do not add a vehicle. CSV exports
separate selected-car daily vehicles from the fixed background daily contribution.

By default, `analysis.mode_choice.filter_like_counts_run: true` reconstructs
station footprints from the completed run's exact recorded count inputs and
network. It sums saved daily vehicle passages across each station's matched
links, then applies the same source-specific minimum-flow, absolute-error and
percentage-error exclusions as the production canton analyses. Combined results
also share the matching-quality, observed-flow IQR, simulated-flow IQR and manual
station filters in `analysis.counts.run_utils.filter_data`. CH observations use
the production analysis requirement of eight available months; calibration target
preparation retains its existing six-month requirement.

No routing or calibration is executed. The original count-stage artifacts and
network must remain available in the completed run's cache ancestry. Stations
whose matched footprints include links missing from `network_flows.parquet` are
excluded explicitly; missing passages are never filled with zero.
`counts/station_filter_audit.csv` records every reconstructed station, each
exclusion reason and its final selection. Reasons can overlap.

The retained cohort is selected from final flows and reused for initial/final
comparisons. GEH uses the production represented-direction normalization: daily
station totals divided by 24 and by the number of represented directions.
Reviewed multi-branch CH stations use their actual direction groups. These
station statistics have a different aggregation and cohort from the calibration's
link statistics. Filtering depends on predictions and therefore improves reported
fit by selection; it does not improve the calibrated network itself.

Set `analysis.mode_choice.filter_like_counts_run: false` to publish the original
unfiltered link diagnostics directly. They always remain accessible under
`counts/all_targets/` in the filtered report. Only positive-weight link targets
are included there; capacity-only links are excluded. They are the matched
calibration targets, potentially combining several sources, rather than independent
raw stations. The units and files described below refer to this unfiltered link
report.

For target `T` and prediction `M` recorded in vehicles/hour/lane:

```text
target_mean_hourly     = T * lanes
prediction_mean_hourly = M * lanes
GEH                   = sqrt(2 * (prediction - target)^2 / (prediction + target))
daily_vehicles        = mean_hourly * 24
```

Zero/zero GEH is zero. The primary GEH therefore compares **all-lane daily totals
divided by 24**, not measured hourly profiles or a peak hour. `geh_daily` is also
exported separately and must not be assessed with hourly GEH thresholds.

`comparison.png` shows initial and final scatter plots, GEH cumulative
distributions and fractions below 5, between 5 and 10, and at least 10.
`worst_links.png` retains the largest final discrepancies with their baseline
values. `convergence.png` shows weighted count error and the daily capacity proxy.
`statistics.json` and the HTML table include MAE, RMSE, signed bias, WMAPE,
positive-target MAPE, R², GEH classes and the calibration's reliability-weighted
relative error in its original per-lane units. Undefined metrics are exported as
null, not NaN. Detailed comparisons are exported as CSV and Parquet.

“Initial” means **after mixed mode-share calibration**, before the network phase.
“Final” means the best evaluated network state. The report preserves the stopping
and convergence status and identifies targets outside the fixed-route demand
envelope. These are calibration-fit diagnostics, not independent validation.
Traffic absent from the routed background is not inferred; preprocessing records
omitted unroutable background trips.

## Personal car ASCs

`analysis.mode_choice.agent_ascs` plots the additional car ASC estimated by network
calibration for each agent. These utility-unit adjustments apply to every car leg
in that agent's day and are added to the global and residence-canton constants.
They are not the total ASC, a probability or a cost in CHF.

The histogram retains Swiss-resident agents, including zero adjustments and both
tails. French-resident agents are excluded from all personal ASC statistics and plots. The cumulative curve uses up to 1,001 deterministic ordered points.
Residence-canton boxes show medians, quartiles and 5th–95th percentile whiskers.
`statistics.json` records exact summary statistics and fractions at the configured
ASC bounds; `cantons.csv` records the canton summaries. Statistics count each
agent once, without weighting by their number of trips. Missing personal ASC
exports produce an explanatory empty section rather than invented zero values.
