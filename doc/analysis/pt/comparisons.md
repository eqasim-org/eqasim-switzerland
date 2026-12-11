# TL and TPG comparisons

`analysis.pt.all_comparisons` groups the Lausanne/TL and Geneva/TPG stop and line
reports, plus the car/PT cross-border maps. Run the individual stages when only
one area or transport mode needs inspection. The line reports also write direction
asymmetry maps and optional passenger profiles from simulation legs/trips/persons.
Missing optional demographic fields remain unknown in those profiles.

The default references are TL 2024 and TPG 2025. Existing processed count files
are reused: `analysis.pt.tl_rebuild_counts` and `analysis.pt.tpg_rebuild_counts`
default to `false`. Enable them explicitly to regenerate operator tables from
raw counts. TPG rebuilding uses `analysis.pt.tpg_year` (2024 or 2025).

TL stop matching first restricts GTFS candidates to the Lausanne/LEB area
(latitude 46.45–46.71, longitude 6.50–6.75, including Bercher). It then tries
the Lausanne-qualified name, the supplied full name (including Renens naming
variants), and finally the name without its commune. Swiss platform identifiers
are grouped under their seven-digit station code; other identifier namespaces
are preserved. Multiple matching codes are accepted as one station only when
all their mean positions are within 150 m. The code covering the most platforms
represents that station; the comparison then remaps by served line. Distinct
namesakes remain unresolved instead of being assigned arbitrarily.

The generated `_stop_crosswalk.csv` records `candidate_gtfs_codes` for auditing.
Ambiguous matches have no assigned `gtfs_code` and are excluded from the counts;
both ambiguous and unmatched entries appear in `_unmatched_stops.csv`. After
changing these matching rules, rebuild TL counts once before regenerating the
comparison, otherwise previously processed matches are reused.

TL and TPG station maps and hourly totals compare only station/line pairs with
positive daily simulated boardings or alightings after stop remapping and station
grouping.
Pairs with no recorded daily movements are omitted from both sides, rather than
plotted against a simulated zero. Zero hours within a retained pair remain in the
profiles. `tl_excluded_simulated_flow.csv` and `tpg_excluded_simulated_flow.csv`
audit the omitted operator stop/line pairs. TPG direction identity is also retained
when the observed data provides it. Line comparison profiles likewise restrict
both sources to matched stops
with recorded daily simulated movements. These profiles describe the retained
cohort, not total passenger demand across the entire operator network.

Without processed 2025 direction counts the aggregate stage omits the TPG line
map with a warning; the stop comparison can still run. Rebuild the TPG counts
once to produce the companion `_by_direction.csv` file.

The comparisons read routes/stops from `data.gtfs.cleaned/output` and supplement
them with simulated stops. Operator, line and direction identity is retained.
Outputs have `tl_` / `tpg_` prefixes and reside in the corresponding simulation
comparison folders. New simulation-table readers accept gzip or Zstandard using
the shared output resolver.

Counts are expanded by the configured population sampling fraction. Passenger
profile sample sizes remain unexpanded. The default `analysis.pt.night_hours: 5`
uses next-day departures for the overnight part of the simulated day; line-flow
profiles reconstructed from hourly boarding/alighting totals are approximations,
especially across hour boundaries. They should not be interpreted as exact
vehicle-level passenger trajectories.

Local validation covers processed-file selection, stop identifiers, direction
availability, sample scaling, compressed input, missing demographics and matching
configuration defaults. Full maps still need the user's simulation and operator
inputs; these files are not committed with the code.


## DIB four-panel diagnostics

The original comparison stages remain unchanged. The following optional stages
reuse their matching, active-stop filtering, day handling and population scaling:

```yaml
run:
  - analysis.pt.TPG_comparison.dib_comparison_passenger_counts_geneva
  - analysis.pt.TL_comparison.dib_comparison_passenger_counts_lausanne
```

They write separate `dib_pt_comparison_tpg_<year>/` and
`dib_pt_comparison_tl_2024/` directories inside the selected simulation output.
Each stage also requests its corresponding `dib_comparison_microcensus_*` stage,
so running either count comparison generates its microcensus routing diagnostics
in the same directory. Both comparisons honor `analysis.pt.dib_simulation_path`.
`analysis.run` includes both DIB count comparisons and their microcensus
dependencies alongside the original operator comparisons. Regional exports with
no comparable observations report the unavailable comparison instead of treating
missing observations as zero passenger demand.
Set `analysis.pt.include_lausanne: false` for Geneva regional analyses: this
omits both the original TL comparison and its DIB stages. The default is `true`,
so national analyses include TPG and TL. TPG and its DIB stages always remain
enabled.
Each `<operator>_global_hourly_comparison.png` has a 2×2 layout: total movements,
boardings, alightings, and daily totals by transport mode. The hourly panels show
reference/MATSim daily totals and `100 * MATSim / reference`; 100% is agreement.
Zero reference totals produce an undefined ratio rather than an artificial
percentage. The reference band reproduces the existing mean ± 1.96 SD calculation,
with the lower bound clipped to zero; it is labelled as a reference spread.

SBB contributes only to the daily mode bars when `analysis.pt.include_sbb` is
true. SBB stations must be inside the same perimeter and served by a scheduled
rail route. Simulation totals include rail lines only, excluding buses, trams
and metro at the same hub. Overlapping local-rail observations are replaced on
both sides of the bar comparison to avoid double counting. Scheduled stations
with zero passengers remain valid zeros; unmatched stations are excluded.
Source years and the number of matched/replaced stations appear below the figure.
No hourly SBB distribution is invented. Operator hourly curves therefore keep
exactly their original cohort even when the rail bar adds a wider station cohort.

The figure is accompanied by hourly CSVs, `daily_totals.csv`, `mode_totals.csv`,
`sbb_station_counts.csv` and `methods.json`. These are passenger movements, not
unique travellers: transfers can produce multiple boardings/alightings. Shared
helper code and external input identities are included in stage validation.

## DIB microcensus routing diagnostics

Two additional stages compare journey structure rather than station passenger totals:

```yaml
run:
  - analysis.pt.TPG_comparison.dib_comparison_microcensus_geneva
  - analysis.pt.TL_comparison.dib_comparison_microcensus_lausanne
```

Both reuse `analysis.pt.dib_routing_inputs`, which reads processed
`data.microcensus.trips` and `data.microcensus.persons`, and the MATSim trip/leg
CSV exports. Survey stages from `microcensus/etappen.csv` supply the boarding
mode detail absent from the processed trip table. These are aligned by person
and journey times: diary cleaning renumbers trips, so raw trip numbers are not
valid join keys. Unaligned stages and journeys without vehicle boardings are
audited. The stages do not modify survey data or existing PT comparisons.

The comparable cohort contains Swiss **residents** aged 6+, main-mode PT trips
with positive straight-line distance, and the configured survey day type.
Simulation residence/age comes from output persons, falling back to the parent
scenario's population XML; external/background subpopulations are excluded.
The actual simulated trip and leg files must belong to the same iteration.
The shared compression resolvers support plain, gzip and Zstandard exports.
`analysis.pt.dib_simulation_path` optionally selects a different simulation
directory; otherwise the existing output settings apply.

Each regional destination polygon is the convex hull of **all** geocoded
positive-count stops in its selected processed operator counts, buffered by
`analysis.pt.dib_destination_buffer_m` (default 500 metres). It does not depend
on simulated station flow, successful matching or active-stop filters. Origins
are unrestricted. The same EPSG:2056 polygon filters both journey sources.
For counted TPG stops absent from the current GTFS, the supplied operator stop
coordinates are used when available.
Exported GeoJSONs show the area and source stops; missing geocodes are reported.
This simple envelope deliberately also covers gaps between stops.

Outputs share `dib_pt_comparison_tpg_<year>/` or `dib_pt_comparison_tl_2024/`
with the DIB count comparison in the selected simulation directory:

- `routing_diagnostics.png`: nine panels showing transfers, average boardings
  per PT trip, mode-use shares, transfers/bus/rail/tram-metro boardings and total
  journey time by distance, and the underlying distance mix.
- `destination_area_and_samples.png`: the polygon, counted stops and unweighted
  trip/respondent support by distance. These are sample sizes, not population totals.
- `report.html`: figures, aggregate metrics with lower/upper 95% microcensus
  bootstrap bounds, a distance-standardized comparison, interpretation guidance
  and links to the detailed exports.
- `routing_statistics.csv`, `sample_support.csv`,
  `distance_standardized_metrics.csv`, `selected_journeys.parquet`, and
  `routing_methods.json`: estimates, exact cohorts and processing/method audits.
  The count comparison keeps its separate `methods.json` audit.

A transfer is a PT vehicle boarding after the first; walking is not a boarding.
Repeated bus boardings are counted separately, while a mode-use share counts a
trip once. MATSim submodes come from the simulated transit line **and route**.
The survey follows the existing codes (9 rail, 10/11 bus, 12 tram); simulation
metro/subway are grouped with tram and other PT stays visible. MZ does not
identify metro separately, so Lausanne's modal split requires particular care.

Survey statistics use fixed person weights and pointwise 95% percentile
intervals from respondent-cluster resampling, preserving all selected trips of
each respondent. `analysis.pt.dib_bootstrap_samples` defaults to 1,000; the RNG
uses `random_seed`. These intervals do not reconstruct the complete survey
sampling design. No confidence interval is claimed for the simulated sample.
Survey curves omit distance bins with fewer than
`analysis.pt.dib_min_survey_persons` respondents (default 10), and empty bins
remain gaps. All estimates and sample sizes remain available in the CSV files.

The standardized comparison uses the same survey distance-bin weights for
both sources, over bins with adequate survey support and simulated trips, and
reports the survey-weight coverage of those bins. This controls coarse distance
composition only. These are independent trip samples, not matched OD/time
routes; differences can reflect demand, purpose, service and the survey/scenario
years as well as routing. Diagnostic suggestions therefore guide investigation
rather than uniquely identifying calibrated parameter changes.
