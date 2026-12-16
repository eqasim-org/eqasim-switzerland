# TL and TPG comparisons

`analysis.pt.all_comparisons` groups the Lausanne/TL and Geneva/TPG stop and line
reports, plus the car/PT cross-border maps. Run the individual stages when only
one area or transport mode needs inspection. The line reports also compute direction
asymmetries and optional passenger profiles from simulation legs/trips/persons.
Missing optional demographic fields remain unknown in those profiles.

## Dashboard

Each operator gets one interactive page, `tl_dashboard.html` / `tpg_dashboard.html`,
in its comparison folder (`pt_comparison_tl`, `pt_comparison_tpg`). It
replaces the former stop maps, TPG line map, line comparison map and asymmetry map.
Boardings and alightings are always kept apart:

- **Overview**: boardings and alightings per hour over the perimeter, with the 95 %
  interval of the reference (the interactive version of
  `<prefix>_global_hourly_comparison_boardings_alightings.png`), daily totals, a
  sortable table of the lines, and the SBB / Lemanis tables.
  Every figure can be restricted to one line or to some modes.
- **Stops**: map of the stops coloured by MATSim / reference or by the
  boardings–alightings balance, for a period, an hour or one line. A stop shows its
  hourly boardings and alightings with the reference interval, the activities before
  and after the trips of the simulated passengers boarding and alighting there (all
  lines of the station together, from the transfers part: per hour of the boarding /
  alighting, stacked by activity, and their shares over the selected hours), and its
  lines with their directions. The directions come from the line comparison (the stop
  of the line with the same code, else the closest within 150 m), without interval.
  The *Train station* list (or a click on a square) selects an SBB station or a Léman
  Express stop (Lemanis 2022): its passengers per day against MATSim. SBB only gives
  boardings + alightings per working day, so only their sum is compared; MATSim's
  boardings and alightings are shown apart, per day and per hour.
- **Lines**: flows along each line in both directions (`line_comparison`).
- **Asymmetries**: direction, uphill / downhill and morning / evening asymmetries.
- **Transfers** (MATSim only, `analysis.pt.transfers`): the transfers of the simulated
  passengers between two consecutive public transport legs of a trip
  (`output_legs.csv.gz`), at the stations where they alight or board in the
  perimeter, on all the simulated lines. The walking time is the time between the
  arrival of the first line and the start of the next leg; the waiting time is the
  `wait_time` of the next leg. Within a station the walking time includes the minimum
  transfer time the router applies, so train-to-train transfers show a constant walk
  and often no wait. The tab filters by hours, line (alighting from or boarding) and
  modes. Its map shows every station of the perimeter, sized and coloured by the
  passengers transferring from or to it (grey: none), and the walks to another
  station; the panels list the line pairs, the mode pairs, the waiting and walking
  times and the public transport trips by number of transfers.

The TPG page compares MATSim with several years of counts: `analysis.pt.tpg_dashboard_years`
(default `[2024, 2025]`, with `analysis.pt.tpg_year`) are computed by the TPG stop and
line comparisons, each year in its own `pt_comparison_tpg/<year>` subfolder (tables and
figures) and its part of the dashboard in `pt_comparison_tpg`
(`tpg_dashboard_stops_<year>.json`, `tpg_dashboard_lines_<year>.json`), next to
`tpg_dashboard.html`, the transfers and the SBB and Lemanis comparisons, which do not
depend on the year of the counts. The page opens on the latest year; the *Counts*
selector of the header reloads the page with another year (the transfers, MATSim only,
are the same). Years without processed counts are left out with a warning. The 2016
and 2024 counts have their directions (`_H` / `_R`) in the main table; their stop
tables merge them into the line. The 2016 counts are those of the 2016 network: the
stop comparison holds, but the line tabs only match the lines whose name and route
have not changed since (the old tram names T1–T6, the letter and N lines do not).

The TL page has a *Trends* tab: the annual passengers of each TL line (and of the LEB line
R20) from 2017 to 2025 (`analysis.pt.tl_annual_counts_path`, default
`Lausanne_passenger_counts/tl data 2017-2025/tl_fréquentation 2017-2025.xlsx`, read by
`analysis.pt.TL_comparison.tl_annual`), with the year of the counts shaded. The file has no
stops, hours or directions, so it is not compared with MATSim; it shows how the year of the
counts stands among the others. Only the rows valid for their year are kept (R20 has several
versions in 2024 and 2025). 2022 is not comparable for the lines 1, 2, 4, 7 and 9, replaced by
the lines 84–88 of the "Réseau Grand Pont". Without the file the tab is left out.

Every chart has its legend, and PNG and SVG buttons: the saved image has the full title (stop, line,
direction, period) and the legend.

The stop comparison writes `<prefix>_dashboard_stops.json` and
`<prefix>_dashboard_transfers.json` (it needs `output_transitSchedule.xml.gz`), the line comparison
`<prefix>_dashboard_lines.json`. Each of them then rebuilds the page from the parts
present in the folder, so the page is complete once both stages have run; the header
shows when each part was written. With `analysis.pt.line_comparison_output_id`
pointing to another run, the two parts land in different folders and each page only
has its own tabs. `analysis.pt.dashboard.assemble(folder, prefix)` rebuilds a page
without running the stages.

## Which simulation

The comparisons read `<output_path>/<output_id>/<simulation_directory>`, unless
`analysis.simulation_run` is set:

- `latest`: the `simulation_output` of the latest finished `matsim.simulation.run` of the
  working directory (the newest `matsim.simulation.run__<hash>.p` with output events);
- a path: a `matsim.simulation.run__<hash>.cache` folder or a MATSim output folder.

The MATSim outputs are read compressed with gzip (`.gz`) or Zstandard (`.zst`, the
default of MATSim 2026). Without `pt_passenger_counts.csv` the passenger counts are
rebuilt from the events and the transit schedule.

The stages do not depend on `matsim.simulation.run`, so a change of its configuration
never runs the simulation again. Their `validate()` returns the run read and the time of
its events: synpp runs them again when a newer run finishes. Keep
`analysis.pt.all_comparisons` and `matsim.simulation.run` in separate launches, as the
stages listed in `run` always run again. The results are written into the
`simulation_output` of the run (new folders only). `analysis.pt.line_comparison_output_id`
still overrides the run of the line comparisons.

With `debug: true`, synpp only runs the stages listed in `run` and the stages depending on
them; every other input must already have a cache. List the count stages
(`tl_2024`, `mbc_2024`, `tpg_raw_stats_2024`, `tpg_raw_stats_2025`) together with
`analysis.pt.all_comparisons` the first time, then only `analysis.pt.all_comparisons`.

The default references are TL 2024 and TPG 2025. Existing processed count files
are reused: `analysis.pt.tl_rebuild_counts` and `analysis.pt.tpg_rebuild_counts`
default to `false`. Enable them explicitly to regenerate operator tables from
raw counts. TPG rebuilding covers `analysis.pt.tpg_year` and
`analysis.pt.tpg_dashboard_years`: `tpg_raw_stats_2016` (raw `data.txt`,
`analysis.pt.tpg_raw_counts_path_2016`, default `Geneva_passenger_counts/TPG/raw/2016/data.txt`;
same export as 2024, with the counts named `Nb Montées Arrêt [Brut]` /
`Nb Descentes Arrêt [Brut]`), `tpg_raw_stats_2024` (raw `data.txt`,
`analysis.pt.tpg_raw_counts_path_2024`) and `tpg_raw_stats_2025`
(`analysis.pt.tpg_raw_counts_path`). The rebuilt tables are written to the processed
folder of `data_path` and the stages are cached afterwards.

TL stop matching first restricts GTFS candidates to the Lausanne/LEB area
(latitude 46.45–46.71, longitude 6.50–6.75, including Bercher). It then tries
the Lausanne-qualified name, the supplied full name (including Renens naming
variants), and finally the name without its commune. Platforms are grouped
under the station code of `gtfs_utils.stop_code` (UIC numbers, SLOIDs), as in the
comparison. Multiple matching codes are accepted as one station only when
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
tabs with a warning; the stop comparison can still run. Rebuild the TPG counts
once to produce the companion `_by_direction.csv` file.

## Days of the counts

The simulation is an average working day. Every reference therefore averages all
the days from Monday to Friday of its year: Fridays, school holidays and the
public holidays that fall on a weekday included. Saturdays and Sundays are left
out. TL keeps its dates by weekday, whatever their timetable type; TPG keeps the
weekday school and public holidays (`WORKDAY_TYPES`); Lemanis 2024 averages all
months and weekdays, weighted by their number of days in 2024; Lemanis 2022 uses
its Monday–Friday table and SBB its working-day average (DWV/TMJO). The processed
TL and TPG tables must be rebuilt once (`analysis.pt.tl_rebuild_counts` /
`analysis.pt.tpg_rebuild_counts`) for these days to apply.

## Stop identifiers

All the comparisons identify a stop by its station code, `gtfs_utils.stop_code`:
the DiDok number of a Swiss SLOID (`ch:1:sloid:1120:0:3` → `8501120`) or of an
older numeric id, the UIC code of an SNCF id, else the id itself. The operator
tables keep these codes, so they stay valid when the GTFS changes its ids.

## MBC counts (Morges region)

`analysis.pt.TL_comparison.mbc_2024` adds the MBC lines (bus 701 to 736 and the
BAM train, `R56` in the GTFS) to the Lausanne comparisons. With
`analysis.pt.include_mbc: true` (default) both TL stages add them to the TL
counts, and their reference is called "TL + MBC". The raw files are the 2024
line diagrams in `analysis.pt.mbc_raw_counts_path`
(`Lausanne_passenger_counts/MBC/H24`); the 2025 ones (`H25`) are not used, so
that both operators count the same timetable year.

The diagrams give, per scheduled trip, the boardings and alightings at each stop
averaged over the year, not daily counts. The stage therefore:

- weights the weekday day types by their number of days (school term 190, school
  holidays 64, and the 10 public holidays on a weekday, which run the Sunday
  timetable; the BAM splits school weekdays into Monday–Thursday and Friday).
  A line without a sheet for a day type (706) has no trip on those days;
- puts each trip in the hour of its passage at each stop, from its departure
  time and the GTFS travel times of the line;
- estimates the day-to-day standard deviation from the TL counts
  (`var = a × mean^b`, fitted on the TL stops/hours), for the confidence
  intervals of the dashboard. Minimum, maximum and quantiles stay empty.

Stops are matched to GTFS stations by the DiDok numbers of the `Feuil1` sheets,
otherwise by name (the diagram names have lost their accents). The stage writes
`mbc2024_agg_workday.csv` (TL format), the line directions and the stop
crosswalk in its cache. The Stops tab only shows the stops inside
`analysis.pt.tl_perimeter`; the Lines tab shows the whole lines.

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
- `trip_distance_distribution.png`: normalized distance-bin shares for the same
  selected journeys, using person weights for microcensus. All distance-based
  diagnostics use bins 0–2, 2–5, 5–10, 10–20 and 20+ km; the final bin retains
  every journey of 20 km or more.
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
