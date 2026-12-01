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
