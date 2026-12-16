# Mode-share analysis and interactive spatial comparisons

`analysis.mode_shares.run` retains the existing static figures and also writes
`mode_shares/spatial_mode_shares.html` beneath the selected simulation output.
It replaces the separate municipality-arrivals analysis.

To compare the population's assigned modes before MATSim simulation, set
`analysis.mode_shares.from_eqasim: true` (default: `false`). The
`analysis.mode_shares.eqasim` stage reads the production prepared population and
household tables with population mode choice enabled. It returns the same summary
dictionary as `simulated`, plus normalized `trips` and a `source` identifier.
`ModeShareAnalyzer(source="eqasim")` shares the existing aggregation and plotting
code with the `matsim` and `microcensus` sources. This analysis requires no MATSim
simulation outputs.

Eqasim figures and the interactive report are written under
`output_path/output_id/mode_shares_eqasim/`, with eqasim labels. The same cohort,
airport, purpose and distance filters apply; each retained population trip has
weight one. Distances come from adjacent prepared activity coordinates in EPSG:2056.
The trip-distribution stage plots Euclidean distances for this source; it skips
simulated travel times and routed distances, which are not recorded in these
pre-simulation tables. With the option disabled, MATSim analysis retains its
existing input and output locations.

Both `analysis.mode_shares.simulated` and `analysis.mode_shares.target` return
`spatial_trips`, a dataframe produced by `ModeShareAnalyzer.spatial_trips()`.
This contains the **same filtered domestic-resident trips as the global
mode-share summaries**, with person/trip identifiers, mode, weight, origin,
destination and residential coordinates, and the analyzer’s recorded Euclidean
distance in kilometres (`distance_km`). Spatial export does not resample trips.
MATSim trips with `airport` as either origin or destination activity are removed
inside the analyzer, before computing any mode shares. Existing mode, distance,
person/subpopulation and destination-purpose filters remain in place.

The HTML supports:

- Drawing and editing a polygon or circle.
- Clicking a circle centre or entering latitude/longitude and a radius in metres.
- Municipality and Canton buttons beside the drawing controls, automatically
  displaying the corresponding clickable boundaries and selection dropdowns.
- Searching municipalities by name/BFS number and selecting any Swiss canton.
- Selecting arrivals, departures, either endpoint, both endpoints, or residents.
- Comparing weighted survey shares with unweighted simulated shares, plus raw
  trip counts and distinct people represented by those trips.
- Switching between mode shares and Euclidean distance summaries without
  changing the selected area or trip-direction filter.
- Weighted mean distances and percentile boxes for all trips pooled and each mode.
- Downloading the selected view’s statistics as CSV.

“Residents” selects trips whose **home** is inside, including trips outside the
area. This is still a trip-based mode share; non-travellers do not contribute.
“Either endpoint” counts a trip once. Shapes include their boundaries. Survey
shares repeat the respondent's existing `person_weight` for each retained trip;
MATSim trip weights are one. The simulation's sample counts are not expanded to
full-population totals. Municipality and canton selection use original boundary geometry.
Boundary-edge indexing keeps canton selection responsive without simplifying
the query geometry. Circles use great-circle distance; coordinates are stored at integer microdegree
precision (roughly 0.1 m). Missing locations cannot satisfy spatial conditions
but remain in unrestricted totals. Coverage is displayed in the HTML.

The report embeds compressed columnar trip arrays, municipality/canton boundaries, and
pinned Leaflet/Leaflet.draw assets. It opens directly from disk and computes
selections in a Web Worker. A modern browser with `DecompressionStream` is
required. Only swisstopo background tiles require internet; attribution and an
opacity control are included. The first report build downloads UI libraries;
later builds reuse copies in the report's `assets/` directory. Embedded
trip records make full national reports relatively large.

Run only these analysis stages, reusing upstream pipeline caches:

```bash
uv run --no-sync -m synpp config_dib_10.yml --run analysis.mode_shares.target --run analysis.mode_shares.simulated --run analysis.mode_shares.trip_distributions --run analysis.mode_shares.run --debug true
```

All four stages are requested explicitly so debug mode rebuilds the changed
analyzers as well as the final report. This does not rebuild the population or
run MATSim. Simulation selection follows `analysis.counts.simulation_path`, or
`output_path/output_id/simulation_directory` when that override is empty.

## Survey confidence intervals

Set `mode_shares.use_confidence_intervals: true` to have
`analysis.mode_shares.run` call `analysis.mode_shares.confidence_intervals` and
add thin black confidence bars to the survey targets in the global, canton,
distance, age, income, sex and purpose figures. Cantonal bars are horizontal;
other bars are vertical. French survey overall and distance figures receive the
same treatment. These intervals describe survey target uncertainty; no uncertainty
is assigned to the simulated point estimates. Distance-density histograms and
interactive spatial queries are separate outputs and do not use these intervals.

The stage reuses `ModeShareAnalyzer.get_observations()` to obtain exactly the
filtered trips used by the target, with respondent IDs, modes, weights and the
requested grouping variable. The shared `data.microcensus.bootstrap.compute_confidence_interval()`
computes weighted trip-share estimates and percentile bootstrap bounds; it is also
importable from the analysis interval stage as before.
The default options are:

```yaml
mode_shares.use_confidence_intervals: false
analysis.mode_shares.confidence_level: 0.95
analysis.mode_shares.bootstrap_samples: 1000
```

With the switch omitted or false, the run does not register or load the interval
stage, draw confidence bars, or export its interval CSVs. The independent cantonal
PT/car upper-bound calibration options below can still request bootstrap calculations. Existing
interval artifacts from earlier enabled runs are not deleted.

Resampling uses `random_seed`. A draw samples respondents with replacement,
keeping all of each sampled person's trips in the plotted group together and
retaining their original survey weights. Resampling occurs within each plotted
group, conditional on its contributing respondents. Cantonal groups use the
pooled observations and copy the identical bounds back to every member canton.
French targets use their own survey respondents, weights, distance bins and
Switzerland-involvement selection; they are never labelled as MZ observations.

These are **pointwise** intervals, not simultaneous bands or official MZ survey-
design confidence intervals: the procedure accounts for repeated trips within a
respondent but does not reconstruct the survey's full stratification or household
sampling design. Fewer than two contributing respondents produce undefined
bounds. An unobserved mode has a zero-width empirical bootstrap interval; this
does not demonstrate a zero population share. Empty French distance bins remain
undefined. Interval bars show the actual percentile endpoints even if a point
estimate falls outside them.

Numeric results and methodology are exported below
`<mode-share-figures>/confidence_intervals/`, one CSV per plotted dimension plus
French overall/distance CSVs when enabled. Each row records the point estimate,
lower/upper bounds, mode and group, unweighted mode/group trip counts, contributing
respondents and weighted totals. The dedicated stage also saves these files in
its own cache. It can be run independently without reading a simulation.

## Pooled cantonal survey targets

`data.microcensus.shares.CANTON_GROUPS` defines three groups using BFS canton IDs:
SG/AR/AI, GL/SZ, and OW/NW/UR. Edit this dictionary to change the groups;
a canton may appear in only one group. Cantons outside these groups retain their
own estimates.

The producer sums the original person-weighted trips within each group and
normalizes those sums by the group's total weighted trips. It then assigns that
same vector to each member canton in `cantonalModeShares.csv`. It does not average
cantonal percentages or change residence IDs, global shares, French targets or
individual survey trips. The analysis survey `canton` summary uses the same
helper. MATSim/eqasim canton summaries and interactive spatial selections remain
based on their actual trips. Thus a static cantonal survey target can differ
from the raw survey shares selected for that canton on the interactive map.

The target stage's validation hash includes the shared producer module, so a
group change invalidates its cached analysis summary. The production shares
stage also changes its module hash normally. Existing downstream calibration
consumers retain their per-canton CSV contract; no shared ASC is introduced.

A diagnostic run on 1 December 2026 used the config_dib_10 MZ 2015 inputs and
existing weekday/Swiss-internal trip filters. It compared the unpooled estimates
with the new targets using 2,000 respondent bootstrap resamples within each
canton (configured random seed). Each draw retains all of a respondent's trips
and their existing weights. Intervals are exploratory percentile 95% intervals,
without a multiple-comparison correction; they do not establish equivalence.

| Group | Respondents | Main observation before pooling |
| --- | ---: | --- |
| SG/AR/AI | 1,910 | SG/AR car shares 43.7%/45.8%; AI 61.8%, based on only 30 respondents. Pooling stabilizes a very uncertain AI estimate but equality is not established. |
| GL/SZ | 1,090 | Car 47.9%/50.5%, PT 9.9%/10.7%; cycling 10.4%/5.2%. Pooling is more plausible for car/PT than for all modes. |
| OW/NW/UR | 875 | PT 10.1%/9.4%/11.5%; car 49.5%/48.1%/40.6%. Broadly similar PT, with uncertain car differences involving Uri. |

Thurgau and Schaffhausen retain separate targets: their observed car shares
were 52.9%/39.0% and PT shares 8.0%/18.6%, so the initially proposed TG/SH
group was removed.

Diagnostic artifacts are stored under
`analysis_path/mode_shares_canton_pooling_20261201/`: original and pooled shares,
per-canton respondent/trip/effective-sample sizes, pairwise difference intervals,
a comparison figure, and freshly generated global/cantonal target CSVs. These
are diagnostic copies; upstream caches are not modified.

## Distance statistics

The distance panel uses the same selected trips as mode shares. Microcensus
means and quantiles use the existing `person_weight`; MATSim trips have weight
one. The all-modes row pools the trips directly, rather than averaging modal
means. Distances come from `ModeShareAnalyzer` (`crowfly_distance / 1000` for
the survey and MATSim’s `euclidean_distance / 1000`), not from rounded map
coordinates. They describe complete trip distances even when only one endpoint
is inside the selected area.

Boxes span P25–P75, lines show medians, whiskers span P10–P90, and diamonds show
means. Quantiles are the inverse weighted empirical CDF: the first observed
distance reaching the requested cumulative-weight fraction. They are not
interpolated quantiles or Tukey 1.5-IQR whiskers. Invalid/nonfinite or negative
distances are excluded from distance statistics only, with valid-trip counts
shown; they do not change the mode-share denominator. The distance CSV includes
means, P10/P25/median/P75/P90, minima, maxima and distance sample weights/counts.

The worker sorts valid distances once at initialisation and reuses that order
for spatial selections. Both views are calculated for the same selection, so
switching the panel does not rerun the spatial query. After updating this schema,
rebuild `analysis.mode_shares.target` and `analysis.mode_shares.simulated` together
with `analysis.mode_shares.run`; older cached trip tables lack `distance_km`.


## French residents

When `include_external_population` is true (the existing default), `target` and
`simulated` also return compact French mode-share summaries. `run` writes four
figures, two CSV tables and `analysis_sources.json` into
`<simulation directory>/mode_shares/french/`. When false, the French survey
is not loaded and these additional summaries and figures are not generated.
Existing files from earlier runs are left untouched.

The comparison covers all French residents' trips and, separately, trips with
origin **or** destination in Switzerland (including both directions and trips
entirely within Switzerland). Residence is identified by canton FR, not
citizenship. The simulation reuses the main analyzer's trip filters and tables.
The target is the same Annemasse/French Geneva-region survey used by
`data.microcensus.shares`; it does not cover the entire simulated French region.
Survey shares use `trip_weight` and crow-fly `DOIB` distance, with Swiss endpoints
identified from survey zone country labels. Simulation shares use equal trip
weights and Euclidean distance. Both use the same distance bins; empty bins
remain undefined. Survey curves are solid and simulation curves dashed.

## Using an upper confidence bound as a cantonal PT calibration target

`data.microcensus.shares` accepts a semicolon-separated list of English canton
names (case-insensitive):

```yaml
use_pt_shares_upper_bound_for_cantons: "geneva;vaud" # Default.
# use_pt_shares_upper_bound_for_cantons: "" # Disable the PT target adjustment.
```

For these cantons, the stage replaces the PT target with the upper endpoint of
its respondent-cluster bootstrap interval (default two-sided 95%, 1,000 draws,
using `random_seed`). The calculations use the same cleaned trips, original
person weights and canton pooling as the ordinary target. Selecting a member of
an existing pooled canton group adjusts all its members together.

Car-driver and bike targets stay at their existing published values. Walk and
car-passenger shares divide the remaining probability in proportion to their
original shares. Adjusted rows retain the precision needed to sum to one rather
than rounding the PT bound back to three decimals. National shares, unselected
cantons, French survey shares and the underlying observations are unchanged.
The stage exports `pt_upper_bound_adjustments.csv` alongside its target CSVs.
An unknown canton, undefined interval or PT bound that cannot be funded from
walk/car passengers raises an error instead of changing car or bike.

This is a deliberate calibration-target assumption, not a revised empirical
point estimate. It is independent of `mode_shares.use_confidence_intervals`, which
controls plotting. Both features use `analysis.mode_shares.confidence_level` and
`analysis.mode_shares.bootstrap_samples`. The upper endpoint defaults to the
97.5th percentile, not a one-sided 95% bound.


### Car-share upper bound for canton targets

`data.microcensus.shares` also supports
`use_car_shares_upper_bound_for_cantons: "thurgau"` (the default). Like the PT
option, it accepts semicolon-separated canton names; an empty string disables
that adjustment. It uses the existing respondent-cluster percentile bootstrap
with `analysis.mode_shares.confidence_level` (default 0.95),
`analysis.mode_shares.bootstrap_samples` (default 1000), and `random_seed`.
The target car share is replaced by its upper confidence bound; PT and bike stay
fixed, while walk and car passenger divide the remaining share in their original
proportions, ensuring an exact sum of one. Insufficient donor share raises an error.
PT adjustments run first if both options are enabled. Neither changes empirical
survey observations. The stage writes `car_upper_bound_adjustments.csv` alongside
its target CSVs. Both options must be empty to disable their bootstrap entirely.
Existing completed simulations and their exported calibration files are not
rewritten; the new targets apply on the next pipeline generation.
