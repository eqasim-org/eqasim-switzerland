# Prepared scenario tables and MATSim XML writers

The public preparation stages under `synthesis.prepared` expose cached,
inspectable dataframes. Cross-border Java corrections use internal interchange
files while retaining dataframes as their public results. Existing stage names remain the
serialization entry points and keep returning their original `.xml.gz` paths:

| Preparation stage | Writer stage | Result |
| --- | --- | --- |
| `synthesis.prepared.facilities` | `matsim.scenario.facilities` | `facilities.xml.gz` |
| `synthesis.prepared.households` | `matsim.scenario.households` | `households.xml.gz` |
| `synthesis.prepared.population` | `matsim.scenario.population` | `population.xml.gz` |
| `synthesis.prepared.vehicles` | `matsim.scenario.vehicles` | `vehicles.xml.gz` |

The public preparation results are simulator-independent dataframes. The shared
cross-border stage uses a bounded internal MATSim/Java adapter to retain the
established road corrections. The unused empty `ready` placeholders are replaced by `synthesis.prepared`. Writers read
only their prepared stage plus writer configuration (population compression).
All raw-data dependencies and scenario-population switches belong to preparation.
No full scenario build or simulation is required to test or inspect these stages.

## One complete scenario before mode choice

`synthesis.prepared.crossborder` applies the common road corrections to source
population, facility, household and vehicle tables. `population_base` exposes its
corrected population before mode choice. Source preparation normalizes domestic
plans, applies departure corrections, appends optional populations and injects
airport plans. Airport residents' ordinary plans are removed there. The shared
correction stage has no mode-choice dependency. See [cross-border preparation](crossborder.md)
for the final-network contract, correction order and equivalence checks.

`synthesis.prepared.trips` calls the reusable `get_all_trips(population)` helper
and returns a Polars view of every exported leg. It pairs prepared activities
and uses the same normalized optional demand tables as the population writer.
The view includes stable `trip_id`, MATSim `person_id`, `trip_index`, endpoint
coordinates, facility/link IDs, departure/arrival times, mode and vehicle identity.
Freight/LCV keep their existing prefixed request identifiers.


### Walking and cycling travel variables

Run `synthesis.prepared.modes_variables` for walking and cycling variables on
prepared trips. The stage writes `static_modes_routing/walk.csv.gz` and
`static_modes_routing/bike.csv.gz` in its Synpp cache and returns their paths
under the keys `walk` and `bike`. Python mode choice reads
`active_mode_variables.parquet` from the same stage cache.
Each file is a comma-separated UTF-8 CSV with one row per input trip and the
columns `person_id`, `trip_id`, `origin_facility_id`, `destination_facility_id`,
`distance_m`, and `travel_time_s`. The `trip_id` is the zero-based trip position
in each person's complete MATSim plan. Trips under 10 m of straight-line LV95 distance use
that distance and zero seconds for both modes. Longer trips are
routed up to and including the walking cutoff of 5 km and cycling cutoff of 7 km.
Above these straight-line cutoffs, the alternatives have finite slow travel
times: walking distance is crow-fly distance × 1.3, divided by 0.2 m/s for time;
cycling distance is crow-fly distance × 1.4, divided by 0.3 m/s for time.
Fixed road and public transport trips in the generated cross-border and
background-crossing populations receive the same slow estimates for both modes.
These are physical distances and durations, rather than exclusion sentinels.
Imported external residents are eligible for routing.
For an eligible trip without a route, the stage multiplies the straight-line
distance by the mode's configured detour factor and divides the estimated
distance by the configured speed to obtain travel time. The defaults are 1.3
and 1.3 m/s for walking, and 1.4 and 4.0 m/s for cycling. The stage reports
estimated trips separately from router successes and distance or population
exclusions.

`walk_routing` accepts `precomputed` (default), `mobis`, and `teleportation`.
`bike_routing` accepts `precomputed` (default), `network`, and `teleportation`.
The base MATSim config keeps the calibrated MOBIS parameters. Simulation
preparation copies the entire `static_modes_routing` folder when either mode
is precomputed. The cut and exported scenarios carry the same folder and
refer to it with paths relative to their configs. With precomputed cycling,
`route_bike` controls `swissCycling.precomputed.routed`. It defaults to `true`,
so bicycle links are prepared and bike trips receive network itineraries. The
bike leg retains the CSV distance and travel time for mode choice. Any walking
access and egress legs have their own values. Setting `route_bike: false` uses
the CSV values with teleported cycling.

With `include_external_population` enabled, the stage combines the full Swiss
and Rhône-Alpes OSM extracts. It uses `latest_osm_for_correction` for Switzerland
when available and selects Rhône-Alpes from `osm_file`. The merge connects the
extracts through shared OSM IDs and gives Swiss objects precedence on overlap.
With external population disabled, the stage uses the Swiss extract alone.
The graph can be reused when the trip sample changes. If you supply offline
terrain tiles, include coverage for Rhône-Alpes as well as Switzerland.

By default the stage uses a shared GraphHopper graph with two contraction hierarchies.
The graph import uses the prepared terrain tiles and the GraphHopper grade
models for both walking and cycling. A single JVM routes each distinct directed
pair for its eligible modes. The returned distance includes the straight-line
gaps from both original endpoints to their snapped positions. The stage adds
the time to cover those gaps at the configured walking or cycling speed.
Set `threads` for CPU parallelism and
`mode_choice_routing_batch_size` for the number of pairs per batch.
See [GraphHopper setup](../../mode_choice/routing/README.md#graphhopper-ch) for
the local JAR option and [terrain setup](../../mode_choice/routing/README.md#active-osm-routing)
for offline elevation inputs.

Set `active_modes_router` to `osrm` or `valhalla` to route the same trips with
another engine. OSRM builds one contraction hierarchy per mode with
`osrm-extract` and `osrm-contract`, then routes with the stock foot and bicycle
profiles, which omit slope. Valhalla uses the shared terrain tiles and its
native A* routing with pedestrian and bicycle costing. Both use `threads` for
parallel routing. See [OSM routing setup](../../mode_choice/routing/README.md#active-osm-routing)
for the optional Python bindings and OSRM Lua profiles.

Each trip has `population_kind`, `tour_index`, `mode_choice_eligible`, and
`mode_choice_exclusion`. Ordinary resident and imported external-population tours are selectable.
Generated cross-border agents, airport plans, freight/LCV and background crossing
agents are fixed. External residents use the `fr` residence key and its mode ASCs. A border/airport activity, loop mode or remote walk makes its complete
resident tour fixed, preserving vehicle continuity. Non-travellers produce no
trip rows. Classification happens after all scenario replacements and filtering.

`mode_choice.data.trips` selects eligible rows from this shared view. Model
features use its coordinates and departure times. The mixed road request also
includes fixed car/truck traffic from this view with weight one, and passenger
probes with weight zero. Fixed background traffic contributes to count calibration,
but cannot enter mode-share calibration's eligible-tour batches. External resident
choices do enter those batches and the eqasim share analysis.

The public `synthesis.prepared.population` stage reads the base and applies
eligible chosen modes to a copied activity table. It then replaces walking above
5 km and cycling above 7 km of straight-line distance with PT, whether mode
choice is enabled or disabled. The same rule covers optional demand tables.
The MATSim population writer consumes these corrected modes directly.
Optional populations remain
in that same bundle. It preserves the population writer's return contract;
`mode_choice.choices` exposes all selected agent/trip keys and modes, including
external residents. `mode_choice.run` preserves its domestic trip-table contract for existing
consumers such as `synthesis.output`. No `trips_raw`/`activities_raw` stages are
introduced. Upstream population tables remain unchanged.

## Return contracts

Frozen dataclasses in `synthesis/prepared/tables.py` name the returned
frames. The frames themselves are mutable pandas objects: consumers must treat
cached results as read-only. Producers copy frames before changing columns.
Shared population-field lists and the home-destination sentinel live in
`synthesis/prepared/schema.py`. MATSim attribute spellings stay in
`matsim/scenario/schema.py`; existing `population.HOME_DESTINATION_ID` imports
remain supported, and upstream stages import the generic sentinel directly.

- **Facilities:** `facilities`, with `facility_id`, `x`/`y`, permanent `link_id` and
  `activity_options` (tuple of purposes). Includes business sites, resident homes,
  optional cross-border homes/through endpoints, directional boundary source/sink
  facilities and imported external facilities. Boundary coordinates retain their
  one-metre right-side offset from the directed physical road.
  External facilities whose ID is a Swiss destination keep the Swiss definition;
  the others take the options of `data.external_population.facilities`, read from
  eqasim-france's `<prefix>facilities.csv` (older exports: the purposes performed
  there). Both pipelines write STATENT, SIRET and BPE IDs as plain numbers.
  Identical ID definitions are deduplicated; conflicting coordinates or activity
  definitions fail during preparation. IDs are compared in their serialized
  string representation.
- **Households:** `households` contains one globally sorted attribute row per
  household, including resolved income and the original car-count category; `members` contains
  sorted `household_id`/`person_id` pairs. Income-per-capita calculation and
  external/cross-border attribute conversion happen here, not in the writer. The
  bundle also records the upper car-count class; its plus notation is applied
  only by the MATSim household writer.
- **Population:** `persons`, `activities`, `vehicles`, and optional
  `freight_trips`/`freight_vehicles` and `lcv_trips`/`lcv_vehicles`. Optional frames
  are `None` when disabled. Residents have aligned departure/activity times,
  locations, following modes, subscription zones and residence flags. Existing
  removal of people with incomplete activity geometries is retained, including
  filtering their vehicles. Person/activity/owner order is resolved in preparation.
  Freight and LCV use a common named schema: `agent_id`, origin/destination
  coordinates, departure/arrival times, mode and day-end time. The existing
  one-hour freight trip assumption and 30-hour plan end are preserved.
- **Vehicles:** `types` holds physical type fields, optional velocity/flow
  efficiency and emission descriptor columns; `vehicles` holds vehicle IDs,
  type IDs, age and Euro emission class. XML attribute dictionaries are created
  by the MATSim writer, not stored in the prepared frames. Imported loop-mode aliases resolve to
  their base physical types. Undefined type references and duplicate IDs fail
  before XML writing.

Preparation implementation tokens include shared schema/contracts. Population
preparation also fingerprints the imported activity-time alignment helper.
Compression defaults remain on the population writer; preparation needs no
compression executable. Population export retains Python gzip and optional pigz.

## Serialization and intentional corrections

Household memberships and population activities/owned vehicles are streamed in
sorted order, rather than constructing complete XML trees in memory. Writers
perform XML formatting and escaping, not income computation, geometry joins or
population selection. Existing `PersonWriter` and preparation-helper imports are
kept where used by other modules.

Two existing writer issues are corrected during the split:

1. Facility purposes now follow flag **names**. The old positional mapping could
   turn leisure into other, shopping into leisure and other into shopping.
2. People with no owned vehicles receive an empty vehicle mapping. The old
   fallback passed a dataframe into a loop expecting vehicle records.

Global household ordering and ID checks also prevent duplicate XML definitions
from being silently emitted. These are validations of prepared data, not changes
to demand generation or matching behaviour.

## Validation

Local fixtures compare parsed XML against the original writers for domestic,
external and cross-border demand and freight/LCV. They check that preparation
writes no XML and that neither preparation nor serialization mutates upstream
frames. Separate tests cover named facility purposes, ID conflicts, undefined
vehicle types, and non-travellers without owned vehicles. Tests and before-change
snapshots remain in the ignored local `tests/` directory.

Inspect conditional dependency graphs with the working configuration before
running these stages. Do not replace `config_dib_10.yml` or launch a full MATSim
simulation to validate this export-only split.
