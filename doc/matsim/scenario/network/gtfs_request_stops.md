# GTFS request stops and timetable checks

The cleaning, conversion and mapping stages address different problems. Use the settings below
under the pipeline's `config` key. A setting left out uses its default.

## Converter version

The pipeline builds the pinned [pt2matsim revision](https://github.com/matsim-org/pt2matsim/commit/79c1c18b12389a3178c724d07eb2e80d6f4862e6)
from `dev/pt-integration` by default. It supports request-stop filtering, shared stop links,
free-flow retiming and artificial connector fallback speeds. SpeedyALT checks the final
turn into the destination link. After stop adjustments the mapper checks each complete
route for prohibited sequences, including turns that span a stop. It tries a legal detour
before using an artificial connector.

Leave `pt2matsim_path` unset to use the pinned build. For local development, set it
to a compatible shaded JAR. Synpp checks the
JAR contents so a rebuild at the same path invalidates cached conversion results.

```yaml
config:
  gtfs_collapse_connection_stops: true
  gtfs_ignore_on_demand_stops: false
  pt_retime_on_demand_routes: false
  pt_link_report: true
  protect_bus_corridors: true
  pt2matsim.preserveExplicitBusAccess: true
  # Speeds are in m/s. Set bus to 0 to disable its fallback.
  pt_artificial_link_fallback_speeds:
    bus: 8.333333333333334
```

## What reaches MATSim

- `data.gtfs.cleaned` folds virtual Connexion calls into a physical call before merging the feeds.
  A stop such as `308-445-42-CX` must have a Connexion name and exactly the coordinates of stop
  `308`. All occurrences must belong to a consecutive group with one physical call on the same
  trip at the same arrival and departure times. The physical row keeps its boarding and alighting
  fields. Timed transfer rules follow the physical stop. Ambiguous aliases remain in place.
  Set `gtfs_collapse_connection_stops` to false to retain the source representation.
- `matsim.scenario.network.convert_gtfs` keeps request stops by default. With
  `gtfs_ignore_on_demand_stops` enabled, pt2matsim removes entire calls with either pickup or
  drop-off type 2 or 3, or with either booking rule ID. Type 1 alone and missing information
  leave a call in place. Filtering applies per trip after service day selection. The cleaned GTFS
  remains available for other consumers. The converter skips trips left with fewer than two calls
  and warns when a line loses all service. A fully flexible line such as Proxim iTi 450 in the
  November 2026 merged feed can disappear entirely.
- `matsim.scenario.network.mapped` can apply an explicit fallback speed by schedule mode
  (`bus`, `tram`, `rail`, `subway`, `funicular`). Zero disables the fallback. It only raises speeds
  of artificial connectors without a usable positive travel time on any route. The value should
  reflect local conditions. The Swiss default is 30 km/h for buses. An explicit mapping
  replaces the default, and `null` disables all fallback speeds. A zero-second timetable
  gap can still produce a late arrival even with a realistic driving speed.

## Preserving bus roads

When `only_important_roads_outside_border` and `protect_bus_corridors` are enabled,
`matsim.scenario.network.bus_corridors` maps bus routes with at least one stop outside
the simulation region on the original converted network. The extra pass uses the mapper's
road geometry, stop splitting and turn restrictions. Synpp caches the directed road IDs.
Changing only the fallback speed does not repeat this pass. Set `protect_bus_corridors`
to `false` to skip it. A route entirely inside the region gets no extra protection from
this pass, even if the road between its stops briefly leaves the region.

The cleaner keeps scheduled roads that would disappear during minor-road pruning or
car connectivity cleaning for transit only. It requires existing bus access, preserves
the original travel direction and records the retained IDs in `cleaning_events.jsonl.gz`
with action `transit_only`. The total appears as `retained_transit_only_links` in
`statistics_of_cleaning_network.json`. These links do not open new car or truck routes.

To keep explicitly permitted bus directions in isolated local networks, leave
`pt2matsim.respectVehicleAccess` and `pt2matsim.preserveExplicitBusAccess` enabled.
The pinned converter supports both options. Older local builds without
`preserveExplicitBusAccess` log a warning and follow their original bus connectivity policy.

## Choosing the schedule for request stops

| Scenario | `gtfs_ignore_on_demand_stops` | `pt_retime_on_demand_routes` |
| --- | --- | --- |
| Keep the source timetable (default) | false | false |
| Keep all calls and rebuild affected routes at free flow | false | true |
| Exclude request calls | true | false |

The two options cannot both be enabled. Free-flow retiming requires GTFS. The converter tags
each route with at least one retained request call. After pt2matsim finalizes the network, the
mapper recalculates **all** stop offsets on that route, including regular calls. Regular variants
of the same line retain their original times. The first departure, scheduled dwell times, vehicle
assignments and stop order stay the same. Travel time is the sum of link length divided by free
speed between successive stop link ends, rounded up once per leg to whole seconds.

Use this scenario to model a bus visiting every listed stop, including every possible detour.
Booking behaviour, vehicle rotations and guaranteed connections are not recalculated. The
`pt2matsim:freeFlowRetimed` route attribute identifies changed schedules. This calculation uses
the pt2matsim network before optional downstream Swiss route corrections or speed calibration.

## Checking the service day

For a date-specific test, set `gtfs_date: "20260320"` in the test configuration. This selects
Friday, 20 March 2026. Check the actual service periods in the feed before choosing a day.
`dayWithMostServices` maximizes the number of active service IDs across the whole feed. It
can omit an operator even when its routes appear in the output as empty lines. Check actual
departures when comparing two scenarios.

## Checking the result

The `matsim.scenario.network.pt` cache directory contains three CSVs after optional route corrections.
Set `pt_link_report` to false to skip the extra network and schedule scan.

- `artificial_pt_links.csv` gives each suspect link traversal per route, including link length,
  free speed, stops, schedule gap, line, route and departure count. It flags connectors at or below
  1 m/s, missing or non-positive time and unmatched stop sequences. Free-flow vehicle hours use
  link length divided by speed, multiplied by departures and divided by 3,600. They exclude traffic,
  dwell and waiting. They do not measure simulated delay.
- `pt_schedule_conflicts.csv` includes pairs at distinct locations with a missing or non-positive
  travel time, as well as pairs that occupy one traversal even with a positive time. Each pair
  appears once per occurrence in a route variant. A shared traversal has a `shared_link_id`
  and zero intervening links. The `reason` and `free_flow_retimed` fields distinguish the cases.
  A vehicle returning to a link later on a loop can legitimately serve the same link twice.
- `slow_pt_connectors.csv` ranks connectors at or below 1 m/s by free-flow vehicle-hours.
  It omits stop facility links and self-loops. Counts cover all modes sharing each link and
  include every departure on every traversal. The four timing columns sum to `traversals`.
  `positive_time` and `missing_or_nonpositive_time` refer to schedules without free-flow
  retiming. `retimed` counts visits whose offsets were rebuilt. `unmatched` counts traversals
  that could not be assigned to a pair of stops.

A high hour count is a reason to inspect the source times and network coverage. A short connector
with positive scheduled time can be slow by design. For a connector used only on retimed routes,
check the original GTFS timing before drawing conclusions about the fallback speed.
