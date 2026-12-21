# GTFS request stops and timetable checks

The cleaning, conversion and mapping stages address different problems. Use the settings below
under the pipeline's `config` key. A setting left out uses its default.

## Converter version

The pipeline builds the pinned [pt2matsim revision](https://github.com/matsim-org/pt2matsim/commit/f2a491d49cd376a42a0d86f8eabc609e7ca4163a)
from `dev/pt-integration` by default. It supports request-stop filtering, shared stop links,
free-flow retiming and artificial connector fallback speeds. Leave `pt2matsim_path` unset to
use this build. For local development, set it to a compatible shaded JAR. Synpp checks the
JAR contents so a rebuild at the same path invalidates cached conversion results.

```yaml
config:
  gtfs_collapse_connection_stops: true
  gtfs_ignore_on_demand_stops: false
  pt_retime_on_demand_routes: false
  pt_link_report: true
  # Optional example in m/s. Omit this setting to leave fallback speeds disabled.
  # pt_artificial_link_fallback_speeds:
  #   bus: 8.33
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
  reflect local conditions. The example of 8.33 m/s is illustrative.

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

## Checking the result

The `matsim.scenario.network.pt` cache directory contains two CSVs after optional route corrections.
Set `pt_link_report` to false to skip the extra network and schedule scan.

- `artificial_pt_links.csv` gives each suspect link traversal per route, including link length,
  free speed, stops, schedule gap, line, route and departure count. It flags connectors at or below
  1 m/s, missing or non-positive time and unmatched stop sequences. Free-flow vehicle hours use
  link length divided by speed, multiplied by departures and divided by 3,600. They exclude traffic,
  dwell and waiting. They do not measure simulated delay.
- `pt_schedule_conflicts.csv` flags distinct locations with missing or non-positive travel time
  over a mapped path. It includes straight-line distance in metres and the number of artificial
  links. A count of zero can still indicate an impossible timetable on real roads. Check request
  rules and the source stop sequence before assigning new times.
