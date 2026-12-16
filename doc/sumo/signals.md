# Demand-based traffic-signal estimation

`sumo.micro_scenario.signals` optionally estimates signal plans from the **routed,
regional, full-demand scenario**, after MAROUTER and cutting, before microscopic
or mesoscopic simulation. Existing programs remain the default:

```yaml
sumo_estimate_signals: false
```

Enable estimation for an experimental run with:

```yaml
sumo_estimate_signals: true
sumo_signal_coordinate: true  # Default when estimation is enabled.
```

A one-run CLI override is also available:

```bash
uv run -m synpp config_dib_sumo.yml --config:json sumo_estimate_signals true
```

Only the signal stage and downstream scenario/simulation caches change. The
upstream network, routes, macroscopic assignment and cut caches are read-only.
The normal export includes the generated additional file, so GUI replay uses
the same signal programs. A running pipeline must be restarted to use a newly
enabled stage.

## Calculation

The isolated SUMO Python reads the regional XML once. It aggregates turning
movements in representative one-hour departure windows, using vehicle classes
rather than arbitrary type IDs for passenger-car equivalents. Trucks, trailers,
buses and coaches count as 3.5, motorcycles/mopeds as 0.5, bicycles as 0.2,
and other classes, including delivery vehicles, as 1 (the SUMO tool convention).
There is no additional population scaling: assignment demand is already expanded.

SUMO's `tlsCycleAdaptation` lane-group calculation supplies the critical flows.
Webster's cycle estimate uses the sum of critical flow/saturation-flow ratios,
existing clearance durations and startup lost time. Green splits respect minimum
greens and the cycle bounds. Existing phase states and their order are retained;
yellow/all-red phases and other non-optimized phases retain their durations.
Pedestrian greens are never shortened below their original nominal duration.
Railway signals and other specialized controllers are left untouched. Signals
that cannot be estimated in any period keep their original programs without any
new schedule. Estimated programs are fixed-time with whole-second durations, so the two
simulation step lengths preserve coordinated cycle lengths. Programs with explicit phase transitions,
noncanonical connection indices (for example some partially cut intersections),
subsecond phase timings,
no sampled demand or infeasible timing bounds retain their original behavior.
The JSON report identifies these cases; they are not silently dropped.

Whole-edge network cuts use netconvert's native edge selection on the original
network, retaining signal programs and their lane-connection assignments before
timing optimization. This also preserves controllers shared by several junctions.
Rebuilding from plain turn definitions alone loses those assignments: SUMO exports
them separately in `.tll.xml`, alongside the programs. See
[SUMO's plain signal format](https://sumo.dlr.de/userdoc/Networks/PlainXML.html#traffic_light_program_definition).

By default, coordination uses successive signals on routes whose incoming and
intervening roads have SUMO priority >= 10. Check network priorities before changing
this threshold: their meaning depends on the OSM conversion. Connected corridor
components receive a common cycle, then SUMO's `tlsCoordinator` aligns offsets,
prioritizing road priority and routed vehicle volume per travel time. Travel times
for coordination use free-flow link times multiplied by the inverse speed factor.
Lower-priority roads are not used to connect coordination components. Signals
retaining their original programs are not coordinated.

Programs switch using synchronized SUMO WAUT/GSP at phase zero. SUMO can extend
the first green during the transition to recover the coordinated clock; subsequent
cycles use the fitted durations. The final period continues past midnight.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `sumo_estimate_signals` | `false` | Enable estimation |
| `sumo_signal_coordinate` | `true` | Coordinate major-road corridors |
| `sumo_signal_periods` | `[0, 25200, 36000, 57600, 68400]` | Program start times in seconds, starting at zero |
| `sumo_signal_min_green` | `10` | Minimum optimized green duration in seconds |
| `sumo_signal_min_cycle` | `40` | Minimum estimated cycle in seconds |
| `sumo_signal_max_cycle` | `120` | Maximum estimated cycle in seconds |
| `sumo_signal_saturation_headway` | `2.0` | Saturation headway in seconds |
| `sumo_signal_startup_lost_time` | `2.0` | Startup lost time per optimized green phase |
| `sumo_signal_corridor_min_priority` | `10` | Minimum corridor-edge priority |
| `sumo_signal_coordination_speed_factor` | `0.8` | Assumed speed / free-flow speed |

Each period estimates flows from its **first hour**; the plan remains active
until the next period. Thus the defaults use 00–01, 07–08, 10–11, 16–17 and
19–20 departure cohorts. This is a static hourly approximation, not measured
junction arrival flows or a spillback-aware optimization. Adjust sample periods
and headways for local conditions. Missing bus/pedestrian demand and an incorrect
junction model cannot be fixed by retiming alone. Compare queueing, delay,
throughput and teleports against the original-program baseline before adopting it.

## Reports and independent trials

The stage writes `signals.add.xml`, `signal_report.json`, `request.json` and
`estimation.log` in its cache. The report contains sample volumes, estimated and
coordinated signal counts, critical ratios, durations and reasons for keeping
original programs. Model results also retain this report in their scenario data.

An existing regional export can be used without rerunning the pipeline:

```bash
uv run python scripts/estimate_sumo_signals.py \
  --network /path/to/network.net.xml.gz \
  --routes /path/to/demand.rou.xml.gz \
  --runtime-home /path/to/isolated/site-packages/sumo \
  --runtime-python /path/to/isolated/bin/python \
  --output /path/to/signal_trial
```

The script uses the same implementation as the stage. It generates programs;
it does not run a full simulation or modify the source export. The programs can
be included as an additional file in a copy of the regional simulation config.

References: [SUMO signal tools](https://sumo.dlr.de/docs/Tools/tls.html),
[signal programs and switching](https://sumo.dlr.de/docs/Simulation/Traffic_Lights.html).
