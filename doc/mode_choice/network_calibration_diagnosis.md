# Diagnosis of the 200-iteration network calibration

The completed run is `20261130_215330`, Slurm job 23160708, using the SUMO
configuration's cached population and itineraries. This investigation reads its
outputs; it does not alter population data, routes, calibration parameters or
upstream caches.

The subsequent shared-scenario refactor addresses the fixed-demand assembly
omission in code. It has been validated with small fixtures and dependency
graphs; no new routing or calibration job has run yet. The figures below still
describe the earlier completed run, not the effect of that fix.

## Why more iterations could not reach 85%

The run evaluated 6,515 positive-weight counted links. Its exported best state
passes mean-hour, all-lane GEH < 5 at 4,351 links (66.78%). The absolute optimistic
upper bound with the currently represented traffic and routes is 5,104 links
(78.34%). Therefore 85% is infeasible for this calibration input.

For each link, let L be fixed freight/LCV daily traffic, U the stored maximum
traffic when every eligible candidate car trip is selected, and T the target.
The closest independent link flow is clip(T, L, U). Compute GEH after dividing
these daily totals by 24. This ignores tour feasibility, mode-share constraints,
shared-person decisions, capacity penalties and ASC bounds, so it is an
optimistic bound, not a jointly achievable assignment.

| Classification | Links |
| --- | ---: |
| Already passing GEH < 5 | 4,351 |
| Failing, but within the independent GEH-feasible range | 753 |
| Unable to pass GEH < 5 within current traffic bounds | 1,411 |

Of the last group, 1,410 have insufficient maximum traffic and one has excessive
fixed background. An exact count target lies outside its range on 3,263 links;
that is a different, stricter test than GEH < 5 feasibility.

## Confirmed missing fixed-mode car demand

`mode_choice.tours.build` excludes complete tours containing border activities,
loop modes or remote walking. `mode_choice.run` preserves their original modes.
However, network calibration builds contributions from eligible tour batches
and fixed freight/LCV only. The optional extra background-flow file is empty.
Thus fixed car trips excluded from mode choice are absent from its counted flows.

An anti-join of source trips with the actual selected trip IDs found:

- 96,614 excluded trips with original mode `car`;
- 62,774 of those directly touch a border activity;
- 33,840 are other car legs excluded together with their tours;
- a further 4,727 original `car_loop` trips are also outside the selected batches.

Under this run's factor-four expansion, the 96,614 regular car legs represent
386,456 daily car trips. They are present in the source population, but omitted
from this calibration's flow accounting. Their spatial contribution cannot be
recovered from the current eligible-driver routes: fixed car itineraries must
be provided/routed separately. Loop routing needs its own mode interpretation.
The route parser also recorded 1,086 unroutable freight/LCV trips.

## What is known about routing and matching

Every target link ID exists in the routing network, and preprocessing validates
route link IDs. No global stale-ID mismatch or extra missing factor-four scaling
was found in the examined accounting. This does not validate physical station
placement, direction, lane conventions or each itinerary's quality.

The shortage is especially severe on motorways: 259 of 352 motorway targets
fail GEH < 5, and 173 cannot pass with current represented demand. For example:

| Link | Target veh/h, all lanes | Selected + fixed veh/h | Maximum represented veh/h |
| --- | ---: | ---: | ---: |
| 2330332 | 1,548.2 | 107.8 | 115.8 |
| 1724412 | 1,554.8 | 134.0 | 143.2 |
| 1985362 | 1,782.6 | 244.3 | 264.3 |
| stopMatch:1985363:1, Tunnel de Vernier | 1,587.1 | 265.8 | 284.8 |

These cases cannot be corrected by selecting more of the current eligible
candidates. Missing fixed border demand is a plausible substantial contributor;
its share of each deficit is not established without its routes. Fixed-route
assignment can also place OD demand on parallel roads and cannot respond to ASC
updates. A controlled corridor routing audit is needed to distinguish that from
missing demand and incorrect physical count matching.

## Optimizer limits and next order of work

Of 1,743,815 personal car ASC records, 697,259 (40.0%) reached +3 and 170,033
(9.8%) reached -3. The bounds are an additional explanation for the plateau;
raising them would not overcome a link's all-candidates traffic bound.
Among the 753 other failing links, 494 are underestimated and 259 overestimated.
Being independently feasible does not guarantee simultaneous feasibility with
cantonal targets and tour/vehicle continuity.

There is also an objective mismatch: the route-response solver uses weighted
log-flow residuals, whereas the stopping target and best-state ranking use GEH
coverage. Adding a GEH stopping rule did not make the update direction optimize
the fraction below GEH 5. This should be addressed after the missing background
is corrected, rather than treating additional iterations as the solution.

First include all fixed-mode regular car traffic in the router demand and
network background, preserving the same expansion and link-entry conventions.
Then recompute the feasibility bound and audit the worst motorway/border
corridors, including opposite directions and plausible parallel itineraries.
Only after traffic accounting and routing/count placement are checked should
ASC bounds and the fit objective be retuned. Further repetitions of the present
calibration cannot achieve 85%.

Local reproducible diagnostics are in `tests/_artifacts/network_diagnosis/`:
`summary.json`, `link_diagnosis.csv`, `excluded_trips.parquet`, `demand.log`, and
`enriched.parquet`. Tests/artifacts remain ignored according to repository policy.
