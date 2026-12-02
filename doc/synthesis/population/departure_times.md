# PT-based departure-time selection

`synthesis.population.departure_times.trips_departures` scores routed departure
alternatives with the routing-dependent terms of the current DMC PT utility:

- Powered in-vehicle and access/egress times, using the fitted coefficients and exponents.
- Linear transfer waiting/walking time, plus initial waiting time for departure selection.
- The current nonlinear transfer-count penalty, including its Euclidean-distance modulation.

Coefficients and exponents come from `calibration.dmc.default`, loaded through
the canonical `dmc.parameters.Parameters` class. Departure selection does not
depend on `dmc.parameter_files`, DMC estimation or supplied fitted parameters.
The default calibration includes its own fixed settings. Updating the bundled
calibration refreshes departure scoring
while completed PT routes remain reusable.

These terms are evaluated by `dmc.models.utility.pt_routing_utility`, also used
by the full mode-choice model. ASCs, person attributes, origin/destination
quality and other fixed location terms are omitted from departure selection.
The existing seeded Gumbel noise remains aligned by alternative identifier.

The transfer penalty uses the fixed Euclidean OD distance, not the routed
in-vehicle distance. Distances are attached from routing-request coordinates
by identifier after routes are loaded. The old `pt.lineSwitchExponent` is no
longer read, and waiting time uses the current linear formulation.

Completed routing remains in `<working_directory>/departure_time_routing/`.
Updating the scoring equation invalidates departure choices through stage
validation but does not change the routing-cache key. Matching requests,
network, timetable, router and routing configuration can reuse existing routes.
