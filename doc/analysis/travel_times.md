# Travel-time comparisons

## Comparison trips within cities

`analysis.travel_times.trips.build_cities_trips` adds observations whose origin
and destination are network nodes inside the same municipality. The default
sample contains 20,000 trips: 5,000 each in Genève (6621), Lausanne (5586),
Zürich (261) and Bern (351). Municipal boundaries are used without buffering or
simplification. Existing regional trip samples remain in the comparison.

The stage is included by `analysis.travel_times.trips.car_trips`, so its rows
flow through the existing API and MATSim routing consumers with the other trips.
Identifiers use `cities_<municipality_id>_trip_<number>` to avoid collisions.
Running the generator alone does not call an external routing API.

Optional configuration:

```yaml
num_cities_trips: 20000
cities_municipality_ids: [6621, 5586, 261, 351]
cities_trip_distance_min_m: 2000
cities_trip_distance_max_m: 20000
```

The total is split evenly across the selected municipalities; any remainder is
assigned in list order. Distinct-node pairs are sampled with replacement within
the crow-fly distance bounds, using `random_seed` and the municipality ID.
Departure sampling follows the existing generators: 70% from 06:30–10:00 and
16:00–19:00, with the remaining 30% from 05:00–23:00. The all-day draw can also
fall within a peak period. If the network has insufficient eligible node pairs
inside a city, the stage raises an error instead of expanding its boundary.

## Spatial error diagnostics

`analysis.travel_times.run` requests `analysis.travel_times.diagnostics`. The new
stage reuses reference observations, simulated travel times, directed route IDs,
and detailed network geometries. It never routes again or calls a reference API.
The report is saved beside the existing figures as
`travel_times_<provider>/travel_time_diagnostics.html` under the simulation output.
All observations, route geometry and summaries are embedded as compressed data;
no assets folder or local server is required. Leaflet and background tiles need
internet access. Use a modern browser supporting `DecompressionStream`.

Origin/destination views aggregate pairs into 2 km cells. Colours can show median
signed error, median absolute error, median percentage error, or the balance of
positive and negative errors. Filters select departure hours (end exclusive),
Euclidean distance, included/excluded pairs, and minimum sample size. Cell clicks
list the largest discrepancies; selecting a trip displays its MATSim route,
endpoints, times, distances, and exclusion reasons. The hourly heatmap shows mean
signed errors for the twenty most-sampled cells; hover reveals sample sizes.

The network view counts distinct selected trips traversing each **directed** link.
Colour is `100 * (overestimated - underestimated) / all traversing trips`; line
width/opacity increase with sample size. All trip filters also apply here.
A compiled Numba kernel prepares exported link summaries, while typed-array loops
perform browser filtering. Only the busiest 15,000 qualifying links in the current
viewport are rendered; zooming reveals additional detail. Existing detailed curves
are simplified by 8 m for display. Route paths retain the current simulated IDs.

These associations do not identify the link responsible for a whole-route error.
The paired observations are not population-weighted traffic counts. Sparse cells,
cancelling errors and percentage errors on short trips need careful interpretation.
Pairs excluded from the main analysis remain inspectable separately: routed-distance
discrepancy >20%, access/egress >200 m, or time discrepancy >60 minutes. Previous
reference-selection filters still apply; missing/invalid times cannot be mapped.
The stage exports trip errors, included/excluded link summaries, and coverage counts
as CSV/JSON alongside the HTML. Code/template changes invalidate its Synpp cache.
