# Travel-time comparison trips within cities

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
