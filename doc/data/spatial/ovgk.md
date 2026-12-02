# Public-transport quality from GTFS

`data.spatial.ovgk` computes A/B/C/D accessibility polygons from the scenario's
cleaned GTFS by default. The calculation uses the
[ARE methodology (2022)](https://www.are.admin.ch/dam/de/sd-web/AZsFQRE7tiOY/oev-gueteklassen-berechnungsmethodikare.pdf).
Official accessibility polygons are not an input to this calculation.

## Date and calendar

The calculation automatically selects a representative Monday–Friday from the
feed using `select_representative_day`. It counts boarding departures between
06:00 and 20:00, computes their 75th percentile over weekdays with service, and
chooses the real day closest to that percentile. Ties select the earliest date.
Weekdays without service and weekends are excluded. Holidays are treated through
the GTFS calendar exceptions; there is no separate holiday calendar.

Selection uses departures, not service-ID counts. It includes frequency-based
services, excludes terminating arrivals and prohibited boarding, and ignores
unsupported transport modes. Departure totals are aggregated once per service;
calendar ranges are accumulated with difference arrays and exceptions update
only their affected dates. It does not rescan stop times for each candidate day.

OVGK no longer takes its date from `gtfs_date` or `ovgk_reference_date`. It adapts
automatically when the cleaned GTFS changes. The selected date is recorded in
`metadata.json` along with the selection method. Other pipeline stages retain
their own use of `gtfs_date`. A nationally representative day can still have
unusual service in a particular region. It can select a holiday when that day
has the departure count closest to the 75th percentile. This automatic date rule differs
from ARE's fixed reference Wednesday; the station/category/distance rules remain
the ARE-style calculation.

Service selection respects weekday flags, inclusive `start_date`/`end_date`
limits, and additions/cancellations in `calendar_dates.txt`. Feeds containing
only exceptions are supported. IDs remain strings, including leading zeros.

## Stations and frequency

Platforms and boarding areas resolve to their root station. One catchment
centre uses that station's coordinates. If the parent record is absent, the
fallback is one centroid of its valid child coordinates, rather than a buffer
around each child. Independent stops retain their own locations.

Departures are counted between 06:00 inclusive and 20:00 exclusive. Terminating
arrivals and stops prohibiting pickup are excluded. Counts are corrected per
station and line for two directions, then summed separately for rail and
bus/tram/boat service. One-way and terminal departures are not halved. Missing
direction IDs use the ordered trip endpoints. Headway-based services in
`frequencies.txt` are counted within the same window; non-exact headways use
expected counts, while exact headways use scheduled counts.

A railway junction requires branching corridors, not merely several service
names. GTFS has no track geometry: an inferred station graph removes express
bypasses when an existing shorter-edge path is within 1.5 times the direct
length, then marks stations with at least three neighbours. This approximation
can differ from ARE's junction inventory, especially for parallel or curving
railways. It has no dependency on the official station layer.

The service interval is 840 minutes divided by direction-corrected departures.
The ARE mode/interval table includes exactly 60 minutes. Cable services receive
category V when active in the counting window. Continuous buffers at 300, 500,
750 and 1,000 metres are combined with priority A, B, C, D; there are no artificial
one-metre gaps between distance bands.

## Outputs and scenarios

The stage result remains an EPSG:2056 GeoDataFrame with `ovgk` and `geometry`.
Its cache directory contains `rings.gpkg`, station-level `stops.csv`, and
`metadata.json` recording the date and counting rules. `Bahnlinie_Anz` and
`TramBus_Anz` contain uncorrected departure counts; `departures_a/b` contain
counts after direction correction.

Changing the scenario timetable recomputes the representative day and accessibility.
Residual differences against a published ARE edition can reflect timetable
versions, merged/replaced operator feeds, station grouping and the inferred
railway topology. Official data may be used as a validation reference, but is
never substituted into the GTFS output. Survey-year choices remain a separate
correction.
