# Shared facility endpoints

Mode choice uses `synthesis.prepared.facilities` and
`matsim.scenario.network.final`. It does not run Java preparation, write a dummy
population or read MATSim facilities XML to obtain endpoint links.

`synthesis.prepared.facilities` preserves valid existing car-link assignments,
including directional border terminals. Missing or obsolete assignments are
matched to the final network using the cached runtime's `FacilityPlacement`
rule: nearest **link midpoint**, restricted to car links and excluding motorway,
trunk and ramp OSM classes. New matches exclude synthetic border terminals;
explicit terminal assignments remain valid. Facility coordinates do not move.

A SciPy cKDTree performs batched parallel queries using configured `threads`.
Coincident candidates are collapsed; equal distances resolve by lexical link ID.
The Java quadtree does not specify an equivalent tie order, so sharing the stored
assignments avoids inconsistencies at these ties. Inputs and network caches stay
read-only. Helper changes participate in Synpp validation.

When `route_population_once` is enabled, the monitored `mode_choice.data.facilities`
stage writes `facilities.parquet`, `freight.parquet` and `links.parquet` in its cache.
Passenger requests use their authoritative prepared facility IDs. Freight/LCV
endpoints follow Java's two-step placement: find a nearby facility using its
assigned link midpoint, then use that facility's coordinates and assigned link.
Commercial candidates additionally require truck access and exclude synthetic
terminals. This prevents selecting a nearby facility attached to a truck ban.
Facility IDs, coordinates and link IDs are persisted for both trip endpoints.

During MATSim preparation, generic Java placement may select different endpoints.
The existing restoration pass reapplies all shared facility-link assignments and,
when route reuse is enabled, the saved commercial facility IDs, coordinates and
link IDs. It only restores stored values; it performs no further matching,
crossing selection or demand corrections. This preserves itinerary endpoints
without a second facility preparation run inside mode choice.

When reuse is disabled, routing continues to snap trip coordinates directly to
permitted road links. The shared facility table still has complete link IDs for
other scenario consumers. Routing always uses the final network.
