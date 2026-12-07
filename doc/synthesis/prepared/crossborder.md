# Shared cross-border preparation

`synthesis.prepared.crossborder` owns the corrected population, facilities,
households and vehicles. The public prepared stages expose this same bundle;
`trips` derives its activity endpoints and times from it. MATSim and SUMO consume
these corrections before any simulator-specific export or mode choice.

## Network and permanent facility links

`matsim.scenario.network.final` applies the configured eqasim runtime's
`AdjustLinkLength` once and returns the physical network with its matching
geometry, schedule and transit vehicles. It adds no nodes or links. Its
`source_network` retains the pre-adjustment network for the upstream survey
projection algorithms; routing and facility placement use `network`.

The shared correction stage reads the final network with
`matsim.readers.read_network(..., context=context)`. Directional border matching
preserves reviewed exits, detailed road curves and selection-capacity rules.
Ordinary facilities receive the nearest eligible car-link midpoint, excluding
motorways, trunks and ramps. Explicit assignments are retained; absent or
forbidden explicitly assigned links fail instead of silently resnapping.
Midpoint ties resolve deterministically by lexical link ID.

Freight and LCV endpoints are assigned once to ordinary facilities with truck
access, using their assigned link midpoints and then their facility coordinates.
Boundary source/sink facilities are excluded from ordinary commercial matching.
These facility IDs and links remain in the shared commercial demand tables.

## Correction order

1. Assign directional border links and complete ordinary facility assignments.
2. Serialize only border-related car plans and their assigned facilities for the
   existing Java route-query algorithms. There is no Java placement round trip.
3. Repair crossings within their surveyed groups using turn-aware Java routing.
   Survey weights, people and Swiss destinations remain fixed.
4. Replace foreign approaches with separate source and sink facilities on the
   real foreign approach and continuation links adjacent to the reviewed crossings.
   Selection follows directed topology, car turn restrictions and road alignment.
   Facilities lie one metre to the
   right of the directed detailed link geometry at its midpoint. Their explicit
   link IDs determine direction even when the two road geometries overlap.
   Their activity purposes remain unchanged. Interior activities and survey
   entry/exit times remain fixed; access times use the chosen real links. The counted
   crossing stays inside the route, preserving normal link-entry events. A missing
   legal exterior approach requires extending the physical network, not a nearest
   link in the opposite direction.
   Unsupported activity chains keep their original treatment with a diagnostic.
5. If configured, route the border subset with Java `RunPopulationRouting` and
   balance whole Gotthard journeys with the existing integer controls and seeded
   donor selection. Export donor routes for final routing, preserving staged
   itineraries and original trip indices. Fixed correction routes take precedence
   over later mode-choice probes.
6. Apply corrections and additions/removals to the shared tables together.
   Cloned households receive matching home facilities and vehicles, preserving
   donor assignments. All prepared activities expose their facility's link.

MATSim writers emit facility `linkId` and activity `link` attributes directly.
Activities use their facility's exact serialized coordinates. Preparation copies
these inputs, adds local pricing/configuration, routes and validates them. It
neither rematches facilities nor restores assignments afterward. Java preparation
also preserves existing valid assignments for independent callers and reports
contradictory activity/facility links. During Java demand calibration, boundary
facilities are fixed anchors and cannot be sampled as ordinary relocation sites.
Regional cutting retains existing valid facilities; newly clipped activities get
new facilities on the links selected by clipping.

The physical network keeps MATSim's normal connectivity checks. There is no
terminal-specific switch disabling them. Upstream caches remain read-only.
SUMO maps the common demand onto its own road IDs and retains corrected foreign
activity coordinates instead of substituting the household's original home.

## Diagnostics and validation

The shared stage writes `directional_assignments.parquet`, grouped-route audits,
`border_endpoints_persons.csv`, `border_endpoints_facilities.csv`, and optional
Gotthard gateway/person summaries. MATSim preparation copies these audits.
Endpoint records distinguish surveyed `entry_link`/`exit_link` from physical
`source_link`/`sink_link` and retain the source/sink facility IDs.

Focused checks cover direction and right-side placement, persistence through
Python XML and real Java preparation/routing, truck access, cloned household and
vehicle consistency, and the unchanged Gotthard integer controls. These fixtures
do not substitute for a national simulation of admission queues on real roads.
