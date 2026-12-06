# Shared cross-border preparation

`synthesis.prepared.crossborder` is the single source of corrected population,
facilities, household and vehicle tables. The public `population_base`,
`facilities`, `households` and `vehicles` stages expose those results, and the
shared `trips` view derives its endpoints and times from the corrected population.
MATSim and SUMO therefore consume the same corrected synthetic demand. These
stages do not depend on population mode choice.

## Final network

All former final-network consumers depend on `matsim.scenario.network.final`.
Only that stage depends directly on the intermediate `network.pt` stage. It:

1. Uses `matsim.runtime.eqasim` to source-launch `FinalizeNetwork.java`, applying
   the configured JAR's `AdjustLinkLength` rules, exactly as preparation did.
2. Reads this core through `matsim.readers.read_network(..., context=context)`.
3. Validates the directed road core before introducing intentional source/sinks.
4. Creates all valid directional terminals from crossing links, independently of
   demand. Terminal IDs, coordinates, geometry, free speeds, capacities and lane
   storage use the existing `border_endpoints.make_terminal` implementation.
5. Returns the augmented network and matching geometry, retaining the PT schedule
   and transit vehicles. It also returns a terminal table and failure diagnostics.

The contract retains `source_network` (the unadjusted PT road network) for the
upstream survey assignment/projection algorithms that previously used it, and
`core_network` / `core_geometry` for directional matching and route repair.
Routing/export consumers use `network` and `geometry`, which include terminals.
No population-dependent stage is needed to build these network artifacts.

## Correction order and equivalence

The `crossborder.source_*` stages retain the former preparation implementations
and their table schemas. Raw background crossings read source households, which
avoids a dependency cycle through the corrected population.

The shared correction stage then:

1. Matches directional border facilities on the adjusted physical road core,
   preserving reviewed exits, detailed curves and selection-capacity rules.
2. Writes only border-related car plans and their facilities to an internal
   MATSim interchange. Java `RunPreparation` assigns interior facility links
   using the same placement algorithm as the old full-population preparation.
3. Runs the existing grouped-crossing repair logic and its turn-aware Java route
   queries through `matsim.runtime.eqasim`. The specialized query helper reports
   entry/exit counts and restriction validity, so it is retained instead of
   substituting a generic batch-router cost approximation.
4. Selects prebuilt terminals and applies the same endpoint/time patches to
   eligible foreign visitors and transit agents, preserving interior activities
   and nominal survey crossing times. Unsupported chains remain unchanged and
   receive diagnostic reasons.
5. When requested, routes the relevant car plans with Java
   `RunPopulationRouting` and uses the existing Gotthard inventory, integer
   balance and seeded donor-selection algorithms. It reserves the full
   population's numeric ID range, even though only the border subset is routed.
   Routes used for balancing are exported for import during final MATSim routing;
   clones retain donor paths, as in the former post-routing XML clone operation.
   These fixed-demand routes take precedence over later mode-choice route probes.
   Each exported route spans a pair of real activities, preserving access/egress
   walks and facility-less car interaction activities inside the itinerary.
   Trip indices count real activities, and planned departures retain their
   pre-routing precision.
6. Applies the resulting plan changes and whole-person additions/removals to
   shared tables. Household memberships, home facilities and both owned/export
   vehicle tables are updated together. Cloned home facilities use the new
   household ID and retain the donor's coordinates, activity options and link;
   donor attributes and vehicle types are retained.

The temporary XML is an adapter for the established Java algorithms, not the
public demand contract. The shared results retain facility IDs, directional link
IDs, precise terminal coordinates and fractional planned times. MATSim's generic
placement can overwrite link IDs and round times; its final preparation only
restores those stored fields via `crossborder.serialization.restore_population`.
Restored activities take their coordinates from the exported facilities XML,
so they exactly match its serialized precision, as required by MATSim validation.
The shared geometry and fractional planned times retain their original precision.
It does not choose crossings or balance demand again. The core network and
already-corrected tables remain read-only in their upstream caches.

SUMO uses corrected endpoint coordinates, including foreign activities whose
purpose remains `home`; it must not overwrite those locations with the original
household's foreign home coordinate. SUMO's independent OSM network conversion
still maps geographic demand/routing paths onto its own road IDs.

## Diagnostics and checks

The shared stage writes directional assignments, grouped-route audits, endpoint
outcomes and optional Gotthard gateway/person summaries. Preparation copies the
existing audit filenames beside the MATSim scenario for current analysis tools.
Gotthard endpoint diagnostics include added/removed agents consistently.

Focused regression checks compare unchanged source serializers against their
previous XML, terminal definitions against the old constructor, table cloning
against legacy XML cloning, and Gotthard selections/summaries against the old
whole-journey balancer. A small real-Java fixture compares the old and new
preparation paths, including reserialization of fractional terminal times and
route-query metrics. This is not a claim of a bit-for-bit national rerun: that
requires running the actual configured runtime and national inputs.
