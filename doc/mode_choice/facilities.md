# Shared facility endpoints

`synthesis.prepared.facilities` exposes permanent facility IDs, coordinates,
activity options and `link_id` from the corrected prepared-demand bundle. Missing
ordinary assignments use the nearest eligible car-link midpoint; motorways,
trunks and ramps are excluded. Existing assignments are retained and validated.
Directional border facilities use legal exterior approaches/continuations of
reviewed inbound/outbound crossings and lie one
metre to their right, following the detailed directed geometry.

Freight/LCV endpoints are matched in the shared preparation bundle to ordinary
truck-compatible facilities. They retain the resulting facility IDs and links in
all demand views, regardless of mode-choice activation. Source/sink facilities
cannot be selected as ordinary freight endpoints.

The monitored `mode_choice.data.facilities` stage writes `facilities.parquet` and
`links.parquet`. It does no matching. Passenger and commercial requests join the
same shared facility table. Java, native and Pandana road routing use explicit
link endpoints; forbidden alternatives never resnap to a different direction.
Historical travel-time calibration observations have no synthetic facility, so
only those observations are geocoded before becoming explicit link requests.

MATSim XML contains `linkId` on each facility and `link` on its activities, with
identical coordinates. Java preparation keeps assigned links and freight facility
identities, fills only missing assignments, and rejects conflicting references.
Python preparation copies the assigned inputs directly and performs no restoration.
Available Java/native itineraries are reused during final population routing;
backends without MATSim itineraries leave that routing to Java.

Facility matching uses a SciPy cKDTree with configured threads and deterministic
lexical-ID ties. Inputs and network caches remain read-only, and helper changes
participate in cache validation. See [cross-border preparation](../synthesis/prepared/crossborder.md).
