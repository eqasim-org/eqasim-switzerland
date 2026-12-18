# OSM traffic signals in MATSim

With `add_traffic_lights` enabled, `data.osm.traffic_lights` extracts signal
nodes and the ordered node IDs of their highway ways from the same
`data.osm.clean` artifact used by pt2matsim. It keeps points on OSM ways with
at least one converted link that allows `car` or `bus`. The stage writes the signal
points in LV95 and a JSON lookup of way IDs to node sequences. The newer-OSM
correction in `data.osm.clean` updates selected way tags and turn restrictions.
It is skipped when its extract is already in `osm_file` (a single filename or
a list), since that source already supplies those tags and restrictions. Speed
corrections during conversion/merging still apply.
Signal node tags still come from the retained base extracts.

pt2matsim uses OSM node IDs for retained endpoints and records `osm:way:id` on
each converted link. It can collapse intermediate OSM nodes into the detailed
geometry. For each directed link, the matcher compares its endpoint order with
the original OSM way. This resolves `forward` and `backward` even on
`oneway=-1` ways. The matcher uses `traffic_signals:direction` first and falls
back to `direction`. Recognized bidirectional values apply to eligible approaches
on the signal's ways. Ambiguous directional matches and unsupported values
appear in the audit. [OSM point-feature direction](https://wiki.openstreetmap.org/wiki/Direction_of_point_features_on_ways)

An unqualified signal at a retained road junction applies to its incoming car
and bus links. When the converter collapses a signal node, the matcher confirms
the signal against its own directed way geometry within 5 m and follows the
approach to the first physical junction within 40 m downstream. A retained
signal at a simple one-in/one-out approach can also use that downstream
junction. Eqasim may clear flags whose destinations have only one incoming and
one outgoing link.

Road contraction preserves signal destinations. When PT stop matching splits a
link, the mapping stage removes copied signal flags from intermediate parts in
both network outputs. The last part retains the original link ID and destination.
Signal flags are kept only on links that allow cars or buses, including shared links.

The road conversion stage writes `traffic_light_matches.csv` in its cache. It
records the OSM node, direction and way IDs, the match method and distances,
the original converter link ID and the surviving road link ID. Unmatched signals
and links removed during road cleaning also appear in the file.
