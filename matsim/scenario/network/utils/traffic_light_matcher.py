"""Match OSM traffic signals to the motor-vehicle approaches they control."""
import csv
import json
import logging
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

import geopandas as gpd
import pandas as pd

from data.osm.traffic_lights import SIGNAL_ROAD_MODES
from matsim.scenario.network.utils.link_geometry import get_network_geometry

logger = logging.getLogger(__name__)

SIGNAL_ATTRIBUTE = "traffic_light"
MAX_LATERAL_DISTANCE = 5.0
MAX_DOWNSTREAM_DISTANCE = 40.0
DIRECTIONS = {"forward": {1}, "backward": {-1}, "both": {1, -1}, "forward;backward": {1, -1},
              "backward;forward": {1, -1}, "": {1, -1}}
AUDIT_FIELDS = (
    "node_id", "direction", "osm_way_ids", "status", "method", "lateral_distance_m",
    "downstream_distance_m", "matched_link_id", "matched_to_node", "converted_link_id",
)


class TrafficLightsMatcher:
    def __init__(self, network):
        self.network = network

    def run(self, signal_files):
        """Set flags before contraction and return the source match records."""
        signals = gpd.read_file(signal_files["signals"]).to_crs(2056)
        if signals.empty:
            return []
        ways = json.loads(Path(signal_files["ways"]).read_text(encoding="utf-8"))
        way_positions, signal_ways = index_signal_ways(ways, set(signals.node_id))
        network_nodes = set(self.network.nodes.node_id)
        self.retained_positions = {
            way: sorted(position for node in network_nodes.intersection(positions) for position in positions[node])
            for way, positions in way_positions.items()
        }

        network = self.network
        road_modes = {modes: SIGNAL_ROAD_MODES.intersection(modes.split(","))
                      for modes in network.links.modes.dropna().unique()}
        mask = network.links.modes.isin([modes for modes, allowed in road_modes.items() if allowed])
        # Use local row positions for fast lookups without duplicating link attribute dictionaries.
        self.roads = network.links.loc[mask, ["link_id", "from_node", "to_node", "length", "modes"]]
        self.source = self.roads.from_node.to_numpy()
        self.target = self.roads.to_node.to_numpy()
        self.length = self.roads.length.to_numpy()
        self.modes = self.roads.modes.map(road_modes).to_numpy()
        self.incoming = self.roads.groupby("to_node", sort=False).indices
        self.outgoing = self.roads.groupby("from_node", sort=False).indices

        # Before contraction each pt2matsim link represents exactly one OSM way.
        road_ways = self.network.links.loc[self.roads.index, "attributes"].map(
            lambda attrs: str(attrs.get("osm:way:id", ""))
        )
        links_by_way = defaultdict(list)
        for i, way_id in enumerate(road_ways):
            if way_id in way_positions:
                links_by_way[way_id].append(i)
        candidate_positions = sorted({i for positions in links_by_way.values() for i in positions})
        shapes = get_network_geometry(self.network, self.network.links.loc[self.roads.index[candidate_positions]])
        self.shapes = dict(zip(candidate_positions, shapes))
        self.links_by_way = links_by_way
        self.way_positions = way_positions

        records = []
        selected = set()
        for signal in signals.itertuples(index=False):
            direction = "" if pd.isna(signal.direction) else signal.direction.strip().lower()
            way_ids = signal_ways.get(signal.node_id, ())
            matches, status = self.match(signal.node_id, signal.geometry, direction, way_ids)
            base = dict(node_id=signal.node_id, direction=direction, osm_way_ids=";".join(way_ids))
            if not matches:
                records.append(dict(base, status=status))
                continue
            for i, (method, lateral, downstream) in sorted(matches.items()):
                selected.add(self.roads.index[i])
                records.append(dict(base, status="matched", method=method, lateral_distance_m=round(lateral, 3),
                                    downstream_distance_m=round(downstream, 3),
                                    matched_link_id=str(self.roads.link_id.iloc[i]), matched_to_node=self.target[i]))

        indices = sorted(selected)
        attrs = self.network.links.loc[indices, "attributes"]
        self.network.links.loc[indices, "attributes"] = attrs.map(lambda value: {**value, SIGNAL_ATTRIBUTE: True})
        logger.info("Matched %d OSM signal nodes to %d directed road links. Signal outcomes: %s",
                    len({row["node_id"] for row in records if row["status"] == "matched"}),
                    len(indices), dict(Counter(row["status"] for row in records if row["status"] != "matched")))
        return records

    def match(self, node, point, direction, way_ids):
        if direction not in DIRECTIONS:
            return {}, "unsupported_direction"
        if not way_ids:
            return {}, "no_highway_way"

        incoming = self.incoming.get(node, ())
        # At an explicitly mapped, undirected junction, all car and bus approaches share the signal.
        if not direction and len(self.neighbours(node)) >= 3:
            return {i: ("osm_node", 0.0, 0.0) for i in incoming}, "no_incoming_road"

        candidates = []
        ambiguous = False
        for way_id in way_ids:
            positions = self.way_positions[way_id]
            for i in self.links_by_way[way_id]:
                orientations = approach_orientations(
                    positions, self.retained_positions[way_id], self.source[i], self.target[i], node
                )
                if orientations and orientations <= DIRECTIONS[direction]:
                    candidates.append((i, way_id))
                elif orientations & DIRECTIONS[direction]:
                    ambiguous = True

        # Opposing or branching ways at one node can each claim the same directional
        # tag. A single approach may have parallel links.
        if direction in {"forward", "backward"} and len({way for _, way in candidates}) > 1:
            if len({self.source[i] for i, _ in candidates}) > 1:
                return {}, "ambiguous_direction"

        matches = {}
        had_exact_candidate = any(self.target[i] == node for i, _ in candidates)
        for i, _ in candidates:
            if self.target[i] == node:
                # Eqasim clears flags at one-in/one-out nodes. An approach signal
                # there can still control the next junction on the same path.
                continuation = []
                if len(incoming) == len(self.outgoing.get(node, ())) == 1:
                    continuation = list(self.downstream_approaches(i, 0.0))
                if continuation:
                    for link, distance in continuation:
                        matches[link] = ("osm_node_downstream", 0.0, distance)
                else:
                    matches[i] = ("osm_node_and_way", 0.0, 0.0)
                continue
            if had_exact_candidate:
                continue

            # pt2matsim may retain the signal only as a vertex inside a directed shape.
            shape = self.shapes[i]
            lateral = shape.distance(point)
            if lateral > MAX_LATERAL_DISTANCE:
                continue
            remaining = shape.length - shape.project(point)
            for link, distance in self.downstream_approaches(i, remaining):
                candidate = ("osm_way_geometry", lateral, distance)
                if link not in matches or (lateral, distance) < matches[link][1:]:
                    matches[link] = candidate
        if ambiguous and not matches:
            return {}, "ambiguous_direction"
        return matches, "no_nearby_controlled_approach" if candidates else "no_matching_directed_link"

    def neighbours(self, node):
        return ({self.source[i] for i in self.incoming.get(node, ())}
                | {self.target[i] for i in self.outgoing.get(node, ())}) - {node}

    def downstream_approaches(self, first, remaining):
        """Follow the matched direction to the first nearby physical junction."""
        queue = [(first, remaining, self.modes[first])]
        seen = set()
        while queue:
            i, distance, modes = queue.pop()
            if distance > MAX_DOWNSTREAM_DISTANCE or (i, modes) in seen:
                continue
            seen.add((i, modes))
            node = self.target[i]
            neighbours = self.neighbours(node)
            if len(neighbours) >= 3:
                yield i, distance
                continue
            if len(neighbours) != 2:
                continue
            for j in self.outgoing.get(node, ()):
                shared_modes = modes & self.modes[j]
                if self.target[j] in neighbours - {self.source[i]} and shared_modes:
                    queue.append((j, distance + self.length[j], shared_modes))


def index_signal_ways(ways, signal_ids):
    way_positions, signal_ways = {}, defaultdict(list)
    for way_id, refs in ways.items():
        positions = defaultdict(list)
        for i, ref in enumerate(refs):
            positions[str(ref)].append(i)
        way_positions[way_id] = positions
        for node in signal_ids.intersection(positions):
            signal_ways[node].append(way_id)
    return way_positions, signal_ways


def approach_orientations(positions, retained, source, target, signal):
    """Return possible OSM directions in which the link traverses the signal."""
    orientations = set()
    for start in positions.get(source, ()):
        for end in positions.get(target, ()):
            low, high = sorted((start, end))
            # The converter ends each segment at the next retained node on the way.
            # This rules out traversals across other segments when an ID repeats.
            next_position = bisect_right(retained, low)
            if next_position == len(retained) or retained[next_position] != high:
                continue
            for position in positions[signal]:
                if start < position <= end:
                    orientations.add(1)
                elif end <= position < start:
                    orientations.add(-1)
    return orientations


def write_match_audit(path, records, links):
    """Resolve the original approach IDs through network filtering and contraction."""
    selected = {row["matched_link_id"] for row in records if row["status"] == "matched"}
    converted = {}
    if selected:
        for link_id, attrs in links[["link_id", "attributes"]].itertuples(index=False, name=None):
            if attrs.get(SIGNAL_ATTRIBUTE) is not True:
                continue
            if str(link_id) in selected:
                converted[str(link_id)] = link_id
            for original in str(attrs.get("old_link_id", "")).split("_"):
                if original in selected:
                    converted[original] = link_id
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=AUDIT_FIELDS)
        writer.writeheader()
        for record in records:
            link = record.get("matched_link_id")
            if link is not None:
                record["converted_link_id"] = converted.get(link, "")
                if not record["converted_link_id"]:
                    record["status"] = "removed_during_network_cleaning"
            writer.writerow(record)
