"""Exact whole-tour logit choice in bounded-length computational segments.

Forward messages carry weights for BOTH vehicle locations across split points.
Backward draws are conditioned on returning both vehicles to the tour origin.
A split therefore neither strands a vehicle nor creates one at a work activity.
Passenger history starts empty for each tour and persists across its splits.
"""
from collections import OrderedDict
from dataclasses import dataclass
import numpy as np
from mode_choice.defaults import MODES, SAMPLING_METHOD, SAMPLING_METHODS, MAX_TRIPS_PER_SEGMENT, RANDOM_CACHE_MAX_VALUES, SAMPLING_GROUP_SIZE, SAMPLING_BACKENDS, SAMPLING_BACKEND, RANDOM_STRATEGY
from mode_choice.selection.cache import TopologyCache, nonnegative_integer
from mode_choice.selection.methods import select
from mode_choice.selection.random import RandomBudget, CircularRandom
from mode_choice.tours.split import split_tour


def canonical_locations(origins, destinations):
    """Same visit pattern gets the same cache key, regardless of coordinates."""
    origins, destinations = np.asarray(origins), np.asarray(destinations)
    if origins.shape != destinations.shape or origins.ndim != 2 or origins.shape[1] != 2:
        raise ValueError("Expected matching origin/destination coordinate pairs")
    if not np.isfinite(origins).all() or not np.isfinite(destinations).all():
        raise ValueError("Tour coordinates must be finite")
    if len(origins) > 1 and not np.array_equal(origins[1:], destinations[:-1]):
        raise ValueError("A tour contains disconnected activity locations")
    identifiers = {}
    def encode(point):
        key = tuple(point)
        return identifiers.setdefault(key, len(identifiers))
    origin_ids, destination_ids = [], []
    for origin, destination in zip(origins, destinations):
        origin_ids.append(encode(origin))
        destination_ids.append(encode(destination))
    return tuple(origin_ids), tuple(destination_ids)


def forward(graph, values, initial_weights, keep_layers=False, passenger_history=(0., 0.)):
    weights = initial_weights
    history = []
    for row, layer in zip(values, graph.layers):
        if keep_layers:
            history.append(weights)
        edge_weights = weights[layer.sources] + row[layer.modes]
        if layer.history is not None:
            edge_weights += layer.history @ passenger_history
        weights = np.logaddexp.reduceat(edge_weights, layer.offsets[:-1])
    return weights, history


@dataclass(frozen=True, slots=True)
class SegmentPlan:
    start: int
    end: int
    key: tuple


@dataclass(frozen=True, slots=True)
class TourPlan:
    segments: tuple
    final_target: int
    num_trips: int
    gumbel_values: int
    final_targets: tuple = ()
    passenger_history: tuple = (0., 0.)


class TourSampler:
    def __init__(self, method=SAMPLING_METHOD, max_trips=MAX_TRIPS_PER_SEGMENT, cache=None,
                 random_cache_max_values=RANDOM_CACHE_MAX_VALUES, group_size=SAMPLING_GROUP_SIZE, backend=SAMPLING_BACKEND, random_strategy=RANDOM_STRATEGY):
        if method not in SAMPLING_METHODS:
            raise ValueError(f"Sampling method must be one of {SAMPLING_METHODS}")
        split_tour(0, max_trips=max_trips)
        self.method, self.max_trips = method, max_trips
        self.group_size = nonnegative_integer(group_size, 'mode_choice_sampling_group_size')
        if not self.group_size:
            raise ValueError('mode_choice_sampling_group_size must be positive')
        if backend not in SAMPLING_BACKENDS:
            raise ValueError(f'mode_choice_sampling_backend must be one of {SAMPLING_BACKENDS}')
        self.compiled = None
        if backend == 'jax':
            from mode_choice.selection.jax import CompiledSampler
            self.compiled = CompiledSampler()
        self.cache = cache if cache is not None else TopologyCache()
        if random_strategy not in ("independent", "circular"):
            raise ValueError("mode_choice_random_strategy must be independent or circular")
        self.random_budget = RandomBudget(random_cache_max_values)
        self.random_pool = (CircularRandom(random_cache_max_values, method)
                            if random_strategy == "circular" else None)
        self._plans = OrderedDict()

    def prepare(self, origins, destinations, purposes=None, *, passenger_history=(0., 0.)):
        """Validate geometry and retain utility-independent segment/group indices."""
        passenger_history = tuple(float(value) for value in passenger_history)
        if len(passenger_history) != 2 or not np.isfinite(passenger_history).all():
            raise ValueError("Expected two finite passenger-history coefficients")
        origins, destinations = canonical_locations(origins, destinations)
        segments = split_tour(len(origins), purposes, self.max_trips)
        key = (origins, destinations, segments, passenger_history)
        if key in self._plans:
            self._plans.move_to_end(key)
            return self._plans[key]
        initial_state = (origins[0], origins[0], False, False) if any(passenger_history) else (origins[0], origins[0])
        states, plans, noise_size = (initial_state,), [], 0
        for start, end in segments:
            graph_key = (states, origins[start:end], destinations[start:end])
            graph = self.cache.get(*graph_key)
            plans.append(SegmentPlan(start, end, graph_key))
            # Upper bound for any backward path, independent of utilities and
            # availability. One bulk stream preserves legacy sequential draws.
            noise_size += sum(int(np.diff(layer.offsets).max()) for layer in graph.layers)
            states = graph.final_states
        targets = tuple(i for i, state in enumerate(states) if state[:2] == initial_state[:2])
        if len(targets) > 1:
            noise_size += len(targets)
        plan = TourPlan(tuple(plans), targets[0], len(origins), noise_size, targets, passenger_history)
        if self.cache.max_entries and self.cache.max_edges:
            if len(self._plans) >= self.cache.max_entries:
                self._plans.popitem(last=False)
            self._plans[key] = plan
        return plan

    def sample(self, values, origins, destinations, rng, purposes=None, *, passenger_history=(0., 0.)):
        values = np.asarray(values, dtype=np.float64)
        if len(values) == 0:
            return []
        if values.ndim != 2 or values.shape[1] != len(MODES) or np.isnan(values).any() or np.isposinf(values).any():
            raise ValueError("Expected finite mode utilities or -inf for unavailable modes")
        plan = self.prepare(origins, destinations, purposes, passenger_history=passenger_history)
        if plan.num_trips != len(values):
            raise ValueError("Utility and location counts differ")
        return [MODES[index] for index in self.sample_prepared(values, plan, rng)]

    def sample_prepared(self, values, plan, rng, out=None):
        """Draw using prevalidated utilities and retained tour structure.

        Only utility-dependent forward weights and backward choices change.
        Prepared plans hold graph keys, not graph arrays, so graph-cache eviction
        continues to release transition arrays even while tours are retained.
        """
        weights = np.array([0.0])
        boundaries = []
        last_history = None
        for segment in plan.segments:
            start, end = segment.start, segment.end
            graph = self.cache.get(*segment.key)
            boundaries.append(weights)
            weights, history = forward(graph, values[start:end], weights, keep_layers=end == plan.num_trips, passenger_history=plan.passenger_history)
            if end == plan.num_trips:
                last_history = history
        targets = plan.final_targets or (plan.final_target,)
        if not np.isfinite(weights[list(targets)]).any():
            raise ValueError("Tour has no feasible mode sequence with vehicles returned to the start")
        last_graph = graph
        target = targets[select(weights[list(targets)], rng, self.method)] if len(targets) > 1 else targets[0]
        choices = np.empty(plan.num_trips, dtype=np.int8) if out is None else out
        for segment, weights in zip(reversed(plan.segments), reversed(boundaries)):
            start, end = segment.start, segment.end
            if end == plan.num_trips:
                graph, history = last_graph, last_history
            else:
                graph = self.cache.get(*segment.key)
                _, history = forward(graph, values[start:end], weights, keep_layers=True, passenger_history=plan.passenger_history)
            for offset in range(end - start - 1, -1, -1):
                layer = graph.layers[offset]
                left, right = layer.offsets[target:target + 2]
                sources, modes = layer.sources[left:right], layer.modes[left:right]
                scores = history[offset][sources] + values[start + offset, modes]
                if layer.history is not None:
                    scores += layer.history[left:right] @ plan.passenger_history
                selected = select(scores, rng, self.method)
                choices[start + offset] = modes[selected]
                target = int(sources[selected])
        return choices
