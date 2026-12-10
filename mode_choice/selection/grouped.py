"""Vectorized exact logit draws for tours sharing one vehicle/history graph."""
import numpy as np

from mode_choice.defaults import SAMPLING_WORKSPACE_BYTES


def sample_group(sampler, values, plan, noise):
    """Use independent per-tour random tapes, with bounded matrix workspaces."""
    graphs = [(segment, sampler.cache.get(*segment.key)) for segment in plan.segments]
    states = sum(len(layer.offsets) - 1 for _, graph in graphs for layer in graph.layers)
    edges = max(len(layer.sources) for _, graph in graphs for layer in graph.layers)
    bytes_per_tour = 8 * (states + 6 * edges + noise.shape[1] + plan.num_trips * values.shape[2])
    if sampler.compiled is not None:
        result = sampler.compiled.try_sample(sampler, values, plan, noise, graphs, bytes_per_tour)
        if result is not None:
            return result
    chunk_size = max(1, min(sampler.group_size, SAMPLING_WORKSPACE_BYTES // max(1, bytes_per_tour)))
    result = np.empty(values.shape[:2], dtype=np.int8)
    for start in range(0, len(values), chunk_size):
        end = start + chunk_size
        result[start:end] = _sample(values[start:end], plan, graphs, noise[start:end], sampler.method)
    return result


def _forward(graph, values, initial, coefficients, keep=False):
    weights, history = initial, []
    for offset, layer in enumerate(graph.layers):
        if keep:
            history.append(weights)
        scores = weights[:, layer.sources] + values[:, offset, layer.modes]
        if layer.history is not None:
            scores += layer.history @ coefficients
        weights = np.logaddexp.reduceat(scores, layer.offsets[:-1], axis=1)
    return weights, history


def _select(scores, noise, cursors, method, lengths=None):
    rows = np.arange(len(scores))
    maximum = scores.max(axis=1)
    if not np.isfinite(maximum).all():
        raise ValueError("Tour has no feasible mode sequence with vehicles returned to the start")
    scores = scores - maximum[:, None]
    if method == 'gumbel':
        draws = noise[rows[:, None], cursors[:, None] + np.arange(scores.shape[1])]
        selected = np.argmax(scores + draws, axis=1)
        cursors += scores.shape[1] if lengths is None else lengths
    else:
        cumulative = np.exp(scores).cumsum(axis=1)
        threshold = noise[rows, cursors] * cumulative[:, -1]
        selected = (cumulative <= threshold[:, None]).sum(axis=1)
        selected = np.minimum(selected, scores.shape[1] - 1)
        cursors += 1
    return selected


def _sample(values, plan, graphs, noise, method):
    count = len(values)
    weights = np.zeros((count, 1))
    boundaries, last_history = [], None
    for segment, graph in graphs:
        boundaries.append(weights)
        weights, history = _forward(graph, values[:, segment.start:segment.end], weights,
                                    plan.passenger_history, keep=segment.end == plan.num_trips)
        if segment.end == plan.num_trips:
            last_history = history
    targets = plan.final_targets or (plan.final_target,)
    scores = weights[:, targets]
    if not np.isfinite(scores).any(axis=1).all():
        raise ValueError("Tour has no feasible mode sequence with vehicles returned to the start")
    cursors = np.zeros(count, dtype=np.int64)
    target = (np.asarray(targets)[_select(scores, noise, cursors, method)] if len(targets) > 1
              else np.full(count, targets[0]))
    result = np.empty((count, plan.num_trips), dtype=np.int8)
    rows = np.arange(count)
    for (segment, graph), initial in zip(reversed(graphs), reversed(boundaries)):
        start, end = segment.start, segment.end
        history = (last_history if end == plan.num_trips else
                   _forward(graph, values[:, start:end], initial, plan.passenger_history, keep=True)[1])
        for offset in range(end - start - 1, -1, -1):
            layer = graph.layers[offset]
            left, right = layer.offsets[target], layer.offsets[target + 1]
            lengths = right - left
            # Pad ragged incoming groups with -inf; padding consumes no draws.
            columns = np.arange(int(lengths.max()))
            valid = columns[None, :] < lengths[:, None]
            edges = np.minimum(left[:, None] + columns, right[:, None] - 1)
            sources, modes = layer.sources[edges], layer.modes[edges]
            scores = history[offset][rows[:, None], sources] + values[rows[:, None], start + offset, modes]
            if layer.history is not None:
                scores += layer.history[edges] @ plan.passenger_history
            scores[~valid] = -np.inf
            selected = _select(scores, noise, cursors, method, lengths)
            result[:, start + offset] = modes[rows, selected]
            target = sources[rows, selected]
    return result
