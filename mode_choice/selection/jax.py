"""JIT kernels for common tour groups, with bounded compilation."""
import numpy as np

from mode_choice.defaults import (
    JAX_SAMPLING_MAX_KERNELS, JAX_SAMPLING_MIN_TOURS, JAX_SAMPLING_MAX_TRIPS,
    SAMPLING_WORKSPACE_BYTES,
)


class CompiledSampler:
    """Admit a bounded number of kernels; other groups stay on NumPy.

    Fixed padded shapes reuse compiled code across person batches and rounds.
    Kernels are never evicted and recompiled during calibration. Input noise
    remains NumPy's seeded per-person/tour stream, including Gumbel cursor order.
    """

    def __init__(self):
        import jax
        self.jax = jax
        self._kernels = {}

    def try_sample(self, sampler, values, plan, noise, graphs, bytes_per_tour):
        size = sampler.group_size
        if (len(values) < JAX_SAMPLING_MIN_TOURS or plan.num_trips > JAX_SAMPLING_MAX_TRIPS
                or bytes_per_tour * size > SAMPLING_WORKSPACE_BYTES):
            return None
        key = (plan, sampler.method, size)
        if key not in self._kernels and len(self._kernels) >= JAX_SAMPLING_MAX_KERNELS:
            return None
        count = len(values)
        if count < size:
            values = np.pad(values, ((0, size - count), (0, 0), (0, 0)), mode='edge')
            noise = np.pad(noise, ((0, size - count), (0, 0)), mode='edge')
        # Keep double precision local to this backend; other JAX stages retain
        # their own dtype settings. Arrays are copied back before leaving scope.
        with self.jax.enable_x64(True):
            if key not in self._kernels:
                self._kernels[key] = _kernel(plan, graphs, sampler.method, self.jax)
            choices, feasible = self._kernels[key](values, noise)
            result = np.asarray(choices)[:count].astype(np.int8, copy=False)
            if not np.asarray(feasible)[:count].all():
                raise ValueError('Tour has no feasible mode sequence with vehicles returned to the start')
        return result


def _kernel(plan, graphs, method, jax):
    import jax.numpy as jnp
    from jax.scipy.special import logsumexp

    # Static incoming groups replace ragged indexing with masked, fixed arrays.

    layers = []
    for _, graph in graphs:
        for layer in graph.layers:
            lengths = np.diff(layer.offsets)
            columns = np.arange(lengths.max())
            edges = np.minimum(layer.offsets[:-1, None] + columns, layer.offsets[1:, None] - 1)
            valid = columns[None, :] < lengths[:, None]
            history = layer.history @ plan.passenger_history if layer.history is not None else np.zeros(len(layer.sources))
            layers.append(tuple(map(jnp.asarray, (layer.sources, layer.modes, edges, valid, lengths, history))))
    targets = jnp.asarray(plan.final_targets or (plan.final_target,))

    @jax.jit
    def run(values, noise):
        count = values.shape[0]
        weights, histories = jnp.zeros((count, 1)), []
        for offset, (sources, modes, edges, valid, lengths, history) in enumerate(layers):
            histories.append(weights)
            scores = weights[:, sources] + values[:, offset, modes] + history
            weights = logsumexp(jnp.where(valid, scores[:, edges], -jnp.inf), axis=-1)
        feasible = jnp.any(jnp.isfinite(weights[:, targets]), axis=1)
        rows, cursors = jnp.arange(count), jnp.zeros(count, dtype=jnp.int32)

        def select(scores, cursors, lengths):
            scores = scores - jnp.max(scores, axis=1)[:, None]
            if method == 'gumbel':
                draws = noise[rows[:, None], cursors[:, None] + jnp.arange(scores.shape[1])]
                return jnp.argmax(scores + draws, axis=1), cursors + lengths
            cumulative = jnp.cumsum(jnp.exp(scores), axis=1)
            threshold = noise[rows, cursors] * cumulative[:, -1]
            selected = jnp.minimum(jnp.sum(cumulative <= threshold[:, None], axis=1), scores.shape[1] - 1)
            return selected, cursors + 1

        if len(plan.final_targets) > 1:
            selected, cursors = select(weights[:, targets], cursors, len(targets))
            target = targets[selected]
        else:
            target = jnp.full(count, plan.final_target)
        choices = []
        for offset in range(len(layers) - 1, -1, -1):
            sources, modes, edges, valid, lengths, history = layers[offset]
            incoming = edges[target]
            mode, source = modes[incoming], sources[incoming]
            scores = histories[offset][rows[:, None], source] + values[rows[:, None], offset, mode] + history[incoming]
            selected, cursors = select(jnp.where(valid[target], scores, -jnp.inf), cursors, lengths[target])
            choices.append(mode[rows, selected])
            target = source[rows, selected]
        return jnp.stack(choices[::-1], axis=1), feasible

    return run
