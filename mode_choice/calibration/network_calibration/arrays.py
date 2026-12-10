"""Bounded array cache and compiled sparse vehicle-flow accumulation."""
from collections import OrderedDict
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import polars as pl
from mode_choice.defaults import MODES

JAX_EDGE_BLOCK = 65536


class BatchStore:
    """Cache static numeric arrays up to a byte limit; zero means stream only."""

    def __init__(self, directory, entries, max_mb):
        self.directory = Path(directory)
        self.entries = {Path(entry['path']).resolve(): entry for entry in entries}
        self.limit = max_mb * 1024 * 1024
        self.cache = OrderedDict()
        self.size = 0

    def read(self, path):
        key = Path(path).resolve()
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        with np.load(self.directory / self.entries[key]['arrays'], allow_pickle=False) as source:
            arrays = dict(source)
        for array in arrays.values():
            array.flags.writeable = False
        size = sum(array.nbytes for array in arrays.values())
        if size <= self.limit:
            while self.cache and self.size + size > self.limit:
                _, old = self.cache.popitem(last=False)
                self.size -= sum(array.nbytes for array in old.values())
            self.cache[key] = arrays
            self.size += size
        return arrays

    def clear(self):
        self.cache.clear()
        self.size = 0

    def person_ids(self, path):
        return pl.read_parquet(self.directory / self.entries[Path(path).resolve()]['person_file'])['person_id'].cast(pl.String)


class MemoryBatchStore:
    """Own immutable sparse arrays and person identifiers for one assignment."""

    def __init__(self, directory, entries, arrays, people):
        self.directory = Path(directory)
        self.entries = {Path(entry['path']).resolve(): entry for entry in entries}
        self.arrays, self.people = arrays, people

    def read(self, path):
        return self.arrays[Path(path).resolve()]

    def person_ids(self, path):
        return self.people[Path(path).resolve()]

    def clear(self):
        # Arrays belong to this assignment, rather than an evictable file cache.
        pass


@dataclass
class PreparedNetwork:
    root: Path
    manifest: dict
    network: pl.DataFrame
    store: MemoryBatchStore


class NetworkFlows:
    """Store the network state as one vector, adding only selected car drivers.

    NumPy's native bincount is particularly efficient on CPUs. The optional JAX
    implementation keeps the state on its device and uses one fixed edge shape,
    so different batches do not trigger an unbounded compilation cache.
    """

    def __init__(self, size, backend):
        self.size, self.backend = size, backend
        if backend == 'jax':
            import jax
            import jax.numpy as jnp
            self.jax, self.jnp = jax, jnp
            self._scatter = jax.jit(lambda state, indices, values: state.at[indices].add(values))
        self.reset()

    def reset(self, values=None):
        fresh = values is None
        values = np.zeros(self.size) if values is None else np.asarray(values, dtype=float)
        if values.shape != (self.size,):
            raise ValueError('Expected one initial vehicle flow per retained network link')
        if self.backend == 'jax':
            with self.jax.enable_x64(True):
                self.state = (self.jnp.zeros(self.size, dtype=self.jnp.float64) if fresh
                              else self.jnp.asarray(values, dtype=self.jnp.float64))
        else:
            self.state = values if fresh else values.copy()

    def add(self, arrays, codes):
        rows, links, passages = arrays['rows'], arrays['links'], arrays['passages']
        # Passenger journeys never add another vehicle.
        values = passages * (codes[rows] == MODES.index('car'))
        if self.backend == 'numpy':
            self.state += np.bincount(links, weights=values, minlength=self.size)
        else:
            with self.jax.enable_x64(True):
                for left in range(0, len(links), JAX_EDGE_BLOCK):
                    count = min(JAX_EDGE_BLOCK, len(links) - left)
                    indices = np.zeros(JAX_EDGE_BLOCK, dtype=np.int32)
                    weights = np.zeros(JAX_EDGE_BLOCK)
                    indices[:count], weights[:count] = links[left:left + count], values[left:left + count]
                    self.state = self._scatter(self.state, indices, weights)

    def result(self):
        return np.asarray(self.state)
