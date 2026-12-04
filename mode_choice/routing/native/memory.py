"""Typed NumPy/C ABI for persistent CCH routes, times and sparse count passages."""
import ctypes as ct
from pathlib import Path
import numpy as np


class RoutingEngine:
    """Own the native engine; borrowed array views expire at refresh/close.

    Paths use uint32 arc indices and uint64 CSR offsets. Time, distance and BPR
    arithmetic retain float64 precision. Only final exports serialize strings.
    """

    def __init__(self, library, graph, demand, settings, initial):
        self.library = ct.CDLL(str(Path(library).resolve()))
        self.demand = str(demand)
        double = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
        integer = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
        unsigned = np.ctypeslib.ndpointer(np.uint32, flags='C_CONTIGUOUS')
        byte = np.ctypeslib.ndpointer(np.uint8, flags='C_CONTIGUOUS')
        signatures = {
            'nr_error': ([], ct.c_char_p),
            'nr_create': ([ct.c_char_p]*3 + [double, ct.c_uint64], ct.c_void_p),
            'nr_destroy': ([ct.c_void_p], None), 'nr_size': ([ct.c_void_p, ct.c_int], ct.c_uint64),
            'nr_data': ([ct.c_void_p, ct.c_int], ct.c_void_p),
            'nr_refresh': ([ct.c_void_p, double, ct.c_uint64], ct.c_int),
            'nr_envelopes': ([ct.c_void_p, integer, byte, ct.c_double] + [double]*4, ct.c_int),
            'nr_collect': ([ct.c_void_p, integer, unsigned, byte, ct.c_uint64, integer], ct.c_int),
            'nr_export': ([ct.c_void_p, ct.c_char_p, ct.c_char_p], ct.c_int),
        }
        for name, (args, result) in signatures.items():
            function = getattr(self.library, name)
            function.argtypes, function.restype = args, result
        initial = np.ascontiguousarray(initial, dtype=np.float64)
        self.handle = self.library.nr_create(str(graph).encode(), str(demand).encode(), str(settings).encode(), initial, initial.size)
        if not self.handle:
            raise RuntimeError(self.library.nr_error().decode())
        self.trips, self.arcs = self.size(0), self.size(1)
        self.refreshed = False
        self.choice_model = None
        self.fitted_route_parameters = None

    def _check(self, status):
        if status:
            raise RuntimeError(self.library.nr_error().decode())

    def size(self, field):
        if not self.handle:
            raise RuntimeError('Routing engine is closed')
        return self.library.nr_size(self.handle, field)

    def view(self, field, dtype, shape):
        if not self.handle:
            raise RuntimeError('Routing engine is closed')
        if np.prod(shape) == 0:
            return np.empty(shape, dtype=dtype)
        pointer = self.library.nr_data(self.handle, field)
        array = np.ctypeslib.as_array(ct.cast(pointer, ct.POINTER(np.ctypeslib.as_ctypes_type(np.dtype(dtype)))), shape=shape)
        array.flags.writeable = False
        return array

    @property
    def times(self):
        return self.view(1, np.float64, (self.trips,))

    @property
    def distances(self):
        return self.view(2, np.float64, (self.trips,))

    @property
    def state(self):
        return self.view(0, np.float64, (24, self.arcs))

    @property
    def statistics(self):
        return self.view(10, np.float64, (24, 5))

    def refresh(self, weights):
        if not self.handle:
            raise RuntimeError('Routing engine is closed')
        if self.choice_model is not None:
            raise RuntimeError('Finish route-choice calibration before deterministic network rerouting')
        weights = np.ascontiguousarray(weights, dtype=np.float64)
        if weights.shape != (self.trips,):
            raise ValueError('Expected one probability/fixed weight per native trip')
        self._check(self.library.nr_refresh(self.handle, weights, len(weights)))
        self.refreshed = True

    def envelopes(self, batch, available, expansion):
        self._validate_index(batch, available)
        if not np.isfinite(expansion) or expansion <= 0:
            raise ValueError('Expected positive population expansion')
        outputs = [np.zeros(self.arcs) for _ in range(4)]
        self._check(self.library.nr_envelopes(self.handle, batch, available, expansion, *outputs))
        return outputs

    def collect(self, batch, rows, available, batches, remap):
        self._validate_index(batch, available)
        if rows.dtype != np.uint32 or rows.shape != batch.shape or remap.dtype != np.int32 or remap.shape != (self.arcs,):
            raise ValueError('Invalid trip-row or retained-link indices')
        if (batch >= batches).any() or (remap < -1).any():
            raise ValueError('Native batch/link indices are out of bounds')
        self._check(self.library.nr_collect(self.handle, batch, rows, available, batches, remap))
        count = self.size(3)
        return (self.view(6, np.uint64, (batches+1,)), self.view(7, np.uint32, (count,)),
                self.view(8, np.uint32, (count,)), self.view(9, np.uint32, (count,)))

    def _validate_index(self, batch, available):
        if not self.handle:
            raise RuntimeError('Routing engine is closed')
        if not self.refreshed:
            raise RuntimeError('No assignment has been computed')
        if (batch.dtype != np.int32 or available.dtype != np.uint8 or batch.shape != (self.trips,)
                or available.shape != batch.shape or (batch < -1).any() or (available > 1).any()):
            raise ValueError('Invalid native trip classification')

    def export(self, directory):
        if not self.handle:
            raise RuntimeError('Routing engine is closed')
        if not self.refreshed:
            raise RuntimeError('No assignment has been computed')
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self._check(self.library.nr_export(self.handle, self.demand.encode(), str(directory).encode()))
        return directory/'car_routes.csv'

    def close(self):
        if self.handle:
            self.choice_model = None
            self.library.nr_destroy(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
