"""Small numeric interface to the native alternative-path and assignment buffers."""
import ctypes as ct

import numpy as np


class NativeRouteChoice:
    """Own no Python route lists; station flows and four-column Jacobians are small."""

    def __init__(self, engine, features, remap, counters, initial, settings):
        if not hasattr(engine.library, 'nr_choice_finish'):
            raise RuntimeError('Routing calibration needs the updated native runtime; rebuild mode_choice.routing.native.runtime')
        if engine.choice_model is not None:
            raise ValueError('Route alternatives are already initialized for this engine')
        self.engine, self.settings = engine, settings
        self.theta = self.point(initial)
        self.counters = int(counters)
        features = np.ascontiguousarray(features, dtype=np.float64)
        remap = np.ascontiguousarray(remap, dtype=np.int32)
        if features.shape != (engine.arcs, 3) or remap.shape != (engine.arcs,):
            raise ValueError('Static route attributes and counter projection must match the native graph')
        double = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
        integer = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
        signatures = {
            'nr_choice_create': ([ct.c_void_p, double, integer, ct.c_uint64, ct.c_uint, ct.c_uint,
                                  ct.c_double, ct.c_uint64], ct.c_int),
            'nr_choice_build': ([ct.c_void_p, double, double, ct.c_uint], ct.c_int),
            'nr_choice_diversity': ([ct.c_void_p, ct.c_uint, ct.c_double, ct.c_double], ct.c_int),
            'nr_choice_finish': ([ct.c_void_p, double], ct.c_int),
            'nr_choice_weights': ([ct.c_void_p, double, ct.c_uint64], ct.c_int),
            'nr_choice_evaluate': ([ct.c_void_p, double, double, double], ct.c_int),
            'nr_choice_assign': ([ct.c_void_p, double, ct.c_uint, ct.c_double], ct.c_int),
            'nr_choice_checkpoint': ([ct.c_void_p, ct.c_uint], ct.c_int),
            'nr_choice_size': ([ct.c_void_p, ct.c_uint], ct.c_uint64),
        }
        for name, (args, result) in signatures.items():
            function = getattr(engine.library, name)
            function.argtypes, function.restype = args, result
        self.call('nr_choice_create', features, remap, engine.arcs, self.counters,
                  settings.calibration_max_paths, settings.calibration_temperature,
                  int(settings.calibration_max_pool_gib * 2**30))
        self.call('nr_choice_diversity', settings.calibration_random_probes,
                  settings.calibration_cost_noise, settings.calibration_max_detour)
        engine.choice_model = self

    @staticmethod
    def point(theta):
        theta = np.ascontiguousarray(theta, dtype=np.float64)
        if theta.shape != (4,) or not np.isfinite(theta).all() or (theta < 0).any():
            raise ValueError('Expected four finite nonnegative route coefficients')
        return theta

    def call(self, name, *args):
        if not self.engine.handle:
            raise RuntimeError('Routing engine is closed')
        self.engine._check(getattr(self.engine.library, name)(self.engine.handle, *args))

    def set_weights(self, weights):
        weights = np.ascontiguousarray(weights, dtype=np.float64)
        if weights.shape != (self.engine.trips,):
            raise ValueError('Expected one demand weight per native trip')
        self.call('nr_choice_weights', weights, len(weights))

    def build(self, variants):
        variants = np.ascontiguousarray(variants, dtype=np.float64)
        if variants.ndim != 2 or variants.shape[1] != 4 or not 1 <= len(variants) <= 32:
            raise ValueError('Expected one to 32 four-parameter route probes')
        self.call('nr_choice_build', self.theta, variants, len(variants))

    def evaluate(self, theta):
        flow, jacobian = np.zeros(self.counters), np.zeros((self.counters, 4))
        self.call('nr_choice_evaluate', self.point(theta), flow, jacobian)
        return flow, jacobian

    def assign(self, theta):
        theta = self.point(theta)
        self.call('nr_choice_assign', theta, self.settings.calibration_assignment_iterations,
                  self.settings.calibration_assignment_tolerance)
        self.theta = theta.copy()
        self.engine.refreshed = True

    def finish(self, weights):
        """Lock fitted costs, release alternatives and route once by minimum cost."""
        self.call('nr_choice_finish', self.theta)
        self.engine.fitted_route_parameters = self.theta.copy()
        self.engine.choice_model = None
        self.engine.refresh(weights)

    def checkpoint(self):
        self.call('nr_choice_checkpoint', 0)
        self.saved_theta = self.theta.copy()

    def restore(self):
        self.call('nr_choice_checkpoint', 1)
        self.theta = self.saved_theta.copy()

    def release_checkpoint(self):
        self.call('nr_choice_checkpoint', 2)

    def statistics(self):
        if not self.engine.handle:
            raise RuntimeError('Routing engine is closed')
        size = self.engine.library.nr_choice_size
        return {'paths': int(size(self.engine.handle, 0)), 'pool_bytes': int(size(self.engine.handle, 1)),
                'mean_paths_per_trip': int(size(self.engine.handle, 0)) / max(1, self.engine.trips),
                'assignment_residual': float(self.engine.statistics[:, 4].max())}
