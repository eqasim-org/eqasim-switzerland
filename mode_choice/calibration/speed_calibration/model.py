"""Analytical speed fitting; C++ owns congestion, probe routing and path reduction."""
import ctypes as ct
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
from scipy.optimize import least_squares

from mode_choice.calibration.speed_calibration.settings import GROUPS
from mode_choice.routing.native.memory import RoutingEngine

logger = logging.getLogger(__name__)


def residual_and_jacobian(log_factors, exposures, target, prior):
    """With paths/flows fixed, BPR time is linear in inverse speed factors.

    Relative errors give long and short probes comparable influence. A log-space
    prior towards one regularizes groups poorly covered by the observations.
    """
    inverse = np.exp(-log_factors)
    error = (exposures @ inverse - target) / target
    jacobian = -exposures * inverse[None, :] / target[:, None]
    scale = np.sqrt(len(target))
    residual = np.r_[error / scale, np.sqrt(prior) * log_factors]
    derivative = np.vstack((jacobian / scale, np.sqrt(prior) * np.eye(len(log_factors))))
    return residual, derivative


class SpeedCalibration:
    """Own immutable group indices and a persistent, zero-demand probe engine."""

    def __init__(self, engine, graph, static, settings_file, directory, settings):
        self.engine, self.settings = engine, settings
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.groups = np.load(static['groups']).astype(np.uint32)
        self.targets = pl.read_parquet(static['targets'])
        if self.groups.shape != (engine.arcs,) or (self.groups >= len(GROUPS)).any():
            raise ValueError('Speed groups must cover the exact routing arc order')
        self.factors = np.ones(len(GROUPS))
        self.history = []
        self.probes = RoutingEngine(engine.library._name, graph, static['demand'], settings_file, engine.state)
        try:
            if self.targets.height != self.probes.trips:
                raise ValueError('Historical targets must match probe request order')
            self._bind()
        except BaseException:
            self.probes.close()
            raise

    def _bind(self):
        double = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
        unsigned = np.ctypeslib.ndpointer(np.uint32, flags='C_CONTIGUOUS')
        signatures = {
            'nr_speeds': [ct.c_void_p, double, ct.c_uint64],
            'nr_probe': [ct.c_void_p, double, ct.c_uint64],
            'nr_probe_exposures': [ct.c_void_p, unsigned, ct.c_uint, double, double],
        }
        for library in (self.engine.library, self.probes.library):
            for name, arguments in signatures.items():
                function = getattr(library, name)
                function.argtypes, function.restype = arguments, ct.c_int

    def _route_probes(self):
        state = np.ascontiguousarray(self.engine.state)
        self.probes._check(self.probes.library.nr_probe(self.probes.handle, state, state.size))
        self.probes.refreshed = True

    def route(self, *, require_targets=True):
        """Route fastest-time probes on current congestion, without VDF or flow."""
        self._route_probes()
        exposures = np.zeros((self.probes.trips, len(GROUPS)))
        self.probes._check(self.probes.library.nr_probe_exposures(
            self.probes.handle, self.groups, len(GROUPS), self.factors, exposures))
        observed = self.targets['travel_time'].to_numpy()
        ratio = self.probes.distances / self.targets['traveled_distance'].to_numpy()
        valid = (np.isfinite(self.probes.times) & (exposures.sum(axis=1) > 0)
                 & (ratio >= 1 / self.settings.max_distance_ratio)
                 & (ratio <= self.settings.max_distance_ratio))
        if require_targets and not valid.any():
            raise ValueError('No reachable, distance-compatible historical travel-time probes')
        return exposures[valid], observed[valid], valid

    def apply(self, factors):
        """Rescale current hourly times and the native BPR free-flow baseline."""
        values = np.ascontiguousarray(factors[self.groups])
        self.engine._check(self.engine.library.nr_speeds(self.engine.handle, values, len(values)))
        self.factors = factors.copy()

    def step(self, choices):
        """Fit cheaply on fixed paths, then accept only a real assigned improvement."""
        started = perf_counter()
        exposures, observed, valid = self.route()
        old = self.factors.copy()

        def evaluate(point):
            return residual_and_jacobian(point, exposures, observed, self.settings.prior)

        fit = least_squares(lambda point: evaluate(point)[0], np.log(old),
            jac=lambda point: evaluate(point)[1],
            bounds=(np.log(self.settings.minimum_factor), np.log(self.settings.maximum_factor)),
            max_nfev=self.settings.max_evaluations)
        before = float(np.mean(((exposures @ (1 / old) - observed) / observed)**2))
        choices.checkpoint()
        try:
            # Backtrack a rejected update without refitting the six-variable model.
            for trial in range(3):
                fraction = self.settings.damping * .5**trial
                proposed = np.exp((1 - fraction) * np.log(old) + fraction * fit.x)
                self.apply(proposed)
                choices.assign(choices.theta)
                self._route_probes()
                actual = self.probes.times[valid]
                after = float(np.mean(((actual - observed) / observed)**2))
                accepted = bool(np.isfinite(actual).all() and after < before)
                if accepted:
                    break
                self.apply(old)
                choices.restore()
        except BaseException:
            self.apply(old)
            choices.restore()
            raise
        finally:
            choices.release_checkpoint()
        row = {
            'round': len(self.history) + 1, 'accepted': accepted,
            'relative_mse_before': before, 'relative_mse_after': after if np.isfinite(after) else None,
            'probes_used': int(valid.sum()), 'probes_excluded': int((~valid).sum()),
            'factors': dict(zip(GROUPS, self.factors.tolist())), 'conditional_evaluations': fit.nfev,
            'assignment_trials': trial + 1, 'seconds': perf_counter() - started,
        }
        self.history.append(row)
        logger.info('Speed calibration round %d: accepted=%s relative MSE %.6f -> %.6f; %d probes, %.3fs',
                    row['round'], accepted, before, after, valid.sum(), row['seconds'])
        return row

    def save(self, links):
        """Persist numerical outputs once, after shared calibration has finished."""
        links.select('link_id', pl.col('freespeed').alias('free_speed')).with_columns(
            pl.Series('speed_factor', self.factors[self.groups])).write_parquet(self.root / 'speed_factors.parquet')
        _, _, valid = self.route(require_targets=False)
        self.targets.with_columns(
            pl.Series('simulated_time', self.probes.times),
            pl.Series('simulated_distance', self.probes.distances),
            pl.Series('used', valid)).write_parquet(self.root / 'probes.parquet')
        report = {
            'groups': dict(zip(GROUPS, self.factors.tolist())), 'history': self.history,
            'settings': vars(self.settings), 'loss': 'mean squared relative travel-time error',
            'interpretation': 'Effective baseline speed correction conditional on BPR congestion',
            'baseline': 'Input network freespeed, before these additional factors',
            'probe_routing': 'Deterministic fastest time; no demand, tolls or learned preference penalties',
        }
        (self.root / 'calibration.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')

    def close(self):
        self.probes.close()
