"""Repeated tour choice with bounded, spatially shared agent or tour car constants."""
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from scipy import sparse

from mode_choice.calibration.network_calibration.arrays import BatchStore, NetworkFlows, PreparedNetwork
from mode_choice.calibration.network_calibration.settings import Settings, learning_rate
from mode_choice.calibration.network_calibration.asc_scope import TourAscStore, asc_filename, asc_description
from mode_choice.calibration.network_calibration.shares import CantonCorrection
from mode_choice.calibration.network_calibration.updates import RouteUpdate
from mode_choice.defaults import MODES

logger = logging.getLogger(__name__)


class NetworkCalibration:
    """Fit daily vehicle flows on fixed routes after mixed share calibration.

    The sampler remains tour-based and uses unchanged random draws. Network
    feedback updates one additive car ASC per selected unit, with OD sharing, damping
    and bounds. Daily capacity penalties use PCU and are soft constraints; this
    cannot replace congestion assignment or guarantee hourly feasibility.
    """

    def __init__(self, manifest_path, settings, canton_targets=None):
        started = perf_counter()
        self.settings = settings
        self.shares = CantonCorrection(canton_targets)
        if isinstance(manifest_path, PreparedNetwork):
            self.manifest = manifest_path.manifest
            self.root, self.network, self.store = manifest_path.root, manifest_path.network, manifest_path.store
        else:
            manifest_path = Path(manifest_path)
            self.manifest = json.loads(manifest_path.read_text())
            self.root = manifest_path.parent
            self.network = pl.read_parquet(self.root / 'network.parquet')
            self.store = BatchStore(self.root, self.manifest['batches'], settings.cache_max_mb)
        if self.manifest.get('schema_version') != 2:
            raise ValueError('Rebuild network calibration preprocessing for the H3/route-influence schema')
        if self.manifest.get('expected_only') and type(self) is NetworkCalibration:
            raise ValueError('This numerical checkpoint requires ExpectedCalibration, not sampled network calibration')
        if settings.asc_scope == 'tour':
            self.store = TourAscStore(self.store, self.network, sampled=settings.method == 'sampled')
        self.paths = tuple(self.store.entries)
        self.offsets = {path: np.zeros(self.store.entries[path]['persons']) for path in self.paths}
        self.flows = NetworkFlows(self.network.height, settings.backend)
        self.target = self.network['target'].to_numpy()
        self.target_hourly = self.network['target_daily'].to_numpy() / 24
        self.weight = self.network['weight'].to_numpy()
        self.divisor = self.network['flow_divisor'].to_numpy()
        self.background = self.network['background_daily'].to_numpy()
        self.background_pcu = self.network['background_pcu_daily'].to_numpy()
        self.capacity = self.network['capacity_daily'].to_numpy()
        self.capacity_valid = np.isfinite(self.capacity) & (self.capacity > 0)
        self.collect_flows = True
        self.fine_selected = np.zeros(self.manifest['od_groups'])
        if tuple(level['resolution'] for level in self.manifest['h3_levels']) != tuple(settings.h3_resolutions):
            raise ValueError('Prepared H3 resolutions do not match the calibration settings')
        self._activate_level(0)
        self._active_path = None
        self._active_arrays = None
        self.initialization_seconds = perf_counter() - started

    def car_offsets(self, path, num_trips):
        """Called by ModeChoice before sampling; no utility or grouping rebuild."""
        key = Path(path).resolve()
        arrays = self.store.read(key)
        if len(arrays['trip_person']) != num_trips:
            raise ValueError('Network contributions are not aligned with the tour batch')
        self._active_path, self._active_arrays = key, arrays
        return self.offsets[key][arrays['trip_person']]

    def observe(self, path, codes):
        """Accumulate this batch immediately, while its sampled codes are available."""
        if Path(path).resolve() != self._active_path:
            raise ValueError('Network calibration batch callbacks are out of order')
        if self.collect_flows:
            self.flows.add(self._active_arrays, codes)
            arrays = self._active_arrays
            selected = arrays['available'] & (codes == MODES.index('car'))
            self.fine_selected += np.bincount(arrays['trip_od'][selected], minlength=len(self.fine_selected)) * self.manifest['expansion']
        self._active_path, self._active_arrays = None, None

    def _activate_level(self, index):
        """Load only the active resolution; all aggregation was done in preparation."""
        self.level_index = index
        self.level = self.manifest['h3_levels'][index]
        self.progress = index / (len(self.manifest['h3_levels']) - 1) if len(self.manifest['h3_levels']) > 1 else 1.
        with np.load(self.root / 'od_hierarchy.npz', allow_pickle=False) as source:
            self.od_mapping = source[f"r{self.level['resolution']}"]
        with np.load(self.root / self.level['stats'], allow_pickle=False) as source:
            self.od_weight, support, self.od_available = source['weight'], source['support'], source['available']
        self.od_confidence = np.divide(support, support + self.settings.od_shrinkage,
                                       out=np.zeros_like(support), where=support + self.settings.od_shrinkage > 0)
        self.od_links = (sparse.load_npz(self.root / self.level['evidence'])
                         if self.settings.update_method == 'od' else None)
        self.route_update = (RouteUpdate(sparse.load_npz(self.root / self.level['influence']),
                                         self.target, self.weight, self.settings,
                                         daily_targets=self.network['target_daily'].to_numpy())
                             if self.settings.update_method == 'route' else None)
        self.phase_updates, self.step_multiplier = 0, 1.
        self.last_update = {}
        logger.info('Network calibration: H3 resolution %d, %d OD groups',
                    self.level['resolution'], self.level['groups'])

    def run(self, model, directory):

        # Validate the exact batch set and retain only the best evaluated state.

        run_started = perf_counter()
        if tuple(Path(path).resolve() for path in model.paths) != self.paths:
            raise ValueError('Network calibration was prepared for different tour batches')
        history, best_loss, best_rank = [], np.inf, None
        best_canton_offsets = self.shares.snapshot()
        stop_reason = 'evaluation_limit'
        best_choices = best_offsets = best_daily = best_selected = first_daily = None
        try:
            for iteration in range(self.settings.max_evaluations):
                started = perf_counter()
                self.flows.reset()
                self.fine_selected.fill(0.)
                choices = model.run(batch_adjustments=self, canton_deltas=self.shares.offsets or None)
                cars = self.flows.result()
                daily, pcu_daily = cars + self.background, cars + self.background_pcu
                if first_daily is None:
                    first_daily = daily.copy()
                diagnostics, residual, overload = self._errors(daily, pcu_daily)
                canton_error = self.shares.error(model.last_canton_counts)
                diagnostics['max_canton_share_error'] = canton_error
                diagnostics['converged'] &= canton_error <= self.settings.canton_share_tolerance
                evaluation_seconds = perf_counter() - started
                diagnostics.update({'evaluation': iteration + 1, 'evaluation_seconds': evaluation_seconds,
                                    'seconds': evaluation_seconds + self.last_update.get('update_seconds', 0.),
                                    'h3_resolution': self.level['resolution'], **self.last_update})
                history.append(diagnostics)
                improved = diagnostics['loss'] < best_loss
                accepted = diagnostics['loss'] <= best_loss
                rank = (not diagnostics['converged'],
                        max(0., canton_error - self.settings.canton_share_tolerance),
                        -diagnostics['geh_below_threshold_fraction'], diagnostics['loss'])
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best_canton_offsets = self.shares.snapshot()
                    best_loss = diagnostics['loss']
                    best_choices, best_daily = choices, daily.copy()
                    best_offsets = {path: values.copy() for path, values in self.offsets.items()}
                    best_selected = self.fine_selected.copy()
                    best_diagnostics = diagnostics
                del choices
                logger.info('Network ASC calibration %d/%d (H3 %d): weighted flow error %.4f, maximum daily '
                            'capacity ratio %.3f, loss %.6f, GEH < %.1f: %.1f%%, max canton share error %.5f; %.3fs', iteration + 1,
                            self.settings.max_evaluations, self.level['resolution'], diagnostics['relative_flow_error'],
                            diagnostics['maximum_capacity_ratio'], diagnostics['loss'], self.settings.geh_threshold,
                            100 * diagnostics['geh_below_threshold_fraction'], canton_error, diagnostics['seconds'])
                if diagnostics['converged']:
                    stop_reason = 'tolerance'
                    break
                if iteration + 1 < self.settings.max_evaluations:
                    update_started = perf_counter()

                    # Use feedback to reduce overshoots without extra model passes.

                    if self.settings.adaptive_step and iteration:
                        self.step_multiplier = (min(2., self.step_multiplier * 1.1) if improved else
                                                self.step_multiplier if accepted else max(.1, self.step_multiplier * .5))
                    if self.settings.adaptive_step and not accepted:
                        self.offsets = {path: values.copy() for path, values in best_offsets.items()}
                        self.fine_selected = best_selected.copy()
                        self.shares.offsets = {name: values.copy() for name, values in best_canton_offsets.items()}
                        daily = best_daily
                        _, residual, overload = self._errors(daily, daily - self.background + self.background_pcu)

                    # Refine on schedule, carrying the existing personal constants.

                    next_level = sum(iteration + 2 >= value for value in self.settings.h3_refinement_evaluations)
                    if next_level > self.level_index:
                        self._activate_level(next_level)
                    changed = self._update(residual, overload, iteration, flow=daily / self.divisor)
                    self.last_update['update_seconds'] = perf_counter() - update_started

                    # Restore cantonal targets while keeping personal network corrections fixed.

                    if self.shares.targets and (iteration + 1) % self.settings.canton_interval == 0:
                        self.collect_flows = False
                        try:
                            self.shares.fit(model, self, iteration + 1, self.settings)
                        finally:
                            self.collect_flows = True

                    if not changed and not self.shares.targets and self.level_index + 1 == len(self.manifest["h3_levels"]):
                        stop_reason = 'no_adjustable_evidence_or_asc_bounds'
                        break

            # Export parameters and flows from the same best evaluation, without replay.

            self.offsets = best_offsets
            self.shares.offsets = best_canton_offsets
            self.flows.reset(best_daily - self.background)
            self._export(directory, first_daily, best_daily)
            if not best_diagnostics['converged']:
                logger.warning('Network calibration stopped (%s); retaining evaluation %d with relative '
                               'count error %.4f and maximum daily capacity ratio %.3f', stop_reason,
                               best_diagnostics['evaluation'], best_diagnostics['relative_flow_error'],
                               best_diagnostics['maximum_capacity_ratio'])
            return best_choices, {
                'converged': best_diagnostics['converged'],
                'evaluations': len(history) + sum(step['evaluations'] for step in self.shares.history),
                'network_iterations': len(history),
                'canton_evaluations': sum(step['evaluations'] for step in self.shares.history),
                'best_evaluation': best_diagnostics['evaluation'], 'history': history,
                'stop_reason': stop_reason,
                'initialization_seconds': self.initialization_seconds,
                'total_seconds': perf_counter() - run_started + self.initialization_seconds,
                'preparation': {key: value for key, value in self.manifest.items() if key != 'batches'},
                'settings': vars(self.settings),
                'canton_corrections': self.shares.history,
                'canton_asc_adjustments': {name: values.tolist() for name, values in best_canton_offsets.items()},
                'personal_asc_file': asc_filename(self.settings.asc_scope),
                'personal_asc_scope': asc_description(self.settings.asc_scope),
                'asc_scope': self.settings.asc_scope, 'flow_file': 'network_flows.parquet',
            }
        finally:
            self._active_path, self._active_arrays = None, None
            self.store.clear()

    def _errors(self, daily, pcu_daily):
        flow = daily / self.divisor
        raw = np.log((self.target + self.settings.epsilon) / (flow + self.settings.epsilon))
        residual = np.where(self.weight > 0, np.clip(raw, -self.settings.max_log_error, self.settings.max_log_error), 0.)
        ratio = np.divide(pcu_daily, self.capacity, out=np.zeros_like(pcu_daily), where=self.capacity_valid)
        overload = np.log(np.maximum(ratio, 1.0))
        count_loss = float(np.sum(self.weight * raw ** 2) / self.weight.sum())
        capacity_loss = float(np.max(overload, initial=0.) ** 2)
        relative_error = float(np.sum(self.weight * np.abs(flow - self.target))
                               / max(np.sum(self.weight * self.target), self.settings.epsilon * self.weight.sum()))
        max_ratio = float(np.max(ratio, initial=0.))
        observed_hourly = self.target_hourly
        simulated_hourly = daily / 24
        geh = np.sqrt(np.divide(2 * (simulated_hourly - observed_hourly) ** 2,
                                simulated_hourly + observed_hourly, out=np.zeros_like(daily),
                                where=simulated_hourly + observed_hourly > 0))
        geh_fraction = float(np.mean(geh[self.weight > 0] < self.settings.geh_threshold))
        return {
            'geh_below_threshold_fraction': geh_fraction,
            'geh_threshold': self.settings.geh_threshold,
            'loss': count_loss + self.settings.capacity_penalty * capacity_loss,
            'count_loss': count_loss, 'capacity_loss': capacity_loss,
            'relative_flow_error': relative_error, 'maximum_capacity_ratio': max_ratio,
            'converged': bool(geh_fraction >= self.settings.geh_target_fraction
                              and (self.settings.capacity_penalty == 0
                                   or max_ratio <= 1 + self.settings.capacity_tolerance)),
        }, residual, overload

    def _update(self, residual, overload, iteration, *, flow=None):

        # Share weighted count evidence among similar spatial OD patterns.

        direct_weight = self.settings.individual_route_weight * self.progress if self.route_update is not None else 0.
        if self.route_update is not None:
            if flow is None:
                flow = (self.flows.result() + self.background) / self.divisor
            selected = np.bincount(self.od_mapping, weights=self.fine_selected, minlength=self.level['groups'])
            od_error, gradient, curvature, solver_report = self.route_update.solve(
                residual, flow, selected, self.od_available, self.od_confidence, self.progress)
        else:
            numerator = self.od_links @ residual
            od_error = np.divide(numerator, self.od_weight, out=np.zeros_like(numerator), where=self.od_weight > 0)
            od_error *= self.od_confidence
            solver_report = {}
        fine_error = od_error[self.od_mapping]

        # Average daily trip evidence per person and penalize each trip's bottleneck.

        rate = learning_rate(self.settings, iteration) * self.step_multiplier
        self.phase_updates += 1
        self.last_update = {'effective_learning_rate': rate, 'individual_route_weight': direct_weight, **solver_report}
        changed = False
        penalize = self.settings.capacity_penalty > 0 and np.any(overload > 0)
        for path in self.paths:
            arrays = self.store.read(path)
            total = np.bincount(arrays['person_od_rows'],
                                weights=arrays['person_od_weights'] * fine_error[arrays['person_od_cols']],
                                minlength=len(self.offsets[path]))
            if direct_weight:
                indices, links, values = arrays['person_link_rows'], arrays['person_link_cols'], arrays['person_link_values']
                numerator = np.bincount(indices, weights=values * gradient[links], minlength=len(total))
                denominator = np.bincount(indices, weights=values * curvature[links], minlength=len(total))
                direct = np.divide(numerator, denominator, out=np.zeros_like(total), where=denominator > 0)
                confidence = np.bincount(arrays['person_od_rows'], minlength=len(total),
                                          weights=arrays['person_od_weights'] * self.od_confidence[self.od_mapping[arrays['person_od_cols']]])
                total = (1 - direct_weight) * total + direct_weight * direct * confidence
            if penalize and len(arrays['trip_edge_starts']):
                available, persons = arrays['available'], arrays['trip_person']
                trip_penalty = np.zeros(len(persons))
                trip_penalty[arrays['trip_edge_rows']] = np.maximum.reduceat(overload[arrays['links']], arrays['trip_edge_starts'])
                count = arrays['person_trip_count']
                penalty = np.bincount(persons[available], weights=trip_penalty[available], minlength=len(total))
                total -= self.settings.capacity_penalty * np.divide(penalty, count, out=np.zeros_like(penalty), where=count > 0)
            change = rate * total
            change = np.clip(change, -self.settings.max_step, self.settings.max_step)
            updated = np.clip(self.offsets[path] + change, -self.settings.max_person_asc, self.settings.max_person_asc)
            changed |= bool(np.any(updated != self.offsets[path]))
            self.offsets[path] = updated
        return changed

    def _export(self, directory, initial, final):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with pq.ParquetWriter(
                directory / asc_filename(self.settings.asc_scope),
                self._asc_keys(self.paths[0]).with_columns(pl.lit(0., dtype=pl.Float64).alias('carASC')).to_arrow().schema) as writer:
            for path in self.paths:
                table = self._asc_keys(path).with_columns(
                    pl.Series('carASC', self.offsets[path]))
                writer.write_table(table.to_arrow())
        # PCU = resident cars (one PCU) + fixed PCU, kept separate from vehicle counts.
        pcu = final - self.background + self.background_pcu
        ratio = np.divide(pcu, self.capacity, out=np.full_like(pcu, np.nan), where=self.capacity_valid)
        self.network.with_columns(
            pl.Series('initial_flow', initial / self.divisor), pl.Series('final_flow', final / self.divisor),
            pl.Series('final_daily_vehicles', final), pl.Series('final_daily_pcu', pcu),
            pl.Series('capacity_ratio', ratio).fill_nan(None),
        ).write_parquet(directory / 'network_flows.parquet')


    def _asc_keys(self, path):
        if self.settings.asc_scope == 'tour':
            return self.store.unit_keys(path)
        return self.store.person_ids(path).to_frame()


def run(context, model, *, routing=None):
    from mode_choice.calibration.shares import load_canton_targets

    targets = load_canton_targets(context.stage('data.microcensus.shares')[1])
    targets = {name: targets[name] for name in model.cantons()}
    settings = Settings.from_context(context)
    implementation = NetworkCalibration
    kwargs = {}
    if settings.method == 'expected':
        from mode_choice.calibration.network_calibration.expected import ExpectedCalibration
        implementation = ExpectedCalibration
        if settings.expected_backend == 'cpp':
            kwargs = {'library': context.stage('mode_choice.calibration.network_calibration.runtime'),
                      'threads': context.config('threads')}
    manifest = context.stage('mode_choice.calibration.network_calibration.preprocessing')
    if settings.reroute:
        from mode_choice.calibration.network_calibration.rerouting.calibration import ReroutingCalibration
        calibration = ReroutingCalibration(context, manifest, settings, targets, warm_start=routing, **kwargs)
    else:
        calibration = implementation(manifest, settings, targets, **kwargs)
    return calibration.run(model, context.path())
