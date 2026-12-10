"""Alternate bounded ASC optimization with deterministic congestion refreshes."""
from dataclasses import replace
import json
import logging
from pathlib import Path
import shutil
from time import perf_counter

import polars as pl

from mode_choice.calibration.network_calibration.expected import ExpectedCalibration
from mode_choice.calibration.network_calibration.preparation import NetworkPreprocessor
from mode_choice.calibration.network_calibration.rerouting.assignment import AssignmentFeedback, MemoryAssignmentFeedback
from mode_choice.calibration.network_calibration.rerouting.utilities import refresh_batches, MemoryUtilities
from mode_choice.calibration.network_calibration.rerouting.network import MemoryNetworkBuilder

logger = logging.getLogger(__name__)


class ReroutingCalibration:
    """Freeze each assignment during optimization; restart curvature after routing.

    Daily-person and canton coordinates carry across epochs. Route-dependent
    gradients, bounds and best-state comparisons are rebuilt for each network.
    A fixed-route lower bound never certifies the coupled congestion problem.
    """

    def __init__(self, context, manifest, settings, targets, *, warm_start=None, **kwargs):
        self.context, self.manifest, self.settings, self.targets = context, manifest, settings, targets
        self.kwargs = kwargs
        self.warm_start = warm_start

    def run(self, model, directory):
        started = perf_counter()
        root = Path(directory).resolve()
        inputs = self.context.stage('mode_choice.calibration.network_calibration.rerouting.inputs')
        memory = self.settings.reroute_storage == 'memory'
        feedback_type = MemoryAssignmentFeedback if memory else AssignmentFeedback
        feedback = (self.warm_start.feedback if self.warm_start is not None else
                    feedback_type(inputs, self.context.stage('mode_choice.routing.native.runtime'),
                                  root / 'rerouting', self.context.config('threads')))
        original_paths = model.paths
        original_overrides = model._utility_overrides.copy()
        private_paths = tuple(root / 'routing_batches' / f'batch_{i}.parquet' for i in range(len(model.paths)))
        manifest = self.warm_start.manifest if self.warm_start is not None else self.manifest
        point, completed = None, 0
        constraint_state = None
        history, epochs = [], []
        canton_corrections = []
        initial_flows, stable = None, False
        routes = Path(inputs['warmup']['routes'])
        try:
            if memory:
                utilities = self.warm_start.utilities if self.warm_start is not None else MemoryUtilities(inputs)
                builder = (self.warm_start.builder if self.warm_start is not None else
                           MemoryNetworkBuilder(self.manifest, inputs, feedback, self.settings, root/'rerouting/static_network'))
            for epoch in range(self.settings.max_evaluations):
                remaining = self.settings.max_evaluations - 1 - completed
                canton_pass = int(bool(self.targets))
                # Only the overall budget can interrupt a line search. Routing waits for accepted steps.
                segment = replace(self.settings, max_evaluations=remaining)
                calibration = ExpectedCalibration(manifest, segment, self.targets, **self.kwargs)
                logger.info('Network routing epoch %d: %d expected evaluations remain overall; %d used; '
                            'routing after %s', epoch, remaining, completed,
                            f'a completed step after {self.settings.reroute_warmup_evaluations} warmup evaluations'
                            if epoch == 0 else f'{self.settings.reroute_interval} accepted joint updates')
                _, report = calibration.run(model, root, initial=point, sample=False, evaluation_offset=completed,
                    constraint_state=constraint_state, canton_update=epoch > 0,
                    accepted_step_limit=self.settings.reroute_interval if epoch else None,
                    soft_evaluation_limit=self.settings.reroute_warmup_evaluations if epoch == 0 else None)
                constraint_state = calibration.constraint_state
                if initial_flows is None:
                    initial_flows = calibration.network.select('link_id').with_columns(
                        pl.Series('warmup_initial_flow', calibration.initial_daily / calibration.divisor))
                for row in report['history']:
                    history.append({**row, 'evaluation': completed + row['evaluation'], 'routing_epoch': epoch})
                for row in report['canton_corrections']:
                    canton_corrections.append({**row, 'evaluation': completed + row['evaluation'], 'routing_epoch': epoch})
                completed += report['expected_evaluations']
                epochs.append({'epoch': epoch, 'expected_evaluations': report['expected_evaluations'],
                               'total_expected_evaluations': completed, 'diagnostics': report['expected_diagnostics'],
                               'continuation_diagnostics': report['continuation_diagnostics'],
                               'canton_evaluations': report['canton_evaluations'],
                               'pause_reason': report['pause_reason'],
                               'accepted_steps': report['accepted_steps'], 'constraint_penalty': calibration.constraints.penalty})
                if stable or self.settings.max_evaluations-1-completed < canton_pass+2:
                    choices, report = calibration.sample_population(model, root)
                    break

                # Fix the retained probability state, update congestion and all road alternatives.

                refresh_started = perf_counter()
                refreshed_routes = feedback.refresh(calibration, root / 'rerouting' / f'epoch_{epoch + 1:03d}')
                point = calibration.accepted['point'].copy()
                if memory:
                    utilities.refresh(model, feedback.engine, feedback.indices)
                    manifest = builder.build(model)
                else:
                    routes = refreshed_routes
                    refresh_batches(inputs, original_paths, private_paths, routes)
                    model.replace_batches(private_paths)
                    builder = NetworkPreprocessor(root / 'rerouting' / f'epoch_{epoch + 1:03d}' / 'contributions',
                                                  self.settings, 1. / calibration.manifest['expansion'])
                    links = pl.read_parquet(Path(inputs['graph']) / 'links.parquet').select(
                        'link_id', 'permlanes', pl.col('hourly_capacity').alias('capacity'))
                    manifest = builder.prepare(private_paths, routes, inputs['targets'], links,
                                               fixed_pcu=pl.read_parquet(inputs['fixed_pcu']), static_manifest=self.manifest)
                epochs[-1]['rerouting_seconds'] = perf_counter() - refresh_started
                epochs[-1]['storage'] = self.settings.reroute_storage
                if not memory:
                    epochs[-1]['next_manifest'] = str(manifest)
                epochs[-1]['assignment_retained'] = True
                epochs[-1]['network_time_residual'] = feedback.last_change
                epochs[-1]['mean_car_probability_change'] = feedback.last_probability_change
                stable = (report['continuation_diagnostics']['expected_converged']
                          and feedback.last_change <= float(feedback.settings['time_tolerance'])
                          and feedback.last_probability_change <= self.settings.canton_share_tolerance)
                if epoch:
                    if not memory:
                        previous = root / 'rerouting' / f'epoch_{epoch:03d}'
                        for name in ('car_routes.csv', 'travel_times.bin', 'probabilities.bin'):
                            (previous / name).unlink(missing_ok=True)
                        shutil.rmtree(previous / 'contributions')
                    epochs[-2]['assignment_retained'] = False
                logger.info('Network routing refresh %d finished in %.3fs; preserved all daily-person ASCs',
                            epoch + 1, epochs[-1]['rerouting_seconds'])

            # Publish matching final routes and clearly scope the assignment diagnostics.

            if memory:
                export_started = perf_counter()
                final = root/'final_assignment'
                final.mkdir(exist_ok=True)
                if feedback.engine.refreshed:
                    routes = feedback.engine.export(final)
                    private_paths = model.checkpoint_batches(root/'routing_batches')
                    manifest = builder.checkpoint(final/'contributions', private_paths)
                else:
                    private_paths = model.paths
                    feedback.engine.state.tofile(final/'travel_times.bin')
                feedback.state = final/'travel_times.bin'
                report['final_export_seconds'] = perf_counter()-export_started
                report['retained_native_buffer_bytes'] = feedback.engine.size(4)
                report['routing_storage'] = 'packed uint32 arc CSR, uint64 offsets, float64 hourly times and sparse counts in memory'
                logger.info('Final routing export/checkpoint completed in %.3fs; no intermediate route/state exports',
                            report['final_export_seconds'])
            else:
                private_paths = model.paths
            report.update(history=history, evaluations=completed + 1, expected_evaluations=completed,
                          network_iterations=len(history), routing_epochs=epochs, settings=vars(self.settings),
                          canton_evaluations=sum(epoch['canton_evaluations'] for epoch in epochs),
                          canton_corrections=canton_corrections,
                          accepted_steps=sum(epoch['accepted_steps'] for epoch in epochs),
                          total_seconds=perf_counter() - started, global_optimality_certified=False,
                          routing='periodic expected-probability assignment with hourly smoothed BPR',
                          global_certificate_scope='last fixed assignment only; no coupled congestion optimality certificate')
            final_offset = completed - epochs[-1]['expected_evaluations']
            report['best_evaluation'] += final_offset
            report['expected_diagnostics'] = {**report['expected_diagnostics'],
                                              'evaluation': report['best_evaluation']}
            report['continuation_diagnostics'] = {**report['continuation_diagnostics'],
                'evaluation': final_offset + report['continuation_diagnostics']['evaluation']}
            flow_path = root / 'network_flows.parquet'
            flows = pl.read_parquet(flow_path).join(initial_flows, on='link_id', how='left', validate='1:1')
            flows.with_columns(pl.coalesce('warmup_initial_flow', 'initial_flow').alias('initial_flow')).drop(
                'warmup_initial_flow').write_parquet(flow_path)
            pointer = {'routes': str(routes), 'batches': list(map(str, private_paths)),
                       'manifest': str(manifest), 'travel_times': str(feedback.state)}
            if memory and feedback.engine.fitted_route_parameters is not None:
                pointer['routing_parameters'] = feedback.engine.fitted_route_parameters.tolist()
                pointer['route_selection'] = 'deterministic CCH minimum generalized cost'
            (root / 'network_routing.json').write_text(json.dumps(pointer, indent=2) + '\n')
            (root / 'network_expected_calibration.json').write_text(json.dumps(report, indent=2) + '\n')
            return choices, report
        finally:
            model.clear_cache()
            model.paths = original_paths
            model._utility_overrides = original_overrides
            if memory:
                feedback.close()
