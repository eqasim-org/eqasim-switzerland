"""Joint constrained calibration using exact whole-tour expected counts."""
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
from scipy.optimize import minimize

from mode_choice.calibration.network_calibration.calibration import NetworkCalibration
from mode_choice.calibration.network_calibration.asc_scope import asc_filename, asc_description
from mode_choice.calibration.network_calibration.objective import CountObjective, ShareConstraints
from mode_choice.calibration.network_calibration.population import ExpectedPopulation
from mode_choice.calibration.network_calibration.relaxation import FlowRelaxation
from mode_choice.calibration.network_calibration.settings import NUMERICAL_TOLERANCE
from mode_choice.defaults import MODES, CALIBRATION_REFERENCE_INDEX

logger = logging.getLogger(__name__)


class EvaluationBudgetReached(Exception):
    """Internal termination that retains an already evaluated, exportable state."""


class AcceptedStepBoundaryReached(Exception):
    """Pause only after L-BFGS has completed and accepted its current line search."""


class ExpectedCalibration(NetworkCalibration):
    """Jointly fit all stations with a bounded car ASC per agent or tour.

    Exact graph covariances replace independent-trip p(1-p) approximations.
    L-BFGS-B solves adaptive-penalty subproblems; all canton/mode share
    bands are enforced together. This nonlinear parameterization is not convex.
    An independent-trip convex relaxation supplies an honest global lower bound.
    """

    def __init__(self, manifest_path, settings, canton_targets=None, *, library=None, threads=1):
        self.native = None
        if library is not None:
            from mode_choice.calibration.network_calibration.native_kernel import NativeMoments
            self.native = NativeMoments(library, threads)
        super().__init__(manifest_path, settings, canton_targets)

    def _activate_level(self, index):
        self.level_index = index
        self.level = self.manifest['h3_levels'][index]
        with np.load(self.root / 'od_hierarchy.npz', allow_pickle=False) as source:
            self.od_mapping = source[f"r{self.level['resolution']}"]
        logger.info('Expected network calibration: H3 %d, %d daily OD groups',
                    self.level['resolution'], self.level['groups'])
        if getattr(self, 'best', None) is not None:
            theta = self.best['theta']
            spatial, _ = self.population.spatial_prior(theta, self.od_mapping, self.level['groups'], self.settings.expected_spatial_prior)
            score = self.objective.evaluate(self.best['flows'])[0]+spatial
            score += .5*self.settings.expected_prior*float(theta @ theta)/len(theta)
            score += .5*self.settings.expected_canton_prior*float(np.sum(self.best['canton']**2))
            score += self.constraints.target_objective(self.best['counts'])[0]
            self.best['rank'] = (*self.best['rank'][:2], score)
            self.best['diagnostics']['expected_objective'] = score
            self.best['diagnostics']['scoring_h3_resolution'] = self.level['resolution']

    def run(self, model, directory, *, initial=None, sample=True, evaluation_offset=0, constraint_state=None,
            canton_update=False, accepted_step_limit=None, soft_evaluation_limit=None):

        # Prepare the configured ASC coordinates and a fixed-route lower bound.

        started = perf_counter()
        if tuple(Path(path).resolve() for path in model.paths) != self.paths:
            raise ValueError('Expected calibration was prepared for different tour batches')
        self.population = ExpectedPopulation(model, self.store, self.network.height, sorted(self.shares.targets), self.native)
        self.objective = CountObjective(self.network, self.settings)
        self.constraints = ShareConstraints(self.population.cantons, self.shares.targets,
                                            self.settings.canton_share_tolerance, self.settings.expected_share_penalty,
                                            self.settings.expected_canton_objective_weight)
        if constraint_state is not None:
            self.constraints.restore(constraint_state)
        self.history, self.rounds = [], []
        self.evaluation_offset = evaluation_offset
        self.accepted_step_limit, self.soft_evaluation_limit = accepted_step_limit, soft_evaluation_limit
        self.pause_reason = None
        self.accepted, self.accepted_steps = None, 0
        self.canton_evaluations, self.canton_corrections = 0, []
        self.expected_budget = self.settings.max_evaluations-int(sample)
        if self.expected_budget < 1:
            raise ValueError('Expected calibration needs a baseline evaluation and final sampling')
        self.best = self.last = None
        self.mode_coordinates = [i for i in range(len(MODES)) if i!=CALIBRATION_REFERENCE_INDEX]
        self.canton_scale = 1/np.sqrt(self.population.persons)
        theta = np.zeros(self.population.persons+len(self.population.cantons)*len(self.mode_coordinates))
        if initial is not None:
            initial = np.asarray(initial, dtype=float)
            if initial.shape != theta.shape or not np.isfinite(initial).all():
                raise ValueError('Rerouting warm start must preserve all ASC and canton coordinates')
            theta = initial.copy()
        self._activate_level(sum(evaluation_offset + 1 >= step for step in self.settings.h3_refinement_evaluations))
        if canton_update and self.population.cantons and self.expected_budget > 1:
            theta = self._canton_step(theta)
            self.expected_budget -= self.canton_evaluations
        bounds = [(-self.settings.max_person_asc,self.settings.max_person_asc)]*self.population.persons
        bounds += [(-self.settings.expected_canton_bound/self.canton_scale,self.settings.expected_canton_bound/self.canton_scale)]*(len(theta)-self.population.persons)
        bound_started = perf_counter()
        bound = FlowRelaxation(self.store, self.paths, self.objective).solve(
            self.settings.relaxation_iterations, self.settings.relaxation_tolerance)
        bound['seconds'] = perf_counter()-bound_started
        logger.info('Count relaxation lower bound %.6f; optimistic GEH coverage ceiling %.2f%%',
                    bound['lower_bound'], 100*bound['maximum_geh_fraction_from_link_envelopes'])
        if bound['maximum_geh_fraction_from_link_envelopes'] < self.settings.geh_target_fraction:
            logger.warning('Requested GEH coverage is outside the fixed-route demand envelope: optimistic ceiling %.2f%%. '
                           'All stations remain in the objective and reported scores.',
                           100*bound['maximum_geh_fraction_from_link_envelopes'])
        self.previous_violation = np.inf if constraint_state is None else constraint_state['previous_violation']
        starts = 1
        rng = np.random.default_rng(model.seed)
        try:

            # Solve smooth joint subproblems within one strict evaluation budget.

            round_index = 0
            while round_index < self.settings.expected_constraint_rounds:
                next_level = sum(evaluation_offset+self.canton_evaluations+len(self.history)+1 >= step
                                 for step in self.settings.h3_refinement_evaluations)
                if next_level > self.level_index:
                    self._activate_level(next_level)
                self.last = None
                try:
                    result = minimize(self.value_and_gradient, theta, jac=True, method='L-BFGS-B',
                                      bounds=bounds, callback=self._accept,
                                      options={'maxiter': self.settings.expected_inner_iterations,
                                               'maxfun': self.expected_budget-len(self.history),
                                               'gtol': self.settings.expected_gradient_tolerance,
                                               'ftol': 1e-12, 'maxcor': 8,
                                               'maxls': self.settings.expected_max_line_search})
                    theta, counts = self.accepted['point'].copy(), self.accepted['counts']
                    violation = self.constraints.evaluate(counts)[3]
                    self.rounds.append({'round': round_index+1, 'evaluations': len(self.history),
                                        'optimizer_success': bool(result.success), 'message': str(result.message),
                                        'share_violation': violation, 'penalty': self.constraints.penalty})
                    if self.best['diagnostics']['expected_converged']:
                        break
                    if result.success and violation <= NUMERICAL_TOLERANCE:
                        if starts < self.settings.expected_starts:
                            for path, selected in self.population.slices.items():
                                observed = np.unique(self.store.read(path)['person_link_rows'])
                                view = theta[selected]
                                view[observed] += rng.normal(0., self.settings.expected_restart_scale, len(observed))
                            np.clip(theta[:self.population.persons], -self.settings.max_person_asc,
                                    self.settings.max_person_asc, out=theta[:self.population.persons])
                            starts += 1
                            logger.info('Expected network calibration: deterministic restart %d/%d', starts, self.settings.expected_starts)
                        else:
                            break
                    self._update_constraints()
                    round_index += 1
                    if len(self.history) >= self.expected_budget:
                        break
                except AcceptedStepBoundaryReached:
                    theta = self.accepted['point'].copy()
                    if self.pause_reason == 'spatial_refinement':
                        self._activate_level(sum(evaluation_offset+self.canton_evaluations+len(self.history)+1 >= step
                                                 for step in self.settings.h3_refinement_evaluations))
                        self.pause_reason = None
                        continue
                    self._update_constraints()
                    break
                except EvaluationBudgetReached:
                    self.pause_reason = 'overall_evaluation_budget'
                    self._update_constraints()
                    break

            # Sample once from the same model and report realized counts separately.

            if self.best is None:
                raise RuntimeError('Expected calibration produced no evaluated state')
            self.constraint_state = {**self.constraints.snapshot(), 'previous_violation': self.previous_violation}
            self.bound, self.started, self.starts = bound, started, starts
            logger.info('Expected calibration retained evaluation %d for output; latest accepted evaluation %d '
                        'continues after rerouting (%d accepted steps)', self.best['diagnostics']['evaluation'],
                        self.accepted['diagnostics']['evaluation'], self.accepted_steps)
            if not sample:
                return None, {'method': 'expected', 'evaluations': len(self.history)+self.canton_evaluations,
                              'expected_evaluations': len(self.history)+self.canton_evaluations, 'history': self.history,
                              'canton_evaluations': self.canton_evaluations, 'canton_corrections': self.canton_corrections,
                              'expected_diagnostics': self.best['diagnostics'], 'relaxation': bound,
                              'accepted_steps': self.accepted_steps,
                              'pause_reason': self.pause_reason,
                              'continuation_diagnostics': self.accepted['diagnostics'], 'settings': vars(self.settings)}
            return self.sample_population(model, directory)
        finally:
            self._active_path, self._active_arrays = None, None
            self.store.clear()

    def sample_population(self, model, directory):
        """Sample/export once after the caller decides that alternating calibration is finished."""
        theta = self.best['theta']
        for path, selected in self.population.slices.items():
            self.offsets[path] = theta[selected].copy()
        self.flows.reset()
        self.fine_selected.fill(0.)
        self.collect_flows = True
        self.shares.offsets = {name:self.best['canton'][i].copy() for i,name in enumerate(self.population.cantons)}
        choices = model.run(batch_adjustments=self,canton_deltas=self.shares.offsets or None)
        final = self.flows.result()+self.background
        diagnostics, _, _ = self._errors(final, final-self.background+self.background_pcu)
        diagnostics.update(self.objective.evaluate(final-self.background)[2])
        canton_error = self.shares.error(model.last_canton_counts)
        diagnostics['max_canton_share_error'] = canton_error
        diagnostics['converged'] &= canton_error <= self.settings.canton_share_tolerance
        self._export(directory, self.initial_daily, final)
        expected_daily = self.best['flows']+self.background
        path = Path(directory)/'network_flows.parquet'
        exported = pl.read_parquet(path).with_columns(
            pl.Series('expected_flow', expected_daily/self.divisor),
            pl.Series('expected_daily_vehicles', expected_daily))
        exported.write_parquet(path)
        primal, _, _ = self.objective.evaluate(self.best['flows'])
        spatial, _ = self.population.spatial_prior(theta, self.od_mapping, self.level['groups'], self.settings.expected_spatial_prior)
        primal += .5*self.settings.expected_prior*float(theta @ theta)/len(theta)+spatial
        primal += .5*self.settings.expected_canton_prior*float(np.sum(self.best['canton']**2))
        primal += self.constraints.target_objective(self.best['counts'])[0]
        gap = max(0., primal-self.bound['lower_bound'])
        expected = self.best['diagnostics']
        report = {'method': 'expected', 'converged': bool(diagnostics['converged']),
                  'expectation_backend': 'numpy' if self.native is None else 'cpp',
                  'evaluations': len(self.history)+self.canton_evaluations+1,
                  'expected_evaluations': len(self.history)+self.canton_evaluations,
                  'network_iterations': len(self.history), 'canton_evaluations': self.canton_evaluations,
                  'final_sampling_evaluations': 1,
                  'best_evaluation': expected['evaluation'], 'history': self.history,
                  'stop_reason': 'tolerance' if diagnostics['converged'] else 'budget_or_stationary_point',
                  'expected_diagnostics': expected, 'realized_diagnostics': diagnostics,
                  'constraint_rounds': self.rounds, 'relaxation': self.bound, 'primal_objective': primal,
                  'accepted_steps': self.accepted_steps, 'continuation_diagnostics': self.accepted['diagnostics'],
                  'starts_attempted': self.starts,
                  'global_lower_bound': self.bound['lower_bound'], 'global_optimality_gap': gap,
                  'global_optimality_certified': bool(expected['max_canton_share_error'] <= self.settings.canton_share_tolerance
                                                    and gap <= self.settings.relaxation_tolerance),
                  'global_certificate_scope': 'expected-flow objective, fixed routes and active H3 prior; excludes sampled counts and congestion equilibrium',
                  'routing': 'fixed itineraries; bound and optimum claims apply to this assignment only',
                  'initial_flow_basis': 'expected flows after mixed calibration',
                  'personal_asc_scope': asc_description(self.settings.asc_scope),
                  'asc_scope': self.settings.asc_scope,
                  'personal_asc_file': asc_filename(self.settings.asc_scope), 'flow_file': 'network_flows.parquet',
                  'initialization_seconds': self.initialization_seconds,
                  'total_seconds': perf_counter()-self.started+self.initialization_seconds,
                  'settings': vars(self.settings),
                  'canton_asc_adjustments': {name:values.tolist() for name,values in self.shares.offsets.items()},
                  'canton_corrections': self.canton_corrections,
                  'preparation': {key:value for key,value in self.manifest.items() if key!='batches'}}
        (Path(directory)/'network_expected_calibration.json').write_text(json.dumps(report, indent=2)+'\n')
        logger.info('Expected network calibration: %d joint evaluations, %d canton passes plus one sampled population; expected GEH %.2f%%, '
                    'realized GEH %.2f%%, global lower bound %.6f, primal %.6f, certified=%s', len(self.history),
                    self.canton_evaluations,
                    100*expected['geh_below_threshold_fraction'], 100*diagnostics['geh_below_threshold_fraction'],
                    self.bound['lower_bound'], primal, report['global_optimality_certified'])
        return choices, report

    def value_and_gradient(self, point):
        if self.last is not None and np.array_equal(point, self.last['point']):
            return self.last['value'], self.last['gradient']
        if len(self.history) >= self.expected_budget:
            raise EvaluationBudgetReached()
        started = perf_counter()
        theta = point[:self.population.persons]
        canton = np.zeros((len(self.population.cantons),len(MODES)))
        canton[:,self.mode_coordinates] = point[self.population.persons:].reshape(-1,len(self.mode_coordinates))*self.canton_scale
        regularize = self.settings.expected_spatial_prior > 0
        flows, counts = self.population.forward(theta, mapping=self.od_mapping if regularize else None,
                                                 groups=self.level['groups'],canton_offsets=canton if len(canton) else None)
        if not self.history:
            self.initial_daily = flows+self.background
        loss, flow_gradient, diagnostics = self.objective.evaluate(flows)
        count_objective = loss
        share_loss, share_gradient, share_error, violation = self.constraints.evaluate(counts)
        canton_objective, canton_objective_gradient = self.constraints.target_objective(counts)
        share_gradient += canton_objective_gradient
        spatial, means = self.population.spatial_value(self.settings.expected_spatial_prior) if regularize else (0.,None)
        prior = .5*self.settings.expected_prior*float(theta @ theta)/len(theta)
        prior += .5*self.settings.expected_canton_prior*float(np.sum(canton**2))
        gradient,canton_gradient = self.population.reverse(theta, flow_gradient, share_gradient,
                     spatial=(self.od_mapping,means,self.settings.expected_spatial_prior) if regularize else None,
                     canton_offsets=canton if len(canton) else None,return_canton=True)
        gradient += self.settings.expected_prior*theta/len(theta)
        gradient = np.r_[gradient,((canton_gradient+self.settings.expected_canton_prior*canton)[:,self.mode_coordinates]*self.canton_scale).ravel()]
        # Per-person scaling keeps optimizer tolerances meaningful at national size.
        value = float(len(theta)*(loss+share_loss+canton_objective+prior+spatial))
        gradient *= len(theta)
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            raise ValueError('Nonfinite expected calibration objective or gradient')
        diagnostics.update(evaluation=len(self.history)+getattr(self, 'canton_evaluations', 0)+1,
                           expected_objective=count_objective+canton_objective+prior+spatial,
                           canton_objective=canton_objective, share_constraint_loss=share_loss,
                           augmented_objective=value/len(theta), accepted_step=False,
                           max_canton_share_error=share_error, share_violation=violation,
                           h3_resolution=self.level['resolution'], gradient_inf=float(np.max(np.abs(gradient))),
                           scoring_h3_resolution=self.level['resolution'],
                           bound_fraction=float(np.mean(np.abs(theta) >= self.settings.max_person_asc-1e-8)),
                           seconds=perf_counter()-started)
        diagnostics['expected_converged'] = bool(diagnostics['geh_below_threshold_fraction'] >= self.settings.geh_target_fraction
            and violation <= NUMERICAL_TOLERANCE and (self.settings.capacity_penalty == 0
                                      or diagnostics['maximum_capacity_ratio'] <= 1+self.settings.capacity_tolerance))
        diagnostics['converged'] = diagnostics['expected_converged']
        self.history.append(diagnostics)
        rank = (violation > NUMERICAL_TOLERANCE, violation if violation > NUMERICAL_TOLERANCE else 0., diagnostics['expected_objective'])
        saved_point = point.copy()
        self.last = {'theta': saved_point[:self.population.persons], 'point': saved_point, 'canton': canton,
                     'counts': counts, 'flows': flows, 'diagnostics': diagnostics,
                     'rank': rank, 'gradient': gradient, 'value': value}
        if self.best is None or rank < self.best['rank']:
            self.best = {key: value for key, value in self.last.items() if key not in ('gradient', 'value')}
            self.best['diagnostics'] = diagnostics.copy()
        if getattr(self, 'accepted', None) is None or np.array_equal(point, self.accepted['point']):
            self.accepted = {key: value for key, value in self.last.items() if key not in ('gradient', 'value')}
        logger.info('Expected network calibration %d/%d H3=%d: GEH %.2f%% loss=%.6f canton_error=%.6f '
                    'violation=%.6f gradient=%.4g at_bounds=%.2f%%; %.3fs', diagnostics['evaluation'],
                    self.settings.max_evaluations, self.level['resolution'],
                    100*diagnostics['geh_below_threshold_fraction'], diagnostics['expected_objective'], share_error,
                    violation, diagnostics['gradient_inf'], 100*diagnostics['bound_fraction'], diagnostics['seconds'])
        return value, gradient

    def _accept(self, point):
        """Keep accepted L-BFGS steps; line-search trials never become warm starts."""
        if self.last is None or not np.array_equal(point, self.last['point']):
            raise RuntimeError('Optimizer accepted a point without matching evaluated state')
        self.accepted = {key: value for key, value in self.last.items() if key not in ('gradient', 'value')}
        self.accepted_steps += 1
        self.accepted['diagnostics']['accepted_step'] = True
        diagnostics = self.accepted['diagnostics']
        logger.info('Expected network accepted step %d at evaluation %d: GEH %.2f%% canton_error=%.6f '
                    'canton_objective=%.6f', self.accepted_steps, diagnostics['evaluation'],
                    100*diagnostics['geh_below_threshold_fraction'], diagnostics['max_canton_share_error'],
                    diagnostics['canton_objective'])
        if self.accepted_step_limit is not None and self.accepted_steps >= self.accepted_step_limit:
            self.pause_reason = 'routing_accepted_steps'
        elif (self.soft_evaluation_limit is not None
              and len(self.history)+self.canton_evaluations >= self.soft_evaluation_limit):
            self.pause_reason = 'warmup_completed_step'
        elif sum(self.evaluation_offset+self.canton_evaluations+len(self.history)+1 >= step
                 for step in self.settings.h3_refinement_evaluations) > self.level_index:
            self.pause_reason = 'spatial_refinement'
        if self.pause_reason:
            raise AcceptedStepBoundaryReached()

    def _update_constraints(self):
        """Advance directional weights using the latest accepted share errors."""
        if self.accepted is None:
            return
        counts = self.accepted['counts']
        violation = self.constraints.evaluate(counts)[3]
        self.constraints.update(counts)
        if self.accepted_steps and violation > NUMERICAL_TOLERANCE and violation > .5*self.previous_violation:
            self.constraints.penalty *= self.settings.expected_penalty_growth
        self.previous_violation = violation

    def _canton_step(self, point):
        """Read post-routing expected shares once; change only canton coordinates."""
        from mode_choice.calibration.network_calibration.rerouting.cantons import CantonStep

        started = perf_counter()
        cantons = np.zeros((len(self.population.cantons), len(MODES)))
        cantons[:, self.mode_coordinates] = point[self.population.persons:].reshape(-1, len(self.mode_coordinates))*self.canton_scale
        _, counts = self.population.forward(point[:self.population.persons], canton_offsets=cantons)
        updated, report = CantonStep(self.population.cantons, self.shares.targets,
                                    self.settings.canton_share_tolerance, self.settings.expected_canton_bound).apply(counts, cantons)
        result = point.copy()
        result[self.population.persons:] = (updated[:, self.mode_coordinates]/self.canton_scale).ravel()
        self.canton_evaluations = 1
        self.canton_corrections.append({**report, 'evaluation': 1, 'evaluations': 1,
            'seconds': perf_counter()-started, 'share_basis': 'exact post-routing tour probabilities',
            'share_error_basis': 'before the single update; next joint evaluation measures its result'})
        logger.info('Post-routing canton pass: one update, %d cantons outside %.4f tolerance; '
                    'maximum share error before=%.6f; %.3fs', len(report['updated_cantons']),
                    self.settings.canton_share_tolerance, report['max_share_error_before'], perf_counter()-started)
        return result
