"""Calibrate rail-normalized PT preferences with persistent exact routing."""
from dataclasses import asdict
import hashlib
import json
import logging
from pathlib import Path
import pickle
import time

import cma
import numpy as np
import pandas as pd

from calibration.pt_routing_dib.settings import PREFIX, Settings, routing_parameters
from calibration.pt_routing_dib.objective import DistributionObjective, SPECS, aligned, bootstrap_loss
from calibration.pt_routing_dib.runtime import PersistentRouter, code_identity, rust_source, routing_config, input_identity as routing_input_identity
from calibration.pt_routing_dib.warm_start import archive_identity, import_evaluations, replay_evaluations
from calibration.pt_routing_dib.focused_objective import FocusedObjective
from calibration.pt_routing_dib.covariance import archive_distribution, gaussian_sampler

logger = logging.getLogger("synpp")


def configure(context):
    context.stage("calibration.pt_routing_dib.prepare_input_data")
    context.stage("matsim.runtime.eqasim")
    context.stage("matsim.runtime.java")
    context.config("pt_routing_dib_config_path", "")
    if not context.config("pt_routing_dib_config_path"):
        context.stage("matsim.config.pt", config={"calibrate_pt_routing_params": False}, alias="pt_routing_dib_config")
    context.config("random_seed")
    context.config("threads", volatile=True)
    context.config("java_memory", "50G", volatile=True)
    for name, default in asdict(Settings()).items():
        context.config(PREFIX + name, default)


def execute(context):

    # Fix the survey sample, respondent split and observable targets before fitting.

    started = time.perf_counter()
    settings = Settings.from_context(context)
    inputs = context.stage("calibration.pt_routing_dib.prepare_input_data")
    reference = pd.read_parquet(inputs["reference"])
    root = Path(context.path())
    root.mkdir(exist_ok=True)
    source = rust_source(settings, routing_config(context))
    jar = Path(context.path("matsim.runtime.eqasim")) / context.stage("matsim.runtime.eqasim")
    input_identity = hashlib.sha256(json.dumps(dict(settings=asdict(settings),
        source=code_identity(source), reference=hashlib.sha256(Path(inputs["reference"]).read_bytes()).hexdigest(),
        warm_start=archive_identity(settings.warm_start_paths),
        config=routing_input_identity(routing_config(context)),
        jar=[str(jar.resolve()), jar.stat().st_size, jar.stat().st_mtime_ns], seed=context.config("random_seed")),
        sort_keys=True).encode()).hexdigest()
    if (root / "manifest.json").exists() and any((root / "evaluations").glob("*.json")):
        previous = json.loads((root / "manifest.json").read_text())
        if previous.get("input_identity") != input_identity or not settings.resume:
            raise RuntimeError("Existing calibration inputs/settings differ; use a new Synpp working directory. Previous statistics were preserved.")
    (root / "evaluations").mkdir(exist_ok=True)
    reference.to_parquet(root / "reference.parquet", index=False)
    audit = json.loads(Path(inputs["audit"]).read_text())
    train_mask = reference.split.eq("train").to_numpy()
    active, enabled, observability = observable_parameters(reference.loc[train_mask], settings)
    objective_class = FocusedObjective if settings.objective_profile == 'pt_priorities' else DistributionObjective
    objectives = {split: objective_class(reference.loc[reference.split.eq(split)], settings, enabled)
                  for split in ("train", "validation")}
    write_json(root / "targets.json", {split: objective.targets for split, objective in objectives.items()})
    usage = reference.groupby("distance_bin").apply(lambda frame: pd.Series({
        mode: np.average(frame["used_"+mode], weights=frame.weight) for mode in ("bus", "rail", "tram", "other")}), include_groups=False)
    usage.to_csv(root / "survey_pt_usage_by_distance.csv")
    cohorts = [("all_pt", reference)]
    cohorts += [(split, reference.loc[reference.split.eq(split)]) for split in ("train", "validation")]
    distances = []
    for cohort, frame in cohorts:
        for distance_bin, subset in frame.groupby("distance_bin"):
            distances.append(dict(cohort=cohort, distance_bin=int(distance_bin), n=len(subset),
                weight=float(subset.weight.sum()), share=float(subset.weight.sum()/frame.weight.sum()),
                effective_n=float(subset.weight.sum()**2/np.square(subset.weight).sum())))
    pd.DataFrame(distances).to_csv(root / "survey_distance_distribution.csv", index=False)
    write_json(root / "data_audit.json", dict(audit, observability=observability,
        od_distance_bin_edges_km=settings.distance_bins_km, final_distance_bin="overflow",
        od_distance_role="Fixed conditioning variable; route-distance/detour distributions are fitted within OD bins"))

    # Start one worker; all candidate evaluations share its immutable timetable.

    with PersistentRouter(context, reference, settings) as router:
        if settings.objective_profile == 'pt_priorities':
            baseline = aligned(reference, router.evaluate(settings.initial, 'normalization'))
            baseline.to_parquet(root / 'normalization_routes.parquet', index=False)
            raw = objectives['train'].evaluate(baseline.loc[train_mask].reset_index(drop=True))
            scales = {k: max(v, 1e-5) for k,v in raw['unscaled_groups'].items()}
            if set(scales) != set(settings.group_weights):
                raise ValueError('Missing observed targets for one of the requested priority groups')
            for objective in objectives.values():
                objective.scales = scales
            write_json(root / 'objective_normalization.json', dict(scales=scales, parameters=settings.initial,
                training_baseline=raw, method='Fixed training-baseline loss; floor 1e-5; shared with validation'))
        identity = hashlib.sha256(json.dumps(dict(settings=asdict(settings),
            runtime={k: v for k, v in router.provenance.items() if k not in ("threads", "worker_startup")},
            reference_hash=hashlib.sha256(Path(inputs["reference"]).read_bytes()).hexdigest(),
            seed=context.config("random_seed")), sort_keys=True).encode()).hexdigest()
        manifest = dict(identity=identity, input_identity=input_identity, settings=asdict(settings), runtime=router.provenance,
            resume_context=dict(inputs=inputs, pt_config=routing_config(context),
                pt_routing_dib_config_path=context.config("pt_routing_dib_config_path"),
                java=context.stage("matsim.runtime.java"), random_seed=context.config("random_seed"),
                threads=context.config("threads"), java_memory=context.config("java_memory")),
            startup_seconds=router.startup_seconds, active_parameters=active,
            fixed_parameters={name: value for name, value in settings.initial.items() if name not in active},
            optimizer="one continuous bounded CMA-ES search with persistent mean, covariance and RNG",
            objective="survey-weighted CDF/Hellinger composite minimum distance, with sparse-bin reliability and weak prior",
            global_optimality_certified=False)
        history_path = root / "history.jsonl"
        if history_path.exists() and history_path.stat().st_size:
            previous = json.loads((root / "manifest.json").read_text())
            if previous["identity"] != identity or not settings.resume:
                raise RuntimeError("Existing calibration history has incompatible inputs/settings. Use a new Synpp working directory.")
        write_json(root / "manifest.json", manifest)
        evaluator = Evaluator(root, router, reference, objectives, active, settings, started)
        if settings.warm_start_paths and not evaluator.history:
            warm = (replay_evaluations(evaluator, write_json) if settings.objective_profile == 'pt_priorities'
                    else import_evaluations(evaluator, write_json))
            logger.info('Warm start: imported %d feasible points; rejected %d infeasible points', warm['imported'], warm['infeasible'])
            if evaluator.best is not None:
                candidate = evaluator.best['parameters']
                checked = aligned(reference, router.evaluate(candidate, 'warm_check'))
                measured = objectives['train'].evaluate(checked.loc[train_mask].reset_index(drop=True))['loss']
                write_json(root / 'warm_start_check.json', dict(archived=evaluator.best['train_loss'], rerouted=measured))
                if not np.isclose(measured, evaluator.best['train_loss'], rtol=0., atol=1e-10):
                    raise ValueError('Warm-start routing results differ; previous losses cannot be reused')
                checked.to_parquet(root / 'best_routes.parquet', index=False)
        initial_loss = evaluator(settings.initial, phase="initial")
        if evaluator.memo[evaluator.key(settings.initial)]["train_failure_fraction"] > .5:
            raise ValueError("More than half the initial training weight has no PT route. Check schedule coverage/CRS before optimizing; diagnostics are saved.")

        # Search on training distributions; validation never selects coefficients.

        optimization = optimize(evaluator, active, settings, context.config("random_seed"), root)

        # Re-evaluate the selected candidate and report uncertainty and local sensitivity.

        # The shared XML writer retains three decimals. Validate exactly those
        # deployable values rather than only the optimizer's extra precision.
        best = {name: round(value, 3) for name, value in evaluator.best["parameters"].items()}
        final_response = aligned(reference, router.evaluate(best, "final"))
        final_response.to_parquet(root / "best_routes.parquet", index=False)
        final = {}
        for split, objective in objectives.items():
            mask = reference.split.eq(split).to_numpy()
            response = final_response.loc[mask].reset_index(drop=True)
            final[split] = objective.evaluate(response)
            final[split]["bootstrap"] = bootstrap_loss(reference.loc[mask].reset_index(drop=True), response,
                settings, enabled, context.config("random_seed"), scales=getattr(objectives[split], "scales", None))
        sensitivity = []
        final_prior = settings.prior_weight * np.mean([
            ((best[name]-settings.initial[name])/(settings.bounds[name][1]-settings.bounds[name][0]))**2 for name in active])
        selected_loss = final["train"]["loss"] + final_prior
        for name in active:
            lo, hi = settings.bounds[name]
            for direction in (-1, 1):
                candidate = best.copy()
                candidate[name] = float(np.clip(best[name] + direction * .025 * (hi-lo), lo, hi))
                loss = evaluator(candidate, phase="sensitivity")
                sensitivity.append(dict(parameter=name, value=candidate[name], loss=loss,
                                        delta_from_selected=float(loss - selected_loss)))
        report = dict(parameters=best, routing_parameters=routing_parameters(best), initial_objective=initial_loss,
            selected_training_objective=optimization["best_objective"], final=final,
            exported_training_objective=float(selected_loss), export_precision_decimals=3,
            sensitivity=sensitivity, optimization=optimization, runtime=router.provenance,
            startup_seconds=router.startup_seconds, total_seconds=time.perf_counter()-started,
            global_optimality_certified=False,
            limitations=audit["limitations"] + ["Composite distribution loss is not a route-choice likelihood.",
                "Bootstrap intervals describe fit uncertainty, not coefficient confidence intervals.",
                "Finite bounded search and sensitivity probes cannot certify a global optimum."])
        write_json(root / "report.json", report)
        write_json(root / "parameters.json", routing_parameters(best))
        plot_history(evaluator.history, settings, root / "evolution.png")

    # Return the existing routing-parameter contract for optional pipeline use.

    return routing_parameters(best)


def observable_parameters(training, settings):
    enabled = set()
    counts = {}
    specs = FocusedObjective.specs if settings.objective_profile == 'pt_priorities' else SPECS
    for name in specs:
        column = "route_distance_m" if name == "detour_ratio" else "used_rail" if name == "mode_combination" else name
        observed = training[column].notna()
        if name.startswith('in_vehicle_') and name != 'in_vehicle_time_s':
            observed &= training['used_'+name.removeprefix('in_vehicle_').removesuffix('_s')].gt(0)
        count = int(observed.sum())
        counts[name] = count
        if count >= settings.minimum_observations:
            enabled.add(name)
    active = list(settings.initial)
    reasons = {}
    for parameter, metric in (("walk", "walk_time_s"), ("wait", "wait_time_s"),
                              ("bus", "used_bus"), ("tram", "used_tram"), ("other", "used_other")):
        observed = metric in enabled or (settings.objective_profile == "pt_priorities" and parameter in ("walk", "wait"))
        if metric.startswith("used_"):
            observed &= training[metric].sum() >= min(20, settings.minimum_observations)
        if not observed:
            active.remove(parameter)
            reasons[parameter] = "Insufficient observed training information; retain configured initial value"
    if not enabled or not active:
        raise ValueError("Insufficient training data for distribution calibration")
    return active, enabled, dict(valid_training_observations=counts, disabled_metrics=sorted(set(specs)-enabled),
                                fixed_reasons=reasons, rail="Fixed to -1 utility/hour to identify relative scale")


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


class Evaluator:
    def __init__(self, root, router, reference, objectives, active, settings, started):
        self.root, self.router, self.reference, self.objectives = root, router, reference, objectives
        self.active, self.settings, self.started = active, settings, started
        self.history = []
        self.memo = {}
        self.best = None
        path = root / "history.jsonl"
        if path.exists():
            # Each completed evaluation is also atomic on its own. Reconstruct the
            # append-only summary from these files, including after interruption.
            for path in sorted((root / "evaluations").glob("*.json")):
                record = json.loads(path.read_text())["record"]
                self.history.append(record)
                self.memo[self.key(record["parameters"])] = record
                if record["phase"] != "sensitivity" and (self.best is None or record["objective"] < self.best["objective"]):
                    self.best = record
            self.flush_history()

    @staticmethod
    def key(parameters):
        return tuple((name, round(value, 12)) for name, value in sorted(parameters.items()))

    def __call__(self, parameters, phase="optimization"):
        key = self.key(parameters)
        if key in self.memo:
            return self.memo[key]["objective"]
        started = time.perf_counter()
        number = len(self.history)
        response = aligned(self.reference, self.router.evaluate(parameters, number))
        response.to_parquet(self.root / f"routes_{number:06d}.parquet", index=False)
        routed = time.perf_counter()
        statistics = {split: objective.evaluate(response.loc[self.reference.split.eq(split)].reset_index(drop=True))
                      for split, objective in self.objectives.items()}
        prior = self.settings.prior_weight * np.mean([
            ((parameters[name]-self.settings.initial[name]) / (self.settings.bounds[name][1]-self.settings.bounds[name][0]))**2
            for name in self.active])
        loss = statistics["train"]["loss"] + prior
        record = dict(evaluation=number, phase=phase, parameters=parameters.copy(), objective=float(loss),
            worker_diagnostics=getattr(self.router, "last_diagnostics", {}),
            prior_loss=float(prior), train_loss=statistics["train"]["loss"], validation_loss=statistics["validation"]["loss"],
            train_failure_fraction=statistics["train"]["failure_weight_fraction"],
            routing_seconds=routed-started, objective_seconds=time.perf_counter()-routed,
            seconds=time.perf_counter()-started, elapsed_seconds=time.perf_counter()-self.started,
            timestamp_utc=pd.Timestamp.now(tz="UTC").isoformat())
        write_json(self.root / "evaluations" / f"{number:06d}.json", dict(record=record, **statistics))
        self.history.append(record)
        self.memo[key] = record
        if number == 0:
            response.to_parquet(self.root / "initial_routes.parquet", index=False)
        if phase != "sensitivity" and (self.best is None or loss < self.best["objective"]):
            self.best = record
            write_json(self.root / "best.json", record)
            response.to_parquet(self.root / "best_routes.parquet", index=False)
        with (self.root / "history.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
        self.flush_csv()
        logger.info("PT calibration %d: train %.6f, validation %.6f, routing %.2fs, best %.6f",
                    number, record["train_loss"], record["validation_loss"], record["routing_seconds"], self.best["objective"])
        return float(loss)

    def flush_history(self):
        (self.root / "history.jsonl").write_text("".join(json.dumps(row, allow_nan=False)+"\n" for row in self.history))
        self.flush_csv()

    def flush_csv(self):
        rows = [{**{name: value for name, value in row.items() if name != "parameters"}, **row["parameters"]}
                for row in self.history]
        pd.DataFrame(rows).to_csv(self.root / "evolution.csv", index=False)


def optimize(evaluator, active, settings, seed, root):
    lower = np.array([settings.bounds[name][0] for name in active])
    width = np.array([settings.bounds[name][1]-settings.bounds[name][0] for name in active])
    initial = (np.array([settings.initial[name] for name in active])-lower)/width
    if settings.warm_start_paths and evaluator.best is not None:
        initial = (np.array([evaluator.best['parameters'][name] for name in active])-lower)/width
    # Keep one population and retain the complete CMA/RNG state throughout the run.
    population = settings.population_size or max(16, 2 * (4 + int(3*np.log(len(active)))))
    if settings.restarts != 1:
        raise ValueError("Automatic restarts are disabled; set pt_routing_dib_restarts: 1")
    if settings.max_evaluations < population + 1:
        raise ValueError(f"max_evaluations must allow an initial route plus one population ({population+1})")
    if settings.warm_start_seed:
        initial = (np.array([settings.warm_start_seed[name] for name in active])-lower)/width
    state_path = root / "optimizer.pickle"
    if settings.resume and state_path.exists():
        with state_path.open("rb") as stream:
            state = pickle.load(stream)  # Local stage-owned checkpoint; never external input.
        if state.get('mode') != 'continuous_v1':
            raise ValueError('Checkpoint belongs to the old restart optimizer; preserve it and use a new working directory')
    else:
        state = dict(mode='continuous_v1', algorithm=None, evaluations=0, stops=[])
    if state['algorithm'] is None:
        random_normal = np.random.RandomState(seed+1).randn
        sigma = settings.sigma
        options = dict(bounds=[0.,1.], seed=seed+1, randn=random_normal,
            popsize=population, maxfevals=settings.max_evaluations-1,
            verbose=-9, verb_log=0, tolfun=1e-7, tolx=1e-5)
        if settings.warm_covariance:
            initial, sigma, shape = archive_distribution(evaluator, active, lower, width, sigma, root)
            options['CMA_sampler'] = gaussian_sampler(shape, random_normal)
        state['algorithm'] = cma.CMAEvolutionStrategy(initial, sigma, options)
        # Save the fully initialized sampler before any expensive routing. A
        # subsequent resume restores covariance, paths, sigma, mean and RNG exactly.
        temporary = state_path.with_suffix('.tmp')
        with temporary.open('wb') as stream:
            pickle.dump(state,stream)
        temporary.replace(state_path)
    algorithm = state['algorithm']
    termination = None
    while True:
        reasons = algorithm.stop()
        if reasons:
            state['stops'] = [dict(restart=0, reason={str(k):str(v) for k,v in reasons.items()})]
            termination = ('evaluation_budget' if 'maxfevals' in reasons else
                           'convergence_criterion' if set(reasons) & {'tolx','tolfun','tolfunhist'} else 'other_optimizer_stop')
            break
        remaining = settings.max_evaluations - 1 - state['evaluations']
        if remaining < population:
            state['stops'] = [dict(restart=0, reason='insufficient_remaining_population_budget')]
            termination = 'evaluation_budget'
            break
        candidates = algorithm.ask()
        losses = []
        for candidate in candidates:
            parameters = settings.initial.copy()
            parameters.update(zip(active, (lower+width*np.asarray(candidate)).tolist()))
            losses.append(evaluator(parameters))
        algorithm.tell(candidates, losses)
        state['evaluations'] += len(candidates)
        with (root/'generations.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(restart=0, generation=algorithm.countiter,
                population_size=len(candidates), candidate_evaluations=state['evaluations'],
                best_objective=evaluator.best['objective'], generation_min=float(min(losses)),
                generation_mean=float(np.mean(losses)), sigma=float(algorithm.sigma),
                normalized_mean=np.asarray(algorithm.mean).tolist(),
                normalized_axis_std=(algorithm.sigma*np.sqrt(np.diag(algorithm.C))).tolist()))+'\n')
        temporary = state_path.with_suffix('.tmp')
        with temporary.open('wb') as stream:
            pickle.dump(state, stream)
        temporary.replace(state_path)
    # Save the actual stopping reason as well as the final complete search state.
    temporary = state_path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        pickle.dump(state, stream)
    temporary.replace(state_path)
    return dict(candidate_evaluations=state['evaluations'], total_budget=settings.max_evaluations,
                base_population_size=population, dimensions=len(active), stops=state['stops'],
                termination=termination, automatic_restarts=False,
                best_objective=evaluator.best['objective'], best_parameters=evaluator.best['parameters'],
                selection='training distribution loss plus prior; validation excluded')


def validate(context):
    # Synpp's validation context exposes flattened configuration keys, unlike
    # execute's context which reconstructs dictionary options. Only these scalar
    # settings are needed to identify the external Rust source.
    settings = Settings(backend=context.config(PREFIX + "backend"),
                        rust_source_path=context.config(PREFIX + "rust_source_path"))
    supplied = context.config("pt_routing_dib_config_path")
    source = rust_source(settings, supplied or None)
    return [code_identity(source), routing_input_identity(supplied) if supplied else None,
            archive_identity(context.config(PREFIX + 'warm_start_paths'))]


def plot_history(history, settings, path):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    frame = pd.DataFrame([row for row in history if row["phase"] != "sensitivity"])
    figure = Figure(figsize=(11, 8), constrained_layout=True)
    FigureCanvasAgg(figure)
    loss, parameters = figure.subplots(2, 1)
    loss.plot(frame.evaluation, frame.train_loss, label="Training distribution loss")
    loss.plot(frame.evaluation, frame.validation_loss, label="Held-out distribution loss", alpha=.7)
    loss.set(xlabel="Evaluation", ylabel="Distribution loss")
    loss.legend()
    for name, (lo, hi) in settings.bounds.items():
        values = [(row[name]-lo)/(hi-lo) for row in frame.parameters]
        parameters.plot(frame.evaluation, values, label=name, alpha=.8)
    parameters.set(xlabel="Evaluation", ylabel="Coefficient position within bounds", ylim=(0, 1))
    parameters.legend(ncol=4, fontsize="small")
    figure.savefig(path, dpi=150)
