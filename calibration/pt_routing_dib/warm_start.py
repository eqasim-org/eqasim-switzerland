"""Reuse feasible evaluated points while rebuilding CMA state for changed bounds."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


def archive_identity(paths):
    """Hash the source archive, never the optimizer's untrusted pickle state."""
    digest = hashlib.sha256()
    for value in paths:
        root = Path(value).expanduser().resolve()
        digest.update(str(root).encode())
        for path in [root / 'manifest.json', root / 'targets.json', root / 'reference.parquet',
                     root / 'routing_config.xml', *sorted((root / 'evaluations').glob('*.json'))]:
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
        for path in [root / 'metadata.json', root / 'timetable.bin']:
            stat = path.stat()
            digest.update(f'{path.name}:{stat.st_size}:{stat.st_mtime_ns}'.encode())
    return digest.hexdigest()


def import_evaluations(evaluator, write_json):
    """Only identical observations, targets and routing inputs may reuse losses.

    Old infeasible candidates are excluded, never clipped and assigned an old loss.
    The prior is recomputed using the new bounds and the original default anchor.
    A fresh CMA optimizer starts from the best feasible imported training point.
    """
    root, settings = evaluator.root, evaluator.settings
    report = dict(sources=[], imported=0, infeasible=0, duplicates=0,
                  optimizer_state='Fresh CMA state under current bounds; old covariance is not reused')
    for value in settings.warm_start_paths:
        source = Path(value).expanduser().resolve()
        if source == root.resolve():
            raise ValueError('Warm-start archive must be distinct from the destination cache')
        previous = json.loads((source / 'manifest.json').read_text())
        for name in ['group_weights', 'distance_bins_km', 'bin_balance', 'minimum_observations']:
            if previous['settings'][name] != getattr(settings, name):
                raise ValueError('Warm-start target setting differs: ' + name)
        pd.testing.assert_frame_equal(pd.read_parquet(source / 'reference.parquet'), evaluator.reference, check_exact=True)
        targets = json.loads((source / 'targets.json').read_text())
        if not same_targets(targets, {split: objective.targets for split, objective in evaluator.objectives.items()}):
            raise ValueError('Warm-start target distributions or enabled metrics differ')
        if (source / 'routing_config.xml').read_bytes() != (root / 'routing_config.xml').read_bytes():
            raise ValueError('Warm-start routing configuration differs')
        old_jar = Path(previous['runtime']['jar'])
        new_jar = Path(evaluator.router.provenance['jar'])
        if file_hash(old_jar) != file_hash(new_jar):
            raise ValueError('Warm-start production Java runtime differs')
        if file_hash(source / 'timetable.bin') != file_hash(root / 'timetable.bin'):
            raise ValueError('Warm-start production timetable/geometry differs: timetable.bin')
        # Java immutable-map field order can vary between JVM processes. Compare
        # metadata values, retaining all profile/trip array order, not JSON bytes.
        if json.loads((source / 'metadata.json').read_text()) != json.loads((root / 'metadata.json').read_text()):
            raise ValueError('Warm-start production timetable/geometry differs: metadata.json')
        report['sources'].append(str(source))
        for file in sorted((source / 'evaluations').glob('*.json')):
            item = json.loads(file.read_text())
            old = item['record']
            parameters = old['parameters']
            if set(parameters) != set(settings.initial) or any(
                    not np.isfinite(value) or not settings.bounds[name][0] <= value <= settings.bounds[name][1]
                    for name, value in parameters.items()):
                report['infeasible'] += 1
                continue
            key = evaluator.key(parameters)
            if key in evaluator.memo:
                report['duplicates'] += 1
                continue
            prior = settings.prior_weight * np.mean([
                ((parameters[name]-settings.initial[name])/(settings.bounds[name][1]-settings.bounds[name][0]))**2
                for name in evaluator.active])
            record = dict(old, evaluation=len(evaluator.history), phase='warm_start',
                          objective=float(item['train']['loss']+prior), prior_loss=float(prior),
                          routing_seconds=0., objective_seconds=0., seconds=0., elapsed_seconds=0.,
                          source_cache=str(source), source_evaluation=old['evaluation'],
                          worker_diagnostics={'reused_evaluation': True})
            item['record'] = record
            write_json(root / 'evaluations' / f"{record['evaluation']:06d}.json", item)
            evaluator.history.append(record)
            evaluator.memo[key] = record
            if evaluator.best is None or record['objective'] < evaluator.best['objective']:
                evaluator.best = record
            report['imported'] += 1
    evaluator.flush_history()
    if evaluator.best is not None:
        write_json(root / 'best.json', evaluator.best)
    report['selected_parameters'] = evaluator.best['parameters'] if evaluator.best else None
    write_json(root / 'warm_start.json', report)
    return report


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def same_targets(left, right):
    """Allow reduction rounding across CPU types, retaining identical structure."""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(same_targets(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(same_targets(a, b) for a, b in zip(left, right))
    if isinstance(left, float) and isinstance(right, float):
        return bool(np.isclose(left, right, rtol=1e-12, atol=1e-14))
    return left == right


def replay_evaluations(evaluator, write_json):
    """Changed targets require actual rerouting/rescoring, never old scalar losses."""
    root, settings = evaluator.root, evaluator.settings
    started = time.perf_counter()
    candidates = {}
    report = dict(sources=[], imported=0, infeasible=0, duplicates=0,
                  optimizer_state='Fresh CMA; archived candidates rerouted under revised objective')
    for value in settings.warm_start_paths:
        source = Path(value).expanduser().resolve()
        previous = json.loads((source / 'manifest.json').read_text())
        old_reference = pd.read_parquet(source / 'reference.parquet')
        pd.testing.assert_frame_equal(old_reference, evaluator.reference[old_reference.columns], check_exact=True)
        for name in ['distance_bins_km', 'bin_balance', 'minimum_observations']:
            if previous['settings'][name] != getattr(settings, name):
                raise ValueError('Warm replay data setting differs: '+name)
        if (source/'routing_config.xml').read_bytes() != (root/'routing_config.xml').read_bytes():
            raise ValueError('Warm replay routing configuration differs')
        if file_hash(Path(previous['runtime']['jar'])) != file_hash(Path(evaluator.router.provenance['jar'])):
            raise ValueError('Warm replay Java runtime differs')
        if file_hash(source/'timetable.bin') != file_hash(root/'timetable.bin'):
            raise ValueError('Warm replay timetable differs')
        if json.loads((source/'metadata.json').read_text()) != json.loads((root/'metadata.json').read_text()):
            raise ValueError('Warm replay geometry differs')
        report['sources'].append(str(source))
        for file in sorted((source/'evaluations').glob('*.json')):
            item = json.loads(file.read_text())
            record = item['record']
            p = record['parameters']
            if set(p) != set(settings.initial) or any(not np.isfinite(v) or not settings.bounds[k][0] <= v <= settings.bounds[k][1] for k,v in p.items()):
                report['infeasible'] += 1
                continue
            key = evaluator.key(p)
            if key in candidates:
                report['duplicates'] += 1
                continue
            candidates[key] = dict(parameters=p, previous_objective=record['objective'], source=str(source), evaluation=record['evaluation'], file=str(file))
    if settings.warm_covariance:
        # These sufficient statistics contain the full distance-conditioned route
        # distributions. Recompute the current loss, including asymmetry, scales,
        # group weights and prior, without routing historical trips again.
        for candidate in candidates.values():
            point_started = time.perf_counter()
            item = json.loads(Path(candidate['file']).read_text())
            old = item['record']
            statistics = {}
            for split, objective in evaluator.objectives.items():
                saved = item[split]
                if not set(objective.targets).issubset(saved['statistics']):
                    raise ValueError('Archive lacks current in-vehicle/route statistics; reroute this archive before covariance warm startup')
                statistics[split] = objective.evaluate_statistics(saved['statistics'], saved['failure_weight_fraction'])
            prior = settings.prior_weight * np.mean([
                ((candidate['parameters'][k]-settings.initial[k])/(settings.bounds[k][1]-settings.bounds[k][0]))**2
                for k in evaluator.active])
            record = dict(old, evaluation=len(evaluator.history), phase='warm_start',
                          objective=float(statistics['train']['loss']+prior), prior_loss=float(prior),
                          train_loss=statistics['train']['loss'], validation_loss=statistics['validation']['loss'],
                          train_failure_fraction=statistics['train']['failure_weight_fraction'],
                          routing_seconds=0., objective_seconds=time.perf_counter()-point_started,
                          seconds=time.perf_counter()-point_started, elapsed_seconds=time.perf_counter()-evaluator.started,
                          worker_diagnostics={'cached_route_distributions': True},
                          source_cache=candidate['source'], source_evaluation=candidate['evaluation'])
            write_json(root/'evaluations'/f"{record['evaluation']:06d}.json", dict(record=record, **statistics))
            evaluator.history.append(record)
            evaluator.memo[evaluator.key(record['parameters'])] = record
            if evaluator.best is None or record['objective'] < evaluator.best['objective']:
                evaluator.best = record
        if not evaluator.history:
            raise ValueError('Covariance warm startup requires compatible historical evaluations')
        evaluator.flush_history()
        write_json(root/'best.json', evaluator.best)
        bank = sorted(candidates.values(), key=lambda r:r['previous_objective'])
        write_json(root/'warm_candidate_bank.json', bank)
        report.update(imported=len(evaluator.history), available_candidates=len(bank),
                      cached_import_seconds=time.perf_counter()-started,
                      selected_parameters=evaluator.best['parameters'],
                      optimizer_state='All compatible distributions rescored; full covariance fitted from archive',
                      note='No historical objective values or validation ranks reused; no historical routing calls needed.')
        write_json(root/'warm_start.json', report)
        return report
    # Save the complete feasible candidate bank for later replay/analysis. Re-evaluate
    # the requested seed plus the best archived candidates, keeping startup bounded.
    bank = sorted(candidates.values(), key=lambda r:r['previous_objective'])
    write_json(root/'warm_candidate_bank.json', bank)
    selected = bank[:max(0, settings.warm_replay_limit-1)]
    if settings.warm_start_seed:
        selected.insert(0, dict(parameters=settings.warm_start_seed, source='requested last optimum'))
    else:
        selected = bank[:settings.warm_replay_limit]
    seen = set()
    for record in selected:
        key = evaluator.key(record['parameters'])
        if key in seen:
            continue
        seen.add(key)
        evaluator(record['parameters'], phase='warm_replay')
        report['imported'] += 1
    report.update(available_candidates=len(bank), selected_candidates=selected,
                  selected_parameters=evaluator.best['parameters'] if evaluator.best else None,
                  optimizer_mean=settings.warm_start_seed,
                  note='No previous losses or covariance reused; every selected point was rerouted and rescored.')
    write_json(root/'warm_start.json', report)
    return report
