"""Replay branch defaults and a frozen calibration best, saving a standalone report."""
import argparse
import ast
import base64
from dataclasses import fields
import hashlib
import html
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from calibration.pt_routing_dib.calibrate import observable_parameters
from calibration.pt_routing_dib.objective import aligned, DistributionObjective
from calibration.pt_routing_dib.focused_objective import FocusedObjective
from calibration.pt_routing_dib.settings import Settings


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def wait(process, path):
    start = time.monotonic()
    while not path.exists():
        if process.poll() is not None:
            raise RuntimeError(f'Worker exited ({process.returncode}); see worker.log')
        if time.monotonic() - start > 3600:
            raise TimeoutError(str(path))
        time.sleep(.2)


def snapshot_evaluations(source, root):
    """Freeze the compact history, retrying if a live writer changes the file."""
    history = source/'history.jsonl'
    for attempt in range(20):
        before = history.stat()
        content = history.read_text()
        after = history.stat()
        if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size) or not content.endswith('\n'):
            time.sleep(.1)
            continue
        try:
            records = [json.loads(line) for line in content.splitlines() if line.strip()]
            break
        except json.JSONDecodeError:
            time.sleep(.1)
    else:
        raise RuntimeError('Could not take a consistent calibration history snapshot')
    if not records:
        raise ValueError('Calibration has no completed evaluations to compare')
    best = min((r for r in records if r['phase'] != 'sensitivity'), key=lambda r:r['objective'])
    fields = ['evaluation','phase','parameters','objective','train_loss','validation_loss','timestamp_utc']
    (root/'history_snapshot.jsonl').write_text(''.join(json.dumps({k:r[k] for k in fields if k in r})+'\n' for r in records))
    generations = []
    path = source/'generations.jsonl'
    if path.exists():
        lines = path.read_text().splitlines()
        for i,line in enumerate(lines):
            try:
                generations.append(json.loads(line))
            except json.JSONDecodeError:
                if i != len(lines)-1:
                    raise
    completed = sum(r['phase']=='optimization' for r in records)
    generations = [g for g in generations if g['candidate_evaluations'] <= completed]
    (root/'generations_snapshot.jsonl').write_text(''.join(json.dumps(g)+'\n' for g in generations))
    write_json(root/'best_snapshot.json',best)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('default_source', type=Path, help='GitHub fetch_file structuredContent JSON')
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--use-exported', action='store_true', help='Replay final three-decimal parameters.json')
    args = parser.parse_args()
    if not 1 <= args.threads <= len(os.sched_getaffinity(0)):
        raise ValueError('Routing threads must fit this terminal CPU affinity')
    source = args.cache.resolve()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    branch = json.loads(args.default_source.read_text())
    tree = ast.parse(branch['content'])
    assignment = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'params' for t in n.targets)
                      and isinstance(n.value, ast.Dict))
    defaults = ast.literal_eval(assignment.value)
    if defaults['travelTimeRail_u_h'] != -1 or defaults['perTransfer_u'] != 0:
        raise ValueError('Worker expects rail-normalized costs and zero generic transfer penalty')
    if defaults['travelTimeSubway_u_h'] != defaults['travelTimeTram_u_h']:
        raise ValueError('Worker combines subway and tram coefficients')
    mapping = dict(bus='travelTimeBus_u_h', tram='travelTimeTram_u_h', other='travelTimeOther_u_h',
                   walk='walkTime_u_h', wait='waitTime_u_h')
    default_parameters = {k: -defaults[v] for k, v in mapping.items()}
    default_parameters.update({k: defaults['raptorPenalties:' + k]
                              for k in ['transfer_rail', 'transfer_intermodal', 'transfer_other']})
    best = snapshot_evaluations(source, root)
    candidates = dict(default=default_parameters, best=best['parameters'])
    if args.use_exported:
        exported = json.loads((source/'parameters.json').read_text())
        candidates['best'] = {k:-exported[v] for k,v in mapping.items()}
        candidates['best'].update({k:exported['raptorPenalties:'+k] for k in default_parameters if k.startswith('transfer_')})
    manifest = json.loads((source / 'manifest.json').read_text())
    settings = Settings(**{f.name: manifest['settings'].get(f.name, getattr(Settings(), f.name)) for f in fields(Settings)})
    reference = pd.read_parquet(source / 'reference.parquet')
    _, enabled, _ = observable_parameters(reference.loc[reference.split.eq('train')], settings)
    objective_class = FocusedObjective if settings.objective_profile == 'pt_priorities' else DistributionObjective
    objectives = {split: objective_class(reference.loc[reference.split.eq(split)], settings, enabled)
                  for split in ['train', 'validation']}
    if settings.objective_profile == 'pt_priorities':
        normalization = json.loads((source/'objective_normalization.json').read_text())
        for objective in objectives.values():
            objective.scales = normalization['scales']
        write_json(root/'objective_normalization.json', normalization)
    for name in ['timetable.bin', 'metadata.json', 'requests.json', 'cost_floor.json']:
        (root / name).symlink_to(source / name)
    floor = json.loads((root / 'cost_floor.json').read_text())
    assert all(v >= floor[k] for p in candidates.values() for k, v in p.items())
    binary = source / 'rust_worker/target/release/pt-routing-dib-worker'
    provenance = dict(source_cache=str(source), default_source=branch,
                      best_at_start=best, parameters=candidates, threads=args.threads,
                      worker_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                      started_utc=pd.Timestamp.now(tz='UTC').isoformat(), observations=len(reference),
                      exported=args.use_exported, completed=(source/'report.json').exists(),
                      objective_profile=settings.objective_profile, group_weights=settings.group_weights,
                      note='Frozen best selected on training objective; final exported precision' if args.use_exported else 'Frozen best at search precision')
    write_json(root / 'provenance.json', provenance)
    reference.to_parquet(root / 'survey.parquet', index=False)
    env = os.environ.copy()
    env.update(RAYON_NUM_THREADS=str(args.threads), MALLOC_ARENA_MAX='2', MALLOC_TRIM_THRESHOLD_='131072')
    results = dict(survey=reference)
    losses = {}
    with (root / 'worker.log').open('w') as log:
        process = subprocess.Popen([str(binary), str(root), str(args.threads)], env=env,
                                   stdin=subprocess.PIPE, text=True, stdout=log, stderr=log)
        try:
            wait(process, root / 'ready.json')
            print(f'Worker ready: {len(reference)} trips, {args.threads} threads', flush=True)
            for label, parameters in candidates.items():
                start = time.monotonic()
                output = root / f'{label}_response.json'
                process.stdin.write(json.dumps(dict(parameters=parameters, output=str(output))) + '\n')
                process.stdin.flush()
                wait(process, output)
                response = json.loads(output.read_text())
                if 'error' in response:
                    raise RuntimeError(response['error'])
                frame = aligned(reference, pd.DataFrame(response['results']))
                frame.to_parquet(root / f'{label}_routes.parquet', index=False)
                results[label] = frame
                losses[label] = {split: obj.evaluate(frame.loc[reference.split.eq(split)].reset_index(drop=True))
                                 for split, obj in objectives.items()}
                write_json(root / f'{label}_loss.json', losses[label])
                print(f'{label}: {time.monotonic()-start:.1f}s; train={losses[label]["train"]["loss"]:.8f}; '
                      f'validation={losses[label]["validation"]["loss"]:.8f}', flush=True)
        finally:
            process.stdin.close()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=10)
    actual = losses['best']['train']['loss']
    expected = (json.loads((source/'report.json').read_text())['final']['train']['loss']
                if args.use_exported else best['train_loss'])
    write_json(root/'replay_check.json', dict(expected=expected, actual=actual, exported=args.use_exported))
    if not np.isclose(actual, expected, rtol=0, atol=1e-10):
        raise ValueError('Replayed best does not match its archived loss')
    report(root, reference, results, losses, provenance, settings)
    print(f'Report saved: {root / "report.html"}', flush=True)


def report(root, reference, results, losses, provenance, settings):
    trip_columns = ['success', 'transfers', 'rail_transfers', 'intermodal_transfers', 'other_transfers',
                    'used_bus', 'used_rail', 'used_tram', 'used_other', 'route_distance_m',
                    'total_time_s', 'access_distance_m', 'egress_distance_m', 'walk_time_s', 'wait_time_s']
    vehicle_columns = [name for name in ['in_vehicle_time_s', 'in_vehicle_bus_s', 'in_vehicle_rail_s',
                      'in_vehicle_tram_s', 'in_vehicle_other_s'] if all(name in f for f in results.values())]
    trip_columns += vehicle_columns
    identifiers = ['request_index', 'person_id', 'trip_index', 'split', 'distance_bin', 'od_distance_m', 'weight']
    trips = pd.concat([reference[identifiers].reset_index(drop=True)] + [
        frame[trip_columns].reset_index(drop=True).add_prefix(name + '_') for name, frame in results.items()], axis=1)
    trips.to_parquet(root / 'trip_comparison.parquet', index=False)
    trips.to_csv(root / 'trip_comparison.csv.gz', index=False)
    edges = settings.distance_bins_km
    labels = [f'{a:g}–{b:g} km' for a, b in zip(edges, edges[1:])] + [f'≥{edges[-1]:g} km']
    rows = []
    for cohort in ['all', 'train', 'validation']:
        cohort_mask = np.ones(len(reference), bool) if cohort == 'all' else reference.split.eq(cohort).to_numpy()
        for distance_bin in [-1, *sorted(reference.distance_bin.unique())]:
            mask = cohort_mask & (True if distance_bin == -1 else reference.distance_bin.eq(distance_bin).to_numpy())
            for name, frame in results.items():
                w = reference.loc[mask, 'weight'].to_numpy()
                success = frame.loc[mask, 'success'].to_numpy(bool)
                row = dict(cohort=cohort, distance_bin=int(distance_bin),
                           distance='All distances' if distance_bin == -1 else labels[distance_bin],
                           scenario=name, n=int(mask.sum()), survey_weight=float(w.sum()),
                           failure_pct=float(100*np.average(~success, weights=w)))
                for metric in ['transfers', 'rail_transfers', 'intermodal_transfers', 'other_transfers',
                               'total_time_s', 'route_distance_m', 'access_distance_m', 'egress_distance_m',
                               'walk_time_s', 'wait_time_s', 'used_bus', 'used_rail', 'used_tram', 'used_other', *vehicle_columns]:
                    v = frame.loc[mask, metric].to_numpy(float)
                    valid = success & np.isfinite(v)
                    row[metric] = float(np.average(v[valid], weights=w[valid])) if valid.any() else np.nan
                for mode in ['rail', 'bus', 'tram', 'other']:
                    metric = 'in_vehicle_'+mode+'_s'
                    if metric in vehicle_columns:
                        v = frame.loc[mask, metric].to_numpy(float)
                        valid = success & np.isfinite(v) & frame.loc[mask, 'used_'+mode].gt(0).to_numpy()
                        row[metric+'_conditional'] = float(np.average(v[valid], weights=w[valid])) if valid.any() else np.nan
                transfer = frame.loc[mask, 'transfers'].to_numpy(float)
                valid = success & np.isfinite(transfer)
                for number in range(4):
                    indicator = transfer >= 3 if number == 3 else transfer == number
                    row[f'transfers_{number}_pct'] = (float(100*np.average(indicator[valid], weights=w[valid]))
                                                        if valid.any() else np.nan)
                rows.append(row)
    stats = pd.DataFrame(rows)
    stats.to_csv(root / 'metrics.csv', index=False)
    comparison = []
    all_rows = stats.loc[stats.cohort.eq('all')]
    metrics = [('transfers','Transfers/trip',1),('rail_transfers','Rail–rail transfers/trip',1),
            ('intermodal_transfers','Intermodal transfers/trip',1),('other_transfers','Other transfers/trip',1),
            ('transfers_0_pct','No transfer (%)',1),('transfers_1_pct','One transfer (%)',1),
            ('transfers_2_pct','Two transfers (%)',1),('transfers_3_pct','Three or more transfers (%)',1),
            ('used_bus','Trips using bus (%)',100),('used_rail','Trips using train (%)',100),
            ('used_tram','Trips using tram/subway (%)',100),('used_other','Trips using other PT (%)',100),
            ('failure_pct','No PT route (%)',1),('total_time_s','Journey duration (min)',1/60),
            ('route_distance_m','Route distance (km)',.001),('access_distance_m','Access distance (m)',1),
            ('egress_distance_m','Egress distance (m)',1),('walk_time_s','Walking (min)',1/60),
            ('wait_time_s','Waiting (min)',1/60)]
    if vehicle_columns:
        metrics += [('in_vehicle_time_s','In-vehicle time per PT trip (min)',1/60)]
        metrics += [('in_vehicle_'+mode+'_s_conditional',label+' in-vehicle time when used (min)',1/60)
                    for mode,label in [('rail','Train'),('bus','Bus'),('tram','Tram/subway'),('other','Other PT')]]
    for metric, title, scale in metrics:
        item = dict(Metric=title)
        for name, column in [('survey','Survey'),('default','Branch defaults'),('best','Calibrated')]:
            item[column] = float(all_rows.loc[all_rows.distance_bin.eq(-1) & all_rows.scenario.eq(name), metric].iloc[0]*scale)
        item['Change'] = item['Calibrated'] - item['Branch defaults']
        comparison.append(item)
    overall = pd.DataFrame(comparison)
    overall.to_csv(root / 'overall_comparison.csv', index=False)
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    figure = Figure(figsize=(13, 9), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2).ravel()
    bins = sorted(reference.distance_bin.unique())
    x = np.arange(len(bins))
    for ax, (metric, title, scale) in zip(axes, [('transfers','Mean transfers per trip',1),
            ('used_bus','Trips using bus (%)',100),('used_rail','Trips using train (%)',100),
            ('used_tram','Trips using tram/subway (%)',100)]):
        for offset, scenario, label, color in [(-.25,'survey','Survey','#222222'),
                (0,'default','Branch defaults','#8797a8'),(.25,'best','Calibrated','#008477')]:
            data = all_rows.loc[all_rows.scenario.eq(scenario) & all_rows.distance_bin.ge(0)].sort_values('distance_bin')
            ax.bar(x+offset, data[metric]*scale, width=.24, label=label, color=color)
        ax.set(title=title, xticks=x, xticklabels=[labels[b] for b in bins])
        ax.tick_params(axis='x', labelrotation=25)
        ax.grid(axis='y', alpha=.2)
    axes[0].legend()
    figure.savefig(root / 'distance_comparison.png', dpi=150)
    image = base64.b64encode((root / 'distance_comparison.png').read_bytes()).decode()
    vehicle_image = None
    vehicle_cdf_image = None
    if vehicle_columns:
        figure = Figure(figsize=(13, 9), layout='constrained')
        FigureCanvasAgg(figure)
        axes = figure.subplots(2, 2).ravel()
        for ax, (metric, title) in zip(axes, [('in_vehicle_time_s','In-vehicle time per PT trip (min)'),
                ('in_vehicle_rail_s_conditional','Train riding time when used (min)'),
                ('in_vehicle_bus_s_conditional','Bus riding time when used (min)'),
                ('in_vehicle_tram_s_conditional','Tram/subway riding time when used (min)')]):
            for offset, scenario, label, color in [(-.25,'survey','Survey','#222222'),
                    (0,'default','Branch defaults','#8797a8'),(.25,'best','Calibrated','#008477')]:
                data = all_rows.loc[all_rows.scenario.eq(scenario) & all_rows.distance_bin.ge(0)].sort_values('distance_bin')
                ax.bar(x+offset, data[metric]/60, width=.24, label=label, color=color)
            ax.set(title=title, xticks=x, xticklabels=[labels[b] for b in bins])
            ax.tick_params(axis='x', labelrotation=25)
            ax.grid(axis='y', alpha=.2)
        axes[0].legend()
        figure.savefig(root/'in_vehicle_comparison.png', dpi=150)
        vehicle_image = base64.b64encode((root/'in_vehicle_comparison.png').read_bytes()).decode()
        figure = Figure(figsize=(15, 8), layout='constrained')
        FigureCanvasAgg(figure)
        axes = figure.subplots(2, 4).ravel()
        for ax, distance_bin in zip(axes, [-1, *bins]):
            mask = np.ones(len(reference), bool) if distance_bin == -1 else reference.distance_bin.eq(distance_bin).to_numpy()
            maximum = 15.
            for scenario, label, color in [('survey','Survey','#222222'),('default','Defaults','#8797a8'),('best','Calibrated','#008477')]:
                frame = results[scenario]
                values = frame.loc[mask, 'in_vehicle_time_s'].to_numpy(float)/60
                weights = reference.loc[mask, 'weight'].to_numpy(float)
                valid = frame.loc[mask, 'success'].to_numpy(bool) & np.isfinite(values)
                values, weights = values[valid], weights[valid]
                if not len(values):
                    continue
                order = np.argsort(values)
                values, weights = values[order], weights[order]
                cdf = np.cumsum(weights)/weights.sum()
                maximum = max(maximum, values[np.searchsorted(cdf,.99)])
                ax.step(np.r_[0,values], np.r_[0,cdf], where='post', label=label, color=color)
            ax.set(title='All distances' if distance_bin == -1 else labels[distance_bin],
                   xlabel='In-vehicle minutes', ylabel='Cumulative share', ylim=(0,1), xlim=(0,maximum*1.05))
            ax.grid(alpha=.2)
        axes[0].legend()
        figure.savefig(root/'in_vehicle_distributions.png', dpi=150)
        vehicle_cdf_image = base64.b64encode((root/'in_vehicle_distributions.png').read_bytes()).decode()
    def table(frame):
        return frame.to_html(index=False, float_format=lambda v: f'{v:.3f}', border=0)
    loss_rows = []
    for label, values in losses.items():
        for split, value in values.items():
            loss_rows.append(dict(Scenario=label, Split=split, Loss=value['loss'], FailurePenalty=value.get('failure_penalty',0.), **value['groups']))
    loss_frame = pd.DataFrame(loss_rows)
    loss_frame.to_csv(root / 'objective_comparison.csv', index=False)
    parameter_rows = [dict(Parameter=k, Default=provenance['parameters']['default'][k], Best=v)
                      for k,v in provenance['parameters']['best'].items()]
    summary = []
    for split in ['train', 'validation']:
        initial, selected = losses['default'][split]['loss'], losses['best'][split]['loss']
        summary.append(f'{split.capitalize()} distribution loss: <strong>{initial:.7f} → {selected:.7f}</strong> '
                       f'({100*(initial-selected)/initial:.1f}% reduction).')
    improved, worsened = [], []
    for group, value in losses['default']['train']['groups'].items():
        change = 100*(losses['best']['train']['groups'][group]/value-1)
        (improved if change <= 0 else worsened).append(group.replace('_', '/') + f' ({change:+.0f}%)')
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>PT routing comparison</title>',
        '<style>body{font:16px system-ui;max-width:1200px;margin:40px auto;padding:0 20px;color:#172b37}'
        'table{border-collapse:collapse;width:100%;margin:18px 0 30px;font-size:14px}th,td{padding:9px;text-align:right;'
        'border-bottom:1px solid #ddd}th:first-child,td:first-child{text-align:left}th{background:#edf4f5}'
        'img{width:100%}p{line-height:1.6}.note{background:#edf4f5;padding:16px}h2{margin-top:36px}</style>',
        '<h1>PT routing: branch defaults versus calibrated parameters</h1>',
        f'<p>{len(reference):,} fixed survey trips, {provenance["threads"]} routing threads, identical production timetable, '
        f'geometry, requests and Rust worker. Best snapshot: {html.escape(provenance["best_at_start"]["timestamp_utc"])} '
        f'(evaluation {provenance["best_at_start"]["evaluation"]}). '
        + ('Calibration completed.' if provenance.get('completed') else 'Frozen calibration snapshot.') + '</p>',
        '<p>' + ('Comparison uses the final exported coefficients rounded to three decimals, matching parameters.json.'
                  if provenance.get('exported') else 'Comparison uses the coefficients at full search precision.') + '</p>',
        f'<p>Defaults: <a href="{html.escape(provenance["default_source"]["display_url"])}">'
        'eqasim-switzerland / cmdp_new_version</a>. Best is selected on training loss, not validation.</p>',
        '<p class="note">Survey weights are used throughout. Means, transfer distributions and mode-use shares '
        'are conditional on successful PT trips and available observations. No-route percentages use all trips. '
        'A trip can use several modes: bus, train and tram percentages need not sum to 100%. '
        'Distance bins use origin–destination distance. The objective additionally accounts for failures and '
        'distance-bin balancing, so these pooled means alone do not determine its value.</p>',
        '<h2>Fit to the survey</h2><p>' + '<br>'.join(summary) + '</p>',
        '<p>Training target-group losses improving: ' + ', '.join(improved) + '. '
        + ('Deteriorating: ' + ', '.join(worsened) + '.' if worsened else 'No target group deteriorates.')
        + ' These are distribution comparisons within distance bins; individual pooled means or mode shares '
        'can move away from the survey even when their group distribution loss improves.</p>',
        '<h2>Overall comparison</h2><p>Change = best minus defaults. Changes for percentage-valued metrics are percentage points.</p>',
        table(overall), '<h2>Transfers and mode usage by distance</h2>',
        f'<img alt="Survey, default and best routing metrics by OD distance" src="data:image/png;base64,{image}">',
        '<h2>Transfer-count distributions by distance</h2>']
    for distance_bin in bins:
        subset = all_rows.loc[all_rows.distance_bin.eq(distance_bin), ['scenario','n','failure_pct','transfers',
                    'transfers_0_pct','transfers_1_pct','transfers_2_pct','transfers_3_pct','used_bus','used_rail','used_tram']].copy()
        for name in ['used_bus','used_rail','used_tram']: subset[name] *= 100
        subset.columns = ['Scenario','Trips','No route (%)','Mean transfers','0 transfers (%)','1 transfer (%)',
                          '2 transfers (%)','3+ transfers (%)','Bus (%)','Train (%)','Tram/subway (%)']
        parts += [f'<h3>{labels[distance_bin]}</h3>', table(subset)]
    parts += ['<h2>Distribution loss by target group</h2><p>These losses exclude the weak coefficient prior and include the explicit failure penalty. '
              'Smaller is better. Training and validation are reported separately.</p>',
              loss_frame.to_html(index=False, float_format=lambda v:f'{v:.6f}', border=0),
              '<h2>Parameters</h2><p>Positive costs; time coefficients per hour, transfer penalties per transfer. '
              'Train is fixed at 1 in both cases.</p>', table(pd.DataFrame(parameter_rows)),
              '<p>Machine-readable results: <a href="metrics.csv">metrics.csv</a> (including train/validation and each distance bin), '
              '<a href="overall_comparison.csv">overall_comparison.csv</a>, '
              '<a href="objective_comparison.csv">objective_comparison.csv</a>, '
              '<a href="trip_comparison.csv.gz">trip_comparison.csv.gz</a> '
              '(aligned survey/default/best metrics for each identified trip), '
              'trip_comparison.parquet, default_routes.parquet, best_routes.parquet, '
              'survey.parquet, *_loss.json and provenance.json.</p></html>']
    if vehicle_image:
        position = next(i for i,p in enumerate(parts) if p.startswith('<h2>Distribution loss'))
        parts.insert(position, '<h2>In-vehicle times by distance</h2><p>Mode-specific means below condition on each scenario using that mode. '
                     'The fitted mode-specific distributions instead condition on the survey using that mode for the corresponding OD.</p>'
                     f'<img alt="In-vehicle times by distance bin" src="data:image/png;base64,{vehicle_image}">')
        parts.insert(position+1, '<h2>In-vehicle time distributions</h2><p>Survey-weighted cumulative distributions, '
                     'conditional on successful routes and available measurements. Horizontal ranges show at least the 99th percentile '
                     'of each scenario; any longer tail remains in the statistics.</p>'
                     f'<img alt="In-vehicle time CDFs by distance bin" src="data:image/png;base64,{vehicle_cdf_image}">')
    if settings.objective_profile == 'pt_priorities':
        position = next(i for i,p in enumerate(parts) if p.startswith('<h2>Fit to the survey'))
        parts.insert(position, '<p class="note">Objective: 50% transfers, 30% mode usage, 20% in-vehicle time. '
            'Transfer underestimation and train overuse receive 3× penalties. Total transfers receive 70% of the transfer-group weight. '
            'Groups use the fixed training-baseline normalization from calibration for both scenarios and both sample splits. '
            'Access/egress, walking and waiting metrics below are descriptive and do not contribute to this objective.</p>')
    (root / 'report.html').write_text('\n'.join(parts).replace('</html>', convergence_section(root, provenance) + '</html>'))


def convergence_section(root, provenance):
    """Plot evaluated candidates and incumbents; exclude post-fit sensitivity probes."""
    source = Path(provenance['source_cache'])
    history_path = root/'history_snapshot.jsonl'
    if not history_path.exists():
        history_path = source/'history.jsonl'
    if not history_path.exists():
        return ''
    history = [json.loads(line) for line in history_path.read_text().splitlines() if line.strip()]
    rows = [row for row in history if row['phase'] in ('warm_replay', 'warm_start', 'initial', 'optimization')]
    if not rows:
        return ''
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib import colormaps
    frame = pd.DataFrame([{k:v for k,v in row.items() if k != 'worker_diagnostics' and k != 'parameters'} |
                          row['parameters'] for row in rows]).sort_values('evaluation').reset_index(drop=True)
    frame.to_csv(root/'convergence_history.csv', index=False)
    names = list(rows[0]['parameters'])
    labels = dict(bus='Bus time', tram='Tram/subway time', other='Other PT time', walk='Walking time',
                  wait='Waiting time', transfer_rail='Rail–rail transfer',
                  transfer_intermodal='Intermodal transfer', transfer_other='Other transfer')
    colors = dict(zip(names, colormaps['tab10'].colors))
    x = frame.evaluation.to_numpy()
    objective = frame.objective.to_numpy()
    incumbent = np.minimum.accumulate(objective)
    best_indices = np.maximum.accumulate(np.where(np.r_[True, incumbent[1:] < incumbent[:-1]], np.arange(len(frame)), 0))
    best = int(np.argmin(objective))
    optim = frame.loc[frame.phase.eq('optimization')].reset_index(drop=True)
    generation_path = root/'generations_snapshot.jsonl'
    if not generation_path.exists():
        generation_path = source/'generations.jsonl'
    generations = [json.loads(line) for line in generation_path.read_text().splitlines()] if generation_path.exists() else []
    boundaries = []
    previous_restart = None
    for generation in generations:
        if previous_restart is not None and generation['restart'] != previous_restart:
            start = generation['candidate_evaluations'] - generation['population_size']
            if start < len(optim):
                boundaries.append(int(optim.iloc[start].evaluation))
        previous_restart = generation['restart']

    def decorate(ax):
        if len(optim) and optim.iloc[0].evaluation > x[0]:
            ax.axvspan(x[0]-.5, float(optim.iloc[0].evaluation)-.5, color='#777777', alpha=.10)
        for boundary in boundaries:
            ax.axvline(boundary-.5, color='#555555', linestyle='--', linewidth=1.2)
        ax.axvline(x[best], color='#111111', linestyle=':', linewidth=1.1)
        ax.set_xlabel('Evaluation index (original cache numbering)')
        ax.grid(alpha=.2)

    figure = Figure(figsize=(14, 8), layout='constrained')
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    for name in names:
        values = frame[name].to_numpy(float)
        ax.scatter(x, values, s=10, alpha=.32, color=colors[name], edgecolors='none')
        ax.step(x, values[best_indices], where='post', color=colors[name], linewidth=1.7, label=labels.get(name,name))
        ax.scatter([x[best]], [values[best]], marker='*', s=150, color=colors[name], edgecolors='black', linewidths=.5, zorder=5)
    ax.axhline(1., color='#888888', linestyle='-.', linewidth=1., label='Train time (fixed = 1)')
    ax.set(title='Parameter values throughout calibration', ylabel='Positive coefficient value (original units)')
    decorate(ax)
    ax.legend(ncol=3, loc='upper center', bbox_to_anchor=(.5,-.10), frameon=False)
    figure.savefig(root/'parameter_convergence.png', dpi=150)

    figure = Figure(figsize=(14, 9), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots(2,1,sharex=True)
    for ax, selected, title in [(axes[0], [n for n in names if not n.startswith('transfer_')], 'Time coefficients (cost per hour)'),
                                 (axes[1], [n for n in names if n.startswith('transfer_')], 'Transfer coefficients (cost per transfer)')]:
        for name in selected:
            values = frame[name].to_numpy(float)
            ax.scatter(x, values, s=9, alpha=.3, color=colors[name], edgecolors='none')
            ax.step(x, values[best_indices], where='post', color=colors[name], linewidth=1.5, label=labels.get(name,name))
        ax.set(title=title, ylabel='Coefficient value')
        decorate(ax)
        ax.legend(ncol=3, fontsize=9)
    figure.savefig(root/'parameter_convergence_detail.png', dpi=150)

    figure = Figure(figsize=(14, 5.5), layout='constrained')
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    ax.scatter(x, frame.train_loss, s=10, alpha=.25, color='#008477', edgecolors='none', label='Candidate training loss')
    ax.scatter(x, frame.validation_loss, s=10, alpha=.22, color='#b46022', edgecolors='none', label='Candidate validation loss')
    ax.step(x, incumbent, where='post', linewidth=2, color='#111111', label='Best training objective so far (including prior)')
    ax.plot(x, frame.validation_loss.to_numpy()[best_indices], color='#b46022', linewidth=1.5, label='Validation loss of training-selected incumbent')
    ax.set(title='Objective history and training-selected incumbent', ylabel='Loss / objective', yscale='log')
    decorate(ax)
    ax.legend(ncol=2, fontsize=9)
    figure.savefig(root/'objective_convergence.png', dpi=150)
    report_path = source/'report.json'
    completed = provenance.get('completed', report_path.exists())
    stop = json.loads(report_path.read_text()).get('optimization', {}) if completed and report_path.exists() else {}
    summary = dict(candidate_evaluations=int(len(optim)), total_plotted=len(frame),
                   sensitivity_probes_excluded=sum(row['phase']=='sensitivity' for row in history),
                   best_evaluation=int(x[best]), best_objective=float(objective[best]),
                   restart_boundaries=boundaries, optimizer_stops=stop.get('stops', []))
    write_json(root/'convergence_summary.json',summary)
    termination = stop.get('termination')
    budget_stop = termination == 'evaluation_budget' or any(
        'insufficient_remaining_population_budget' in str(item.get('reason')) for item in stop.get('stops', []))
    stopping_note = ('Optimization was still running when this report snapshot was captured.' if not completed else
                     'This run stopped at its evaluation budget rather than a convergence criterion.' if budget_stop else
                     'This run met a CMA-ES convergence criterion.' if termination == 'convergence_criterion' else
                     'See the saved stopping details for the optimizer termination reason.')
    section = ['<section id="optimization-convergence"><h2>Optimization history and convergence</h2>',
               f'<p>{len(optim)} optimization evaluations; {len(frame)-len(optim)} warm-start/baseline evaluations. '
               f'Post-fit sensitivity probes are excluded. The best search point is evaluation {int(x[best])}, '
               f'with objective {objective[best]:.6f}.</p>',
               '<p>Each color is one parameter. Dots show the values tried at each evaluation; solid steps show '
               'the parameter values of the best training-objective point found so far. Stars mark the selected '
               'search optimum. The shaded initial region is warm startup/baseline evaluation; dashed vertical '
               'lines mark restarts, and the dotted vertical line marks the best evaluation. Train remains fixed at 1.</p>',
               '<p>These are actual evaluated coefficients at search precision; exported coefficients are rounded '
               'to three decimals. A flat incumbent line means no better point was found, not that all candidates '
               'have converged. ' + stopping_note + '</p>']
    for name, title in [('parameter_convergence','Parameter scatter plot'),
                        ('parameter_convergence_detail','Separate scales for time and transfer coefficients'),
                        ('objective_convergence','Objective history')]:
        encoded = base64.b64encode((root/(name+'.png')).read_bytes()).decode()
        section += [f'<h3>{title}</h3><img alt="{title}" src="data:image/png;base64,{encoded}">']
    section += ['<p><a href="convergence_history.csv">Download plotted evaluation history</a> · '
                '<a href="convergence_summary.json">Stopping details and summary</a></p></section>']
    return '\n'.join(section)


if __name__ == '__main__':
    main()
