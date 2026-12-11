"""Compare recorded mode-choice vehicle flows with their exact calibration targets."""
import json
from pathlib import Path
import pickle

import numpy as np
import polars as pl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from analysis.mode_choice.report import configure_output, destination, write_index

COUNT_GROUPS = {'lausanne_transcality': 'Lausanne Transcality',
                'geneva_transcality': 'Geneva Transcality', 'ch': 'CH counts'}


def configure(context):
    context.stage('analysis.mode_choice.inputs')
    context.config('analysis.mode_choice.count_sources_path', '')
    context.config('analysis.mode_choice.filter_like_counts_run', True)
    configure_output(context)


def execute(context):

    # Use already accumulated driver plus fixed freight/LCV passages, expanded once.

    inputs = context.stage('analysis.mode_choice.inputs')
    source = Path(inputs['directory']) / 'network_flows.parquet'
    if not source.is_file():
        raise FileNotFoundError(f'Network-calibrated mode choice must export {source.name}: {source}')
    # Read recorded source membership; never infer count authorities from locations.

    provenance = source_path(inputs, context.config('analysis.mode_choice.count_sources_path'))
    sources = pl.read_csv(provenance, schema_overrides={'linkId': pl.String}) if provenance else None
    if context.config('analysis.mode_choice.filter_like_counts_run'):
        from analysis.mode_choice.count_filters import generate as filtered_report
        return filtered_report(context, inputs, pl.read_parquet(source),
            json.loads(Path(inputs['calibration']).read_text()), destination(context, 'counts'), str(source), sources)
    return generate(pl.read_parquet(source), json.loads(Path(inputs['calibration']).read_text()),
                    destination(context, 'counts'), str(source), sources=sources)


def validate(context):
    from analysis.mode_choice import report
    configured = context.config('analysis.mode_choice.count_sources_path')
    stamp = [configured, Path(configured).stat().st_size, Path(configured).stat().st_mtime_ns] if configured else None
    from analysis.mode_choice import count_filters
    from analysis.counts import run_utils, target, construction_sites
    from analysis.counts.matching import matcher, plots
    return [report.implementation_token(report.__file__, count_filters.__file__, run_utils.__file__,
        target.__file__, matcher.__file__, construction_sites.__file__, plots.__file__),
        target.validate(context), stamp]


def source_path(inputs, configured=''):
    if configured:
        path = Path(configured).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f'Count-source provenance not found: {path}')
        return path
    target = inputs.get('stage_results', {}).get('analysis.counts.target')
    if target:
        with Path(target).open('rb') as stream:
            path = Path(pickle.load(stream)).parent / 'target_sources.csv'
        if path.is_file():
            return path
    return None


def comparison(flows):
    frame = flows.filter(pl.col('weight') > 0)
    if frame.is_empty():
        raise ValueError('No positive-weight counted links in the mode-choice result')
    required = ['target', 'weight', 'permlanes', 'initial_flow', 'final_flow', 'background_daily']
    if frame.filter(~pl.all_horizontal(pl.col(required).is_finite()).fill_null(False)
                    | pl.any_horizontal(pl.col(required) < 0) | (pl.col('permlanes') <= 0)).height:
        raise ValueError('Count comparisons require finite nonnegative flows and positive lanes')
    frame = frame.with_columns(
        (pl.col('target') * pl.col('permlanes')).alias('observed_hourly'),
        (pl.col('initial_flow') * pl.col('permlanes')).alias('initial_hourly'),
        (pl.col('final_flow') * pl.col('permlanes')).alias('final_hourly'),
    ).with_columns(
        (pl.col('observed_hourly') * 24).alias('observed_daily'),
        (pl.col('initial_hourly') * 24).alias('initial_daily'),
        (pl.col('final_hourly') * 24).alias('final_daily'),
    )
    if frame.filter(pl.col('final_daily') + 1e-6 < pl.col('background_daily')).height:
        raise ValueError('Recorded final flows are below their fixed background contribution')
    frame = frame.with_columns((pl.col('final_daily') - pl.col('background_daily')).clip(lower_bound=0).alias('selected_car_daily'))
    for phase in ('initial', 'final'):
        observed, predicted = frame['observed_hourly'].to_numpy(), frame[f'{phase}_hourly'].to_numpy()
        error = predicted - observed
        geh = np.sqrt(np.divide(2 * error ** 2, predicted + observed,
                                out=np.zeros(len(error)), where=predicted + observed > 0))
        frame = frame.with_columns(pl.Series(f'{phase}_geh_mean_hour', geh),
                                    pl.Series(f'{phase}_difference_hourly', error),
                                    pl.Series(f'{phase}_geh_daily', geh * np.sqrt(24)))
    return frame


def statistics(frame, phase):
    observed, simulated = frame['observed_hourly'].to_numpy(), frame[f'{phase}_hourly'].to_numpy()
    error = simulated - observed
    geh = frame[f'{phase}_geh_mean_hour'].to_numpy()
    positive = observed > 0
    total = observed.sum()
    variance = np.sum((observed - observed.mean()) ** 2)
    weights = frame['weight'].to_numpy()
    target = frame['target'].to_numpy()
    predicted = frame[f'{phase}_flow'].to_numpy()
    return {'counted_links': len(observed), 'zero_targets': int((~positive).sum()),
            'mae_veh_per_hour': float(np.abs(error).mean()), 'rmse_veh_per_hour': float(np.sqrt(np.mean(error ** 2))),
            'bias_veh_per_hour': float(error.mean()), 'wmape': float(np.abs(error).sum() / total) if total else None,
            'mape_positive_targets': float(np.mean(np.abs(error[positive]) / observed[positive])) if positive.any() else None,
            'r_squared': float(1 - np.sum(error ** 2) / variance) if variance else None,
            'geh_below_5_percent': float(100 * np.mean(geh < 5)),
            'geh_5_to_10_percent': float(100 * np.mean((geh >= 5) & (geh < 10))),
            'geh_at_least_10_percent': float(100 * np.mean(geh >= 10)),
            'weighted_relative_flow_error_per_lane': float(np.dot(weights, np.abs(predicted - target)) / np.dot(weights, target))
                if np.dot(weights, target) else None}


def generate(flows, calibration, directory, source='', *, sources=None, title='Mode-choice traffic counts'):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    frame = comparison(flows)
    stats = {phase: statistics(frame, phase) for phase in ('initial', 'final')}
    stats['links_with_smaller_absolute_error'] = int((frame['final_difference_hourly'].abs() < frame['initial_difference_hourly'].abs()).sum())
    stats['targets_outside_route_envelope'] = int(frame['target_outside_route_envelope'].sum()) if 'target_outside_route_envelope' in frame else None
    stats['source'] = source
    frame.write_csv(directory / 'comparison.csv')
    frame.write_parquet(directory / 'comparison.parquet')
    (directory / 'statistics.json').write_text(json.dumps(stats, indent=2, allow_nan=False) + '\n')

    # Keep every counted link, including zero targets and large discrepancies.

    figure = Figure(figsize=(14, 10), layout='constrained'); FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2)
    maximum = max(1., frame['observed_hourly'].max(), frame['initial_hourly'].max(), frame['final_hourly'].max())
    colors = {'initial': '#b47c3c', 'final': '#137c8b'}
    for axis, phase, label in zip(axes[0], ('initial', 'final'), ('Before personal ASC calibration', 'After network calibration')):
        axis.scatter(frame['observed_hourly'], frame[f'{phase}_hourly'], s=10, alpha=.4, color=colors[phase])
        axis.plot([0, maximum], [0, maximum], '--', color='gray')
        axis.set(xlabel='Target mean hourly vehicles · all lanes', ylabel='Predicted mean hourly vehicles · all lanes', title=label)
        axis.text(.04, .96, f"GEH < 5: {stats[phase]['geh_below_5_percent']:.1f}%\nRMSE: {stats[phase]['rmse_veh_per_hour']:.1f}",
                  transform=axis.transAxes, va='top')
    x = np.arange(3)
    for offset, phase in zip((-.18, .18), ('initial', 'final')):
        geh = np.sort(frame[f'{phase}_geh_mean_hour'].to_numpy())
        axes[1, 0].plot(geh, np.arange(1, len(geh) + 1) / len(geh) * 100, label=phase, color=colors[phase])
        axes[1, 1].bar(x + offset, [stats[phase][key] for key in ('geh_below_5_percent', 'geh_5_to_10_percent', 'geh_at_least_10_percent')],
                       width=.36, label=phase, color=colors[phase])
    axes[1, 0].axvline(5, color='gray', linestyle='--'); axes[1, 0].legend()
    axes[1, 0].set(xlabel='GEH · daily vehicles / 24', ylabel='Cumulative counted links (%)', title='All counted links · no outlier filtering')
    axes[1, 1].set(xticks=x, xticklabels=['< 5', '5–10', '≥ 10'], ylabel='Counted links (%)', title='Mean-hour GEH classes'); axes[1, 1].legend()
    figure.suptitle(title, fontsize=18)
    figure.savefig(directory / 'comparison.png', dpi=160); figure.clear()

    # Make the largest remaining errors inspectable without removing any from metrics.

    worst = frame.sort('final_geh_mean_hour', descending=True).head(15).reverse()
    worst.write_csv(directory / 'worst_links.csv')
    figure = Figure(figsize=(12, 7), layout='constrained')
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    y = np.arange(worst.height)
    for offset, phase in ((-.18, 'initial'), (.18, 'final')):
        axis.barh(y + offset, worst[f'{phase}_geh_mean_hour'], height=.35, color=colors[phase], label=phase)
    axis.set(yticks=y, yticklabels=worst['link_id'].to_list(), xlabel='Mean-hour GEH', title='Largest final discrepancies · retained in all statistics')
    axis.legend()
    figure.savefig(directory / 'worst_links.png', dpi=160)
    figure.clear()

    # Show the trajectory and retain the actual stopping/convergence information.

    history = calibration.get('network', {}).get('history', [])
    figures = ['comparison.png', 'worst_links.png']
    if history:
        figure = Figure(figsize=(12, 4), layout='constrained'); FigureCanvasAgg(figure)
        axes = figure.subplots(1, 2)
        iterations = [row['evaluation'] for row in history]
        axes[0].plot(iterations, [100 * row['relative_flow_error'] for row in history], color=colors['final'])
        axes[0].set(xlabel='Network evaluation', ylabel='Weighted absolute flow error (%)')
        axes[1].plot(iterations, [row['maximum_capacity_ratio'] for row in history], color=colors['final'])
        axes[1].axhline(1, color='gray', linestyle='--'); axes[1].set(xlabel='Network evaluation', ylabel='Maximum daily PCU/capacity ratio')
        figure.savefig(directory / 'convergence.png', dpi=160); figure.clear(); figures.append('convergence.png')
    notes = [f"Compared {frame.height:,} positive-weight counted links.",
             'Initial = before personal ASC calibration; final = best evaluated network-calibrated choices.',
             'Flows include selected car drivers plus routed fixed freight/LCV. Passengers add no vehicle. Sample expansion is already included.',
             'GEH uses all-lane daily vehicles / 24, not measured hourly profiles. MAE/RMSE use the same mean-hourly unit.',
             'Targets are the matched calibration link targets, not independent raw station observations. All positive-weight targets are retained.',
             'Additional traffic absent from routing exports is not inferred. Unroutable background trips are omitted and reported by preprocessing.',
             f"Network converged: {calibration.get('network', {}).get('converged', 'unknown')}. These are calibration-fit diagnostics, not independent validation."]
    if stats['targets_outside_route_envelope'] is not None:
        notes.append(f"{stats['targets_outside_route_envelope']} counted-link targets lie outside the fixed-route demand envelope.")
    if 'calibration_target' in flows.columns:
        notes.append('This panel compares the authority’s own mean link observations. They can differ from '
                     'the cross-source averaged target used by calibration; both values remain in the CSV.')
    table = []
    for key, label, factor in (('mae_veh_per_hour', 'MAE (veh/h)', 1), ('rmse_veh_per_hour', 'RMSE (veh/h)', 1),
                               ('bias_veh_per_hour', 'Mean bias (veh/h)', 1), ('wmape', 'Absolute error / observed total (%)', 100),
                               ('mape_positive_targets', 'MAPE · positive targets (%)', 100),
                               ('geh_below_5_percent', 'Mean-hour GEH < 5 (%)', 1), ('r_squared', 'R²', 1),
                               ('weighted_relative_flow_error_per_lane', 'Calibration weighted error (%)', 100)):
        table.append({'Metric': label, **{phase.title(): f'{stats[phase][key] * factor:.3f}' if stats[phase][key] is not None else 'undefined'
                                          for phase in ('initial', 'final')}})
    # Render each authority with its own targets, including overlaps between sources.

    links = [('Metrics', 'statistics.json'), ('Link comparisons', 'comparison.csv')]
    if sources is not None:
        if sources.select(pl.struct('source', 'linkId').n_unique()).item() != sources.height:
            raise ValueError('Count-source provenance needs unique source/link pairs')
        stats['by_source'] = {}
        for name, label in COUNT_GROUPS.items():
            targets = sources.filter(pl.col('source') == name).rename({'linkId': 'link_id'})
            selected = flows.filter(pl.col('weight') > 0).rename(
                {'target': 'calibration_target', 'weight': 'calibration_weight'}).join(
                    targets, on='link_id', how='inner', validate='1:1').rename({'count': 'target'})
            if selected.is_empty():
                notes.append(f'{label}: no recorded source observations on the calibrated links.')
                continue
            if 'maximum_daily' in selected.columns:
                daily = pl.col('target') * 24 * pl.col('permlanes')
                selected = selected.with_columns(((daily < pl.col('background_daily'))
                    | (daily > pl.col('maximum_daily'))).alias('target_outside_route_envelope'))
            elif 'target_outside_route_envelope' in selected.columns:
                selected = selected.drop('target_outside_route_envelope')
            result = generate(selected, {}, directory / name, source, title=f'Mode-choice counts · {label}')
            stats['by_source'][name] = result['statistics']
            links.append((label, f'{name}/index.html'))
            figures.extend(str(Path(path).relative_to(directory)) for path in result['figures'])
        notes.append('Source panels use each authority’s own mean link targets, before cross-source averaging. '
                     'A link observed by multiple authorities appears in each applicable panel.')
    elif 'calibration_target' not in flows.columns:
        notes.append('Authority-specific panels require recorded target_sources.csv provenance.')
    (directory / 'statistics.json').write_text(json.dumps(stats, indent=2, allow_nan=False) + '\n')
    report = write_index(directory, title, notes, figures, links, table=table)
    return {'directory': str(directory), 'report': report, 'statistics': stats,
            'figures': [str(directory / name) for name in figures]}
