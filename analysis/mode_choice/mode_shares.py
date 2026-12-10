"""Compare final chosen trip modes with the mixed fit and survey share targets."""
import json
from pathlib import Path

import numpy as np
import polars as pl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from analysis.mode_shares.run import MODE_ORDER, MODE_COLORS
from analysis.mode_choice.report import configure_output, destination, write_index
from mode_choice.defaults import CALIBRATION_MIN_DISTANCE_KM
from data.external_population.constants import ExternalPopulationConstants

DISTANCE_BREAKS = [.5, 1., 2., 5., 10., 20., 50.]
DISTANCE_LABELS = ['0–0.5', '0.5–1', '1–2', '2–5', '5–10', '10–20', '20–50', '50+']


def configure(context):
    context.stage('analysis.mode_choice.inputs')
    configure_output(context)


def execute(context):

    # Aggregate cached trip features with the choices of this exact completed run.

    inputs = context.stage('analysis.mode_choice.inputs')
    trips = (pl.scan_parquet(inputs['batches']).select('trip_id', 'canton_name_en', 'euclidean_distance_km')
             .filter(pl.col('euclidean_distance_km').is_finite()
                     & (pl.col('euclidean_distance_km') > CALIBRATION_MIN_DISTANCE_KM)
                     & (pl.col('canton_name_en') != ExternalPopulationConstants.canton_name))
             .join(pl.scan_parquet(inputs['choices']), on='trip_id', how='left', validate='1:1')
             .with_columns(pl.col('euclidean_distance_km').cut(DISTANCE_BREAKS, labels=DISTANCE_LABELS)
                           .cast(pl.String).alias('distance_bin'))
             .group_by('canton_name_en', 'distance_bin', 'mode').len().collect(engine='streaming'))
    if trips['mode'].null_count() or not set(trips['mode']) <= set(MODE_ORDER):
        raise ValueError('Prepared trips contain missing or unsupported chosen modes')
    return generate(trips, json.loads(Path(inputs['calibration']).read_text()), destination(context, 'mode_shares'))


def validate(context):
    from analysis.mode_choice import report
    from analysis.mode_shares import run
    return report.implementation_token(__file__, report.__file__, run.__file__)


def share_table(counts, group=None):
    groups = [group] if group else []
    result = counts.group_by(*groups, 'mode').agg(pl.col('len').sum().alias('trips'))
    denominator = pl.col('trips').sum().over(group) if group else pl.col('trips').sum()
    return result.with_columns((pl.col('trips') / denominator).alias('share')).sort(*groups, 'mode')


def mixed_global_shares(mixed, canton_shares):
    """Weight the final canton fits by this population's eligible trip counts."""
    if 'global_refinement' in mixed:
        return mixed['global_refinement']['final_shares']
    reports = mixed.get('cantons', {})
    if not reports:
        return mixed.get('global', mixed).get('final_shares', {})
    totals = dict(canton_shares.group_by('canton_name_en').agg(pl.col('trips').sum()).iter_rows())
    if set(totals) - set(reports):
        raise ValueError('Mixed-calibration canton summaries do not cover the analyzed population')
    denominator = sum(totals.values())
    return {mode: sum(count * reports[canton]['final_shares'][mode] for canton, count in totals.items()) / denominator
            for mode in MODE_ORDER}


def generate(counts, calibration, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    overall = share_table(counts)
    cantons = share_table(counts, 'canton_name_en')
    distances = share_table(counts, 'distance_bin')
    mixed = calibration.get('mixed', calibration)
    global_fit = mixed.get('global', mixed)
    target = global_fit.get('target_shares', {})
    fitted = mixed_global_shares(mixed, cantons)
    final = dict(overall.select('mode', 'share').iter_rows())
    rows = [{'mode': mode, 'target_share': target.get(mode), 'mixed_share': fitted.get(mode),
             'final_share': final.get(mode, 0.)} for mode in MODE_ORDER]
    pl.DataFrame(rows).write_csv(directory / 'global_comparison.csv')
    overall.write_csv(directory / 'overall.csv')
    cantons.write_csv(directory / 'cantons.csv')
    distances.write_csv(directory / 'distance.csv')

    # Keep the existing analysis palette and show the effect of network calibration.

    figure = Figure(figsize=(12, 5), layout='constrained')
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    x = np.arange(len(MODE_ORDER))
    for offset, key, label, color in ((-.25, 'target_share', 'Microcensus target', '#8a9199'),
                                     (0., 'mixed_share', 'After mixed calibration', '#b47c3c'),
                                     (.25, 'final_share', 'Final mode choice', '#137c8b')):
        values = [np.nan if row[key] is None else row[key] for row in rows]
        axis.bar(x + offset, values, width=.24, label=label, color=color)
    axis.set(xticks=x, xticklabels=MODE_ORDER, ylabel='Trip share', title='Mode-choice eligible trips · national shares')
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.legend()
    figure.savefig(directory / 'global_mode_shares.png', dpi=160)
    figure.clear()

    # Show distance patterns with zero-filled missing modes and no invented targets.

    figure = Figure(figsize=(12, 5), layout='constrained')
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    for mode, color in zip(MODE_ORDER, MODE_COLORS):
        lookup = dict(distances.filter(pl.col('mode') == mode).select('distance_bin', 'share').iter_rows())
        nonempty = set(distances['distance_bin'])
        axis.plot(DISTANCE_LABELS, [lookup.get(label, 0.) if label in nonempty else np.nan
                                    for label in DISTANCE_LABELS], marker='o', color=color, label=mode)
    axis.set(xlabel='Euclidean trip distance (km)', ylabel='Trip share', title='Final modes by distance · eligible trips')
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.legend(ncol=5)
    figure.savefig(directory / 'mode_shares_by_distance.png', dpi=160)
    figure.clear()
    figures = ['global_mode_shares.png', 'mode_shares_by_distance.png']

    # Compare canton results with the exact targets used during share calibration.

    names = cantons['canton_name_en'].unique().sort().to_list()
    errors = np.full((len(names), len(MODE_ORDER)), np.nan)
    comparisons = []
    for i, canton in enumerate(names):
        actual = dict(cantons.filter(pl.col('canton_name_en') == canton).select('mode', 'share').iter_rows())
        goals = mixed.get('cantons', {}).get(canton, {}).get('target_shares', {})
        for j, mode in enumerate(MODE_ORDER):
            expected = goals.get(mode)
            difference = 100 * (actual.get(mode, 0.) - expected) if expected is not None else None
            comparisons.append({'canton': canton, 'mode': mode, 'target_share': expected,
                                 'final_share': actual.get(mode, 0.), 'difference_pp': difference})
            if difference is not None:
                errors[i, j] = difference
    pl.DataFrame(comparisons).write_csv(directory / 'canton_comparison.csv')
    if np.isfinite(errors).any():
        figure = Figure(figsize=(11, max(5, len(names) * .3)), layout='constrained')
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        limit = max(.1, float(np.nanmax(np.abs(errors))))
        image = axis.imshow(errors, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto')
        axis.set(xticks=np.arange(len(MODE_ORDER)), xticklabels=MODE_ORDER, yticks=np.arange(len(names)),
                 yticklabels=names, title='Final minus microcensus target · percentage points')
        figure.colorbar(image, ax=axis, label='Percentage points')
        figure.savefig(directory / 'cantonal_mode_shares.png', dpi=160)
        figure.clear()
        figures.append('cantonal_mode_shares.png')
    notes = ['Trip shares for the mode-choice eligible population, not tours or vehicle passages.',
             'The same minimum-distance filter as calibration is applied. Only Swiss-resident eligible trips are included; French residents and fixed loop, border, airport, freight and LCV trips are excluded.',
             'Final choices come from this exact run. Targets and the mixed fit come from its calibration report.',
             'Network calibration follows mixed calibration and can change the national and canton mode shares.']
    report = write_index(directory, 'Population mode shares', notes, figures,
                         [('Global comparison', 'global_comparison.csv'), ('Canton comparison', 'canton_comparison.csv')])
    return {'directory': str(directory), 'report': report, 'figures': [str(directory / name) for name in figures]}
