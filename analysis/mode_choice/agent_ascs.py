"""Describe the estimated daily personal car-ASC adjustments, once per agent."""
import json
from pathlib import Path

import numpy as np
import polars as pl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from analysis.mode_choice.report import configure_output, destination, write_index
from data.external_population.constants import ExternalPopulationConstants

QUANTILES = {'p01': .01, 'p05': .05, 'p25': .25, 'median': .5, 'p75': .75, 'p95': .95, 'p99': .99}
HISTOGRAM_BINS = 80
CDF_POINTS = 1001
ZERO_TOLERANCE = 1e-12


def configure(context):
    context.stage('analysis.mode_choice.inputs')
    configure_output(context)


def execute(context):

    # Each exported row is one daily personal adjustment, not one trip or tour.

    inputs = context.stage('analysis.mode_choice.inputs')
    source = Path(inputs['directory']) / 'network_person_ascs.parquet'
    directory = destination(context, 'agent_ascs')
    if not source.is_file():
        report = write_index(directory, 'Personal car ASCs',
                             ['This mode-choice result contains no estimated personal car-ASC adjustments.'])
        return {'directory': str(directory), 'report': report, 'figures': []}
    values = pl.read_parquet(source).with_columns(pl.col('person_id').cast(pl.String))
    if values.is_empty() or values['person_id'].null_count() or values['person_id'].n_unique() != values.height:
        raise ValueError('Personal ASC exports require one non-missing, unique row per person')
    if not values['carASC'].is_finite().fill_null(False).all():
        raise ValueError('Personal car ASCs must be finite')

    # Attach residence cantons using the exact tour batches of this fit.

    people = (pl.scan_parquet(inputs['batches']).select(pl.col('person_id').cast(pl.String), 'canton_name_en')
              .unique().collect(engine='streaming'))
    if people['person_id'].n_unique() != people.height:
        raise ValueError('A person has multiple residence cantons in the saved batches')
    values = values.join(people, on='person_id', how='left', validate='1:1')
    if values['canton_name_en'].null_count():
        raise ValueError('Personal ASC exports contain people absent from the saved tour batches')
    values = values.filter(pl.col('canton_name_en') != ExternalPopulationConstants.canton_name)
    if values.is_empty():
        raise ValueError('No Swiss-resident personal car ASCs are available for this report')
    calibration = json.loads(Path(inputs['calibration']).read_text())
    bound = calibration.get('network', {}).get('settings', {}).get('max_person_asc')
    return generate(values, directory, bound=bound, source=str(source))


def generate(values, directory, *, bound=None, source=''):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    data = values['carASC'].to_numpy()
    statistics = {'agents': len(data), 'mean': float(np.mean(data)), 'std': float(np.std(data)),
                  'min': float(np.min(data)), 'max': float(np.max(data)),
                  **{name: float(np.quantile(data, q)) for name, q in QUANTILES.items()},
                  'zero_fraction': float(np.mean(np.abs(data) <= ZERO_TOLERANCE)),
                  'negative_fraction': float(np.mean(data < -ZERO_TOLERANCE)),
                  'positive_fraction': float(np.mean(data > ZERO_TOLERANCE)), 'source': source}
    if bound is not None:
        statistics.update(absolute_bound=bound,
            lower_bound_fraction=float(np.mean(data <= -bound + ZERO_TOLERANCE)),
            upper_bound_fraction=float(np.mean(data >= bound - ZERO_TOLERANCE)))
    (directory / 'statistics.json').write_text(json.dumps(statistics, indent=2, allow_nan=False) + '\n')

    # Retain zeros and both tails; the CDF uses deterministic ordered points.

    figure = Figure(figsize=(13, 5), layout='constrained'); FigureCanvasAgg(figure)
    histogram, cdf = figure.subplots(1, 2)
    histogram.hist(data, bins=HISTOGRAM_BINS, color='#137c8b')
    histogram.set(xlabel='Personal car ASC adjustment (utility units)', ylabel='Agents', title='One observation per agent')
    ordered = np.sort(data)
    indices = np.unique(np.linspace(0, len(data)-1, min(CDF_POINTS, len(data))).astype(np.int64))
    cdf.plot(ordered[indices], (indices+1) / len(data), color='#137c8b')
    cdf.set(xlabel='Personal car ASC adjustment (utility units)', ylabel='Cumulative fraction of agents', title='Cumulative distribution')
    for axis in (histogram, cdf):
        axis.axvline(0., color='gray', linestyle='--', linewidth=1.)
    figure.suptitle('Network calibration · daily personal car ASCs')
    figure.savefig(directory / 'personal_car_asc_distribution.png', dpi=160); figure.clear()

    # Summarize cantons without drawing millions of individual points.

    summaries = values.group_by('canton_name_en').agg(
        pl.len().alias('agents'), pl.col('carASC').mean().alias('mean'),
        pl.col('carASC').min().alias('min'), pl.col('carASC').max().alias('max'),
        *[pl.col('carASC').quantile(q, interpolation='linear').alias(name) for name, q in QUANTILES.items()]
    ).sort('canton_name_en')
    summaries.write_csv(directory / 'cantons.csv')
    boxes = [{'label': row['canton_name_en'], 'med': row['median'], 'q1': row['p25'],
              'q3': row['p75'], 'whislo': row['p05'], 'whishi': row['p95']}
             for row in summaries.iter_rows(named=True)]
    figure = Figure(figsize=(11, max(5, .3*len(boxes))), layout='constrained'); FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.bxp(boxes, orientation='horizontal', showfliers=False)
    axis.axvline(0., color='gray', linestyle='--')
    axis.set(xlabel='Personal car ASC adjustment (utility units)', title='Residence canton · median, quartiles and 5–95% whiskers')
    figure.savefig(directory / 'personal_car_asc_by_canton.png', dpi=160); figure.clear()
    figures = ['personal_car_asc_distribution.png', 'personal_car_asc_by_canton.png']
    report = write_index(directory, 'Estimated personal car ASCs',
        ['These are additional network-calibration car constants, shared by all car legs of an agent’s day.',
         'They are added to the global and residence-canton car ASCs; they are not the total car utility or a monetary value.',
         'Positive adjustments encourage driving; negative adjustments discourage it. Each agent has equal weight.',
         'French residents are excluded. Swiss-resident agents with zero adjustments are retained. Canton boxes show quartiles and 5th–95th percentiles.'],
        figures, [('Statistics', 'statistics.json'), ('Canton summaries', 'cantons.csv')],
        [{'Agents': len(data), 'Mean': f"{statistics['mean']:.3f}", 'Median': f"{statistics['median']:.3f}",
          'Zero (%)': f"{100*statistics['zero_fraction']:.1f}"}])
    return {'directory': str(directory), 'report': report,
            'figures': [str(directory / name) for name in figures]}


def validate(context):
    from analysis.mode_choice import report
    return report.implementation_token(__file__, report.__file__)
