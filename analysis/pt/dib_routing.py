"""Regional, survey-weighted PT routing diagnostics shared by the two DIB stages."""
import hashlib
import html
import json
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import shapely

from analysis.pt import dib_comparison, dib_routing_inputs as inputs

DISTANCE_EDGES = [0, 2, 5, 10, 20, np.inf]
DISTANCE_LABELS = ['0–2', '2–5', '5–10', '10–20', '20+']
MODE_LABELS = ['Bus', 'Tram / metro', 'Rail', 'Other PT']
SOURCE_COLORS = {'Microcensus': dib_comparison.REFERENCE_COLOR, 'MATSim': dib_comparison.SIMULATED_COLOR}
MEAN_METRICS = ['transfers', 'bus', 'tram_metro', 'rail', 'other_pt', 'travel_time_min', 'distance_km']
METRIC_LABELS = {'transfers': 'Transfers / PT trip', 'bus': 'Bus boardings / PT trip',
                 'tram_metro': 'Tram / metro boardings / PT trip', 'rail': 'Rail boardings / PT trip',
                 'other_pt': 'Other PT boardings / PT trip', 'travel_time_min': 'Travel time (min)',
                 'distance_km': 'Euclidean distance (km)'}


def configure_routing(context, authority):
    original = dib_comparison.tpg if authority == 'TPG' else dib_comparison.tl
    original.configure(context)
    context.config('random_seed')
    context.config('analysis.pt.dib_destination_buffer_m', default=500.)
    context.config('analysis.pt.dib_bootstrap_samples', default=1000)
    context.config('analysis.pt.dib_min_survey_persons', default=10)
    context.stage('analysis.pt.dib_routing_inputs')


def execute_routing(context, authority):
    prepared = context.stage('analysis.pt.dib_routing_inputs')
    simulation_folder = Path(prepared['metadata']['input_files']['trips']).parent
    if simulation_folder.name.startswith('it.'):
        simulation_folder = simulation_folder.parent.parent
    year = context.config('analysis.pt.tpg_year') if authority == 'TPG' else 2024
    output = dib_comparison.comparison_directory(simulation_folder, authority, year)
    output.mkdir(parents=True, exist_ok=True)

    # Derive one destination area from observed stops, independently of MATSim flow.
    stops, polygon, area_metadata = destination_area(context, authority)
    gpd.GeoDataFrame({'authority': [authority]}, geometry=[polygon], crs=2056).to_crs(4326).to_file(
        output / 'destination_area.geojson', driver='GeoJSON',
    )
    stops.to_crs(4326).to_file(output / 'counted_stops.geojson', driver='GeoJSON')
    frames = []
    selection = []
    for name in ['survey', 'simulation']:
        frame = pd.read_parquet(prepared[name])
        inside = shapely.intersects_xy(polygon, frame.destination_x.to_numpy(), frame.destination_y.to_numpy())
        selection.append(dict(source=name, input_trips=len(frame), destinations_inside=int(inside.sum())))
        frames.append(frame.loc[inside].copy())
    journeys = pd.concat(frames, ignore_index=True)
    journeys['trip_id'] = journeys.trip_id.astype(str)
    journeys['distance_band'] = pd.cut(journeys.distance_km, DISTANCE_EDGES, labels=DISTANCE_LABELS, right=False)
    if set(journeys.source) != {'Microcensus', 'MATSim'}:
        reason = f'{authority}: no comparable PT journeys in one of the two sources for this simulation extent.'
        (output / 'report.html').write_text(f'<h1>PT routing comparison unavailable</h1><p>{html.escape(reason)}</p>')
        return dict(done=True, skipped=True, reason=reason, path=str(output))

    # Estimate conditional means and shares with respondent-cluster uncertainty.
    samples = context.config('analysis.pt.dib_bootstrap_samples')
    if samples < 2:
        raise ValueError('analysis.pt.dib_bootstrap_samples must be at least 2')
    rng = np.random.default_rng(context.config('random_seed'))
    statistics, support = summarize_journeys(journeys, samples, rng)
    minimum = context.config('analysis.pt.dib_min_survey_persons')
    standardized = distance_standardization(statistics, support, minimum)

    # Export an auditable report, figures and the exact selected journey cohorts.
    statistics.to_csv(output / 'routing_statistics.csv', index=False)
    support.to_csv(output / 'sample_support.csv', index=False)
    standardized.to_csv(output / 'distance_standardized_metrics.csv', index=False)
    journeys.to_parquet(output / 'selected_journeys.parquet', index=False)
    metadata = dict(**prepared['metadata'], destination_area=area_metadata, selection=selection,
                    bootstrap_samples=samples, random_seed=context.config('random_seed'),
                    interval='Pointwise 95% respondent-cluster percentile bootstrap, fixed survey weights',
                    distance_minimum_survey_persons=minimum,
                    comparison='Independent observed/simulated journeys, not paired routes for identical OD pairs')
    (output / 'routing_methods.json').write_text(json.dumps(metadata, indent=2))
    plot_dashboard(statistics, support, output / 'routing_diagnostics.png', authority, minimum)
    plot_distance_distribution(support, output / 'trip_distance_distribution.png', authority)
    plot_area_and_support(stops, polygon, support, output / 'destination_area_and_samples.png', authority)
    write_report(output, statistics, support, standardized, metadata, authority)
    return dict(done=True, path=str(output))


def destination_area(context, authority):
    """Convex envelope of every geocoded positive-count stop, plus a metric buffer."""
    root = Path(context.config('data_path'))
    gtfs = dib_comparison.tpg.stages.gtfs_utils
    stops = gtfs.add_missing_base_stops(gtfs.read_gtfs_stops(str(Path(context.path('data.gtfs.cleaned')) / 'output')))
    if authority == 'TPG':
        source = dib_comparison.tpg.stages._resolve_tpg_stats_path(
            str(root / context.config('analysis.pt.tpg_processed_counts_path')), context.config('analysis.pt.tpg_year'))
    else:
        source = dib_comparison.tl.resolve_tl_stats_path(str(root / context.config('analysis.pt.tl_processed_counts_path')))
    counts = pd.read_csv(source, dtype={'gtfs_code': str}, usecols=['gtfs_code', 'boardings_raw_mean', 'alightings_raw_mean'])
    codes = set(counts.loc[(counts.boardings_raw_mean + counts.alightings_raw_mean).gt(0), 'gtfs_code'])
    stops = stops.loc[stops.stop_id.isin(codes)].drop_duplicates('stop_id').copy()
    fallback_count = 0
    if authority == 'TPG':
        # Older counted stops can be absent from the current GTFS. Use their
        # supplied TPG coordinates before declaring them ungeocoded.
        source_stops = pd.read_csv(
            root / context.config('analysis.pt.tpg_data') / 'TPG_stops_info/tpg_Arrets.csv',
            sep=';', encoding='latin1',
        )
        code = pd.to_numeric(source_stops.CodeDidoc, errors='coerce').astype('Int64').astype(str)
        missing = codes - set(stops.stop_id)
        source_stops = source_stops.loc[code.isin(missing)].copy()
        source_stops['stop_id'] = code.loc[source_stops.index]
        source_stops = source_stops.dropna(subset=['Longitude', 'Latitude']).drop_duplicates('stop_id')
        fallback = gpd.GeoDataFrame(
            {'stop_id': source_stops.stop_id, 'stop_name': source_stops.NomArret},
            geometry=gpd.points_from_xy(source_stops.Longitude, source_stops.Latitude), crs=4326,
        ).to_crs(2056)
        fallback_count = len(fallback)
        stops = pd.concat([stops, fallback], ignore_index=True)
    if stops.empty:
        raise ValueError(f'No geocoded {authority} count stops available to build a destination area')
    radius = float(context.config('analysis.pt.dib_destination_buffer_m'))
    if radius < 0:
        raise ValueError('analysis.pt.dib_destination_buffer_m must be nonnegative')
    # A convex envelope keeps the geometry simple and preserves every stop's buffer.
    envelope = stops.geometry.union_all().convex_hull
    polygon = envelope.buffer(radius)
    return stops[['stop_id', 'stop_name', 'geometry']], polygon, dict(
        source=str(source), counted_stop_ids=len(codes), geocoded_stops=len(stops),
        ungeocoded_stop_ids=sorted(codes - set(stops.stop_id)), source_coordinate_fallbacks=fallback_count, buffer_m=radius,
        method='Convex hull of all positive-count stops plus buffer, EPSG:2056', area_km2=polygon.area / 1e6,
    )


def feature_values(frame):
    features = frame[MEAN_METRICS].astype(float).copy()
    for name in inputs.BOARDING_COLUMNS:
        features['uses_' + name] = frame[name].gt(0).astype(float)
    for number in range(5):
        features[f'transfers_{number}'] = frame.transfers.clip(upper=4).eq(number).astype(float)
    return features


def weighted_statistics(frame, samples, rng):
    """All journeys of a resampled respondent travel together; never weight twice."""
    values = feature_values(frame)
    weights = frame.weight.to_numpy()
    estimate = np.average(values, axis=0, weights=weights)
    contributions = values.mul(weights, axis=0).groupby(frame.person_id).sum()
    denominators = frame.groupby('person_id').weight.sum().reindex(contributions.index).to_numpy()
    n = len(denominators)
    lower = upper = np.full(len(values.columns), np.nan)
    if frame.source.iloc[0] == 'Microcensus' and n >= 2:
        draws = []
        numerator = contributions.to_numpy()
        for start in range(0, samples, 32):
            indices = rng.integers(n, size=(min(32, samples - start), n))
            draws.append(numerator[indices].sum(axis=1) / denominators[indices].sum(axis=1, keepdims=True))
        lower, upper = np.quantile(np.concatenate(draws), [.025, .975], axis=0)
    statistics = pd.DataFrame(dict(metric=values.columns, estimate=estimate, lower=lower, upper=upper))
    support = dict(trips=len(frame), persons=n, weight_sum=weights.sum(),
                   effective_respondents=denominators.sum() ** 2 / (denominators ** 2).sum())
    return statistics, support


def summarize_journeys(journeys, samples, rng):
    statistics, support = [], []
    for source, all_trips in journeys.groupby('source', sort=True):
        groups = [('All', all_trips)] + [(band, group) for band, group in all_trips.groupby('distance_band', observed=True)]
        for band, frame in groups:
            result, sample = weighted_statistics(frame, samples, rng)
            statistics.append(result.assign(source=source, distance_band=band))
            support.append(dict(source=source, distance_band=band, **sample))
    return pd.concat(statistics, ignore_index=True), pd.DataFrame(support)


def distance_standardization(statistics, support, minimum):
    mz = support.loc[support.source.eq('Microcensus') & ~support.distance_band.eq('All')].set_index('distance_band')
    sim = support.loc[support.source.eq('MATSim') & ~support.distance_band.eq('All')].set_index('distance_band')
    common = mz.index[mz.persons.ge(minimum) & mz.index.isin(sim.index)]
    if not len(common):
        return pd.DataFrame(columns=['metric', 'microcensus', 'matsim', 'difference', 'survey_weight_coverage', 'bands'])
    weights = mz.loc[common, 'weight_sum'] / mz.loc[common, 'weight_sum'].sum()
    rows = []
    for metric in MEAN_METRICS:
        estimates = statistics.loc[statistics.metric.eq(metric) & statistics.distance_band.isin(common)]
        table = estimates.pivot(index='distance_band', columns='source', values='estimate').reindex(common)
        means = table.mul(weights, axis=0).sum()
        rows.append(dict(metric=metric, microcensus=means.Microcensus, matsim=means.MATSim,
                         difference=means.MATSim - means.Microcensus,
                         survey_weight_coverage=mz.loc[common, 'weight_sum'].sum() / mz.weight_sum.sum(),
                         bands=', '.join(common)))
    return pd.DataFrame(rows)


def plot_dashboard(statistics, support, path, authority, minimum):
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False}):
        fig, axes = plt.subplots(3, 3, figsize=(20, 16))
        top = statistics.loc[statistics.distance_band.eq('All')]
        draw_bars(axes[0, 0], top, [f'transfers_{n}' for n in range(5)], ['0', '1', '2', '3', '4+'],
                  'A   Transfer-count distribution', 'Share of PT trips', percent=True)
        draw_bars(axes[0, 1], top, inputs.BOARDING_COLUMNS, MODE_LABELS,
                  'B   Vehicle boardings per PT trip', 'Mean boardings / PT trip')
        draw_bars(axes[0, 2], top, ['uses_' + mode for mode in inputs.BOARDING_COLUMNS], MODE_LABELS,
                  'C   PT trips using each mode', 'Share of PT trips', percent=True)
        panels = [('transfers', 'D   Transfers by distance'), ('bus', 'E   Bus boardings by distance'),
                  ('rail', 'F   Rail boardings by distance'), ('tram_metro', 'G   Tram / metro boardings by distance'),
                  ('travel_time_min', 'H   Total journey time by distance')]
        for ax, (metric, title) in zip(axes.flat[3:8], panels):
            draw_distance(ax, statistics, support, metric, title, minimum)
        draw_distance_composition(axes[2, 2], support)
        for ax in axes.flat:
            ax.grid(axis='y', color='#e2e8f0')
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=6)
            ax.spines[['left', 'bottom']].set_color('#cbd5e1')
        sample = support.loc[support.distance_band.eq('All')].set_index('source')
        mz, sim = sample.loc['Microcensus'], sample.loc['MATSim']
        fig.suptitle(f'{authority} destination area · PT journey and routing diagnostics',
                     x=.065, y=.98, ha='left', fontsize=22, fontweight='bold')
        fig.text(.065, .945, f'Microcensus 2015: {int(mz.trips):,} trips / {int(mz.persons):,} respondents '
                 f'(effective respondents {mz.effective_respondents:.0f})     |     MATSim: {int(sim.trips):,} trips',
                 fontsize=12, color='#475569')
        fig.legend(handles=[Line2D([0], [0], color=SOURCE_COLORS['Microcensus'], lw=2, label='Microcensus · person weighted'),
                            Line2D([0], [0], color=SOURCE_COLORS['MATSim'], lw=2, ls='--', label='MATSim')],
                   loc='upper left', bbox_to_anchor=(.06, .934), ncol=2, frameon=False, fontsize=11)
        fig.subplots_adjust(left=.065, right=.98, top=.875, bottom=.105, hspace=.5, wspace=.29)
        fig.text(.065, .025,
                 'Same destination polygon in both sources; Swiss residents aged 6+, main-mode PT, positive Euclidean distance. '
                 'Transfers = vehicle boardings − 1.\n'
                 f'Black bars / grey bands: pointwise 95% respondent-bootstrap intervals. '
                 f'Survey distance points with <{minimum} respondents are omitted; empty groups are gaps.\n'
                 'Tram / metro groups simulation tram, metro and subway; the survey does not identify metro separately. '
                 'Mode-use shares may sum above 100% because trips can use several modes.\n'
                 'These are independent trip samples from different years. Differences also reflect OD composition, demand and service changes; '
                 'see the distance-standardized comparison in report.html.', fontsize=9, color='#475569', linespacing=1.6)
        fig.savefig(path, dpi=180, facecolor='white')
        plt.close(fig)


def draw_bars(ax, statistics, metrics, labels, title, ylabel, percent=False):
    positions = np.arange(len(metrics))
    for offset, source in [(-.18, 'Microcensus'), (.18, 'MATSim')]:
        table = statistics.loc[statistics.source.eq(source)].set_index('metric').reindex(metrics)
        bars = ax.bar(positions + offset, table.estimate, .34, color=SOURCE_COLORS[source])
        if source == 'Microcensus':
            error = np.maximum(0, np.array([table.estimate - table.lower, table.upper - table.estimate]))
            ax.errorbar(positions + offset, table.estimate, yerr=error, fmt='none', color='#111827', capsize=3, lw=.8)
        text = [f'{v:.1%}' if percent else f'{v:.2f}' for v in table.estimate]
        if source == 'Microcensus':
            for position, label, (_, row) in zip(positions + offset, text, table.iterrows()):
                top = max(row.estimate, row.upper) if np.isfinite(row.upper) else row.estimate
                ax.annotate(label, (position, top), xytext=(0, 5), textcoords='offset points',
                            ha='center', fontsize=8)
        else:
            ax.bar_label(bars, labels=text, fontsize=8, padding=4)
    ax.set_xticks(positions, labels, fontsize=9)
    ax.set_title(title, loc='left', fontsize=12, fontweight='bold', pad=15)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(ax.get_ylim()[1] * 1.16, .1))
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1))


def draw_distance(ax, statistics, support, metric, title, minimum):
    for source in ['Microcensus', 'MATSim']:
        table = statistics.loc[statistics.source.eq(source) & statistics.metric.eq(metric)].set_index('distance_band')
        table = table.reindex(DISTANCE_LABELS).copy()
        if source == 'Microcensus':
            sample = support.loc[support.source.eq(source)].set_index('distance_band').reindex(DISTANCE_LABELS)
            table.loc[~sample.persons.ge(minimum), ['estimate', 'lower', 'upper']] = np.nan
            ax.fill_between(range(len(table)), table.lower, table.upper, color=SOURCE_COLORS[source], alpha=.13)
        ax.plot(range(len(table)), table.estimate, marker='o', ms=4, lw=2,
                color=SOURCE_COLORS[source], ls='-' if source == 'Microcensus' else '--')
    ax.set_xticks(range(len(DISTANCE_LABELS)), DISTANCE_LABELS)
    ax.set_xlabel('Euclidean OD distance (km)')
    ax.set_ylabel(METRIC_LABELS[metric])
    ax.set_title(title, loc='left', fontsize=12, fontweight='bold', pad=15)
    ax.set_ylim(bottom=0)


def draw_distance_composition(ax, support):
    for source in ['Microcensus', 'MATSim']:
        table = support.loc[support.source.eq(source) & ~support.distance_band.eq('All')].set_index('distance_band')
        shares = table.weight_sum / table.weight_sum.sum()
        ax.plot(range(len(DISTANCE_LABELS)), shares.reindex(DISTANCE_LABELS, fill_value=0),
                color=SOURCE_COLORS[source], lw=2, marker='o', ms=4, ls='-' if source == 'Microcensus' else '--')
    ax.set_xticks(range(len(DISTANCE_LABELS)), DISTANCE_LABELS)
    ax.set_xlabel('Euclidean OD distance (km)')
    ax.set_ylabel('Share of selected PT trips')
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylim(bottom=0)
    ax.set_title('I   Trip-distance composition', loc='left', fontsize=12, fontweight='bold', pad=15)


def plot_distance_distribution(support, path, authority):
    """Compare normalized distance frequencies for the exact selected cohorts."""
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False}):
        fig, ax = plt.subplots(figsize=(11, 6))
        positions = np.arange(len(DISTANCE_LABELS))
        for offset, source in [(-.19, 'Microcensus'), (.19, 'MATSim')]:
            table = support.loc[support.source.eq(source)].set_index('distance_band')
            weights = table.reindex(DISTANCE_LABELS).weight_sum.fillna(0)
            shares = weights / weights.sum()
            label = 'Microcensus · person weighted' if source == 'Microcensus' else source
            bars = ax.bar(positions + offset, shares, .36, color=SOURCE_COLORS[source], label=label)
            ax.bar_label(bars, labels=[f'{value:.1%}' for value in shares], padding=4, fontsize=10)
        ax.set_xticks(positions, DISTANCE_LABELS)
        ax.set_xlabel('Euclidean OD distance (km)')
        ax.set_ylabel('Share of selected PT trips')
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
        ax.grid(axis='y', color='#e2e8f0')
        ax.set_axisbelow(True)
        ax.legend(frameon=False)
        ax.set_title(f'{authority} destination area · Trip-distance distribution',
                     loc='left', fontsize=16, fontweight='bold', pad=20)
        fig.text(.09, .025, 'Same selected destination area in both sources; Swiss residents aged 6+, main-mode PT.\n'
                 'Shares are normalized within each source. The final bin includes all trips of 20 km or more.',
                 fontsize=9, color='#475569')
        fig.tight_layout(rect=(0, .09, 1, 1))
        fig.savefig(path, dpi=180, facecolor='white')
        plt.close(fig)


def plot_area_and_support(stops, polygon, support, path, authority):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={'width_ratios': [1, 1.2]})
    gpd.GeoSeries([polygon], crs=2056).plot(ax=axes[0], color='#eff6ff', edgecolor='#2563eb', linewidth=1.5)
    stops.plot(ax=axes[0], color='#d97706', markersize=6, alpha=.7)
    axes[0].set_aspect('equal')
    axes[0].set_axis_off()
    axes[0].set_title(f'{authority} count-stop envelope + destination buffer', loc='left', fontweight='bold')
    table = support.pivot(index='distance_band', columns='source', values=['trips', 'persons'])
    table = table.reindex(['All', *DISTANCE_LABELS]).fillna(0)
    rows = [[band, f'{row[("trips", "Microcensus")]:,.0f}', f'{row[("persons", "Microcensus")]:,.0f}',
             f'{row[("trips", "MATSim")]:,.0f}'] for band, row in table.iterrows()]
    axes[1].set_axis_off()
    display = axes[1].table(cellText=rows, colLabels=['OD km', 'MZ trips', 'MZ persons', 'MATSim trips'],
                            loc='center', cellLoc='right', colLoc='right', bbox=[0, .15, 1, .65])
    display.auto_set_font_size(False)
    display.set_fontsize(11)
    for (row, column), cell in display.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor('#e2e8f0' if row == 0 else ('#f1f5f9' if row % 2 else 'white'))
        if row == 0:
            cell.set_text_props(fontweight='bold')
    axes[1].set_title('Unweighted sample support · not population totals', loc='left', fontweight='bold')
    fig.text(.07, .04, 'The same polygon selects trip destinations in both sources; origins may be anywhere. '
             'Gold dots: all geocoded positive-count stops, including stops without simulated passengers.', fontsize=9, color='#475569')
    fig.subplots_adjust(left=.04, right=.97, top=.9, bottom=.15, wspace=.12)
    fig.savefig(path, dpi=160, facecolor='white')
    plt.close(fig)


def write_report(output, statistics, support, standardized, metadata, authority):
    aggregate = statistics.loc[statistics.distance_band.eq('All') & statistics.metric.isin(MEAN_METRICS)]
    survey = aggregate.loc[aggregate.source.eq('Microcensus')].set_index('metric').reindex(MEAN_METRICS)
    simulated = aggregate.loc[aggregate.source.eq('MATSim')].set_index('metric').reindex(MEAN_METRICS)
    global_table = pd.DataFrame({
        'Microcensus': survey.estimate,
        'Microcensus 95% CI lower': survey.lower,
        'Microcensus 95% CI upper': survey.upper,
        'MATSim': simulated.estimate,
    })
    global_table.index = [METRIC_LABELS[metric] for metric in global_table.index]
    actions = []
    if not standardized.empty:
        values = standardized.set_index('metric')
        for metric, action in [
            ('transfers', 'Inspect transfer penalties, access/transfer walking rules and service connectivity; compare routes on the same OD/time before changing penalties.'),
            ('bus', 'Inspect bus versus rail/tram impedance, access-stop choice and route coverage. A low bus count alone does not identify a wrong bus-time coefficient.'),
            ('rail', 'Inspect rail versus local PT alternatives and access/egress choices; verify timetable and line-mode classification.'),
            ('travel_time_min', 'Inspect waiting and access/egress times, service-day alignment and long detours; total journey time includes walking and waiting.'),
        ]:
            row = values.loc[metric]
            actions.append(dict(metric=METRIC_LABELS[metric], survey=row.microcensus, simulation=row.matsim,
                                difference=row.difference, diagnostic=action))
    else:
        actions.append(dict(diagnostic='Insufficient common distance-bin survey support for standardization. Inspect sample_support.csv before interpreting routing differences.'))
    coverage = (f'{standardized.survey_weight_coverage.iloc[0]:.1%}' if not standardized.empty else '0%')
    interval = html.escape(metadata['interval'])
    area = metadata['destination_area']
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>{authority} PT routing diagnostics</title>
<style>body{{font:16px/1.55 system-ui;color:#1e293b;max-width:1500px;margin:36px auto;padding:0 24px;background:#f8fafc}}
h1,h2{{color:#0f172a}}section{{background:white;border:1px solid #e2e8f0;border-radius:12px;padding:24px;margin:24px 0}}
img{{width:100%;height:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:10px;text-align:left;border-bottom:1px solid #e2e8f0}}
th{{background:#f1f5f9}}a{{color:#2563eb}}.scroll{{overflow:auto}}</style>
<h1>{authority} destination area · PT routing diagnostics</h1>
<p>Microcensus 2015 versus MATSim. Swiss residents aged 6+, selected survey day type, main-mode PT and positive Euclidean OD distance.
The same count-stop envelope selects destinations in both sources; origins are unrestricted.</p>
<section><h2>Journey structure and distance</h2><img src="routing_diagnostics.png" alt="Nine-panel PT routing diagnostic">
<p>All survey estimates use processed person weights. {interval}. Intervals are conditional on the empirical sample,
not a reproduction of the full survey sampling design; zero observed use cannot establish a zero population share.
MATSim is a simulated sample: no sampling interval is claimed for it. Full-population scaling cancels in per-trip means and shares.
All distance-based diagnostics use a single final bin for trips of 20 km or more.</p></section>
<section><h2>Selected trip-distance distribution</h2>
<img src="trip_distance_distribution.png" alt="MATSim and person-weighted microcensus trip-distance shares">
<p>Both distributions use the same destination-area selection as the routing diagnostics. Shares are normalized separately
within each source, using microcensus person weights rather than raw survey trip counts.</p></section>
<section><h2>Aggregate per-trip metrics</h2>{global_table.to_html(float_format=lambda x: f'{x:.3f}', na_rep='—', border=0)}
<p>Microcensus confidence bounds are the 2.5th and 97.5th percentiles of the person-weighted respondent bootstrap.
An em dash indicates an undefined interval when fewer than two respondents contribute.</p>
<p>Mode-use shares count trips using a mode at least once; mean boardings also count repeated boardings of the same mode.
A walking leg is not a boarding. Transfers equal vehicle boardings minus one. Trips without a valid vehicle segment are excluded and audited.</p></section>
<section><h2>Compare the same distance mix before tuning routing</h2>
<p>Within distance bands with at least {metadata['distance_minimum_survey_persons']} survey respondents and available MATSim trips,
both sets of conditional means use the survey's weighted distance-bin shares. These bands cover {coverage} of selected survey trip weight.
This controls only coarse trip distance, not OD pairs, departure times or purpose. The figures show the original distributions.</p>
<div class="scroll">{pd.DataFrame(actions).to_html(index=False, float_format=lambda x: f'{x:.3f}', border=0)}</div>
<p>These diagnostics identify discrepancies to investigate. They do not uniquely estimate a routing parameter:
survey-year differences, demand composition and timetable changes can produce similar patterns.
In Lausanne, metro is not separately coded in MZ; the explicit tram/metro grouping is an approximation to inspect before tuning modal penalties.</p></section>
<section><h2>Destination area and sample support</h2><img src="destination_area_and_samples.png" alt="Destination polygon and sample sizes">
<p>Convex hull of all {area['geocoded_stops']} geocoded positive-count stops plus {area['buffer_m']:g} m,
covering {area['area_km2']:.1f} km². Ungeocoded stop IDs: {html.escape(str(area['ungeocoded_stop_ids']))}.
The area does not depend on MATSim passenger counts or successful operator matching. The envelope also contains gaps between stops.</p></section>
<section><h2>Reproducible data</h2><p>
<a href="routing_statistics.csv">All estimates and intervals</a> · <a href="sample_support.csv">Sample support</a> ·
<a href="distance_standardized_metrics.csv">Distance-standardized metrics</a> · <a href="destination_area.geojson">Destination polygon</a> ·
<a href="counted_stops.geojson">Counted stops</a> · <a href="selected_journeys.parquet">Selected journeys</a> · <a href="routing_methods.json">Methods and input audit</a>
</p><p>Processed survey identifiers can change during diary cleaning. Vehicle stages are aligned by person and journey times;
raw trip numbers are never assumed to equal cleaned trip numbers. Survey mode codes follow the existing microcensus PT definitions.
Simulation vehicle modes come from the matching transit line and route in the simulated schedule. Other/unresolved modes remain visible.</p></section></html>'''
    (output / 'report.html').write_text(page)


def routing_fingerprint(context, authority):
    root = Path(__file__).parent
    helper_sources = [Path(__file__), Path(inputs.__file__), Path(dib_comparison.__file__)]
    for directory in ['TPG_comparison', 'TL_comparison']:
        helper_sources += list((root / directory).glob('*.py'))
    digest = hashlib.sha256(b''.join(path.read_bytes() for path in sorted(set(helper_sources))))
    data = Path(context.config('data_path'))
    folder = data / context.config(f'analysis.pt.{authority.lower()}_processed_counts_path')
    paths = [folder] if folder.is_file() else list(folder.glob('*.csv'))
    if authority == 'TPG':
        paths += list((data / context.config('analysis.pt.tpg_data') / 'TPG_stops_info').glob('*.csv'))
    digest.update(inputs.file_fingerprint(paths).encode())
    return digest.hexdigest()
