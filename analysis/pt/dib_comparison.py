"""DIB four-panel PT diagnostics using the existing authority matching rules."""
import hashlib
import json
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

from analysis.pt.TPG_comparison import comparison_passenger_counts_geneva as tpg
from analysis.pt.TL_comparison import comparison_passenger_counts_lausanne as tl

MODE_NAMES = {'bus': 'Bus', 'trolleybus': 'Trolleybus', 'tram': 'Tram',
              'subway': 'Metro', 'metro': 'Metro', 'rail': 'Rail', 'train': 'Rail', 'LEB': 'Rail'}
REFERENCE_COLOR = '#475569'
SIMULATED_COLOR = '#2563eb'


def build_data(context, authority):
    """Reuse the original readers and matched cohorts without running their plots."""
    root = Path(context.config('data_path'))
    override = context.config('analysis.pt.dib_simulation_path')
    simulation = Path(override) if override else (
        Path(context.config('output_path')) / context.config('output_id') / context.config('simulation_directory'))
    key = authority.lower()
    cfg = tpg.Config(
        gtfs_path=str(Path(context.path('data.gtfs.cleaned')) / 'output'),
        perimeter_shapefile=str(root / context.config(f'analysis.pt.{key}_perimeter')),
        tpg_data_path=str(root / context.config('analysis.pt.tpg_data')) if authority == 'TPG' else '',
        matsim_output_folder=str(simulation),
        processed_counts_path=str(root / context.config(f'analysis.pt.{key}_processed_counts_path')),
        input_downsampling=context.config('input_downsampling'),
        min_stop_avg_events=context.config('analysis.pt.min_stop_avg_events'),
        min_stop_active_hours=context.config('analysis.pt.min_stop_active_hours'),
        night_hours=context.config('analysis.pt.night_hours'),
        counts_source=context.config('analysis.pt.counts_source'),
        sbb_path=str(root / context.config('analysis.pt.sbb_path')) if context.config('analysis.pt.include_sbb') else None,
    )
    data = tpg.PtData(cfg)
    year = context.config('analysis.pt.tpg_year') if authority == 'TPG' else 2024
    if data.counts_in(data.stops_in_perimeter).empty:
        return data, pd.DataFrame(), comparison_directory(simulation, authority, year), year
    if authority == 'TPG':
        year = context.config('analysis.pt.tpg_year')
        _, _, frame, _, _ = tpg.stages._build_tpg_mofr(data, year)
        # Same operator selection used by _build_tpg_mofr, not all lines sharing a name.
        modes = tpg_line_modes(data)
        lines = frame.line_direction.astype(str).str.replace(r'_[HR]$', '', regex=True)
        frame = frame.assign(mode=lines.map(modes).map(MODE_NAMES).fillna('Other PT'))
    else:
        year = 2024
        frame = tl.build_tl_mofr(data, tl.resolve_tl_stats_path(cfg.processed_counts_path))
        frame = frame.assign(mode=frame.submode.map(MODE_NAMES).fillna('Other PT'))
    # Match the original stop-hour table's perimeter and 00:00–24:00 coverage.
    frame = frame.loc[frame.gtfs_code.isin(data.stops_in_perimeter) & frame.hour.between(0, 23)].copy()
    return data, frame, comparison_directory(simulation, authority, year), year


def comparison_directory(simulation, authority, year):
    """Count and microcensus diagnostics share one versioned operator directory."""
    return Path(simulation) / f'dib_pt_comparison_{authority.lower()}_{year}'


def tpg_line_modes(data):
    # Direction matching aggregates away line_id. Classify from the same selected
    # operator lines before that aggregation, preserving the existing selection.
    counts = data.counts_in(data.stops_in_perimeter, own_lines_only=True)
    lines = pd.read_csv(Path(data.cfg.tpg_data_path) / 'TPG_stops_info/tpg_Lignes-arrêts_2024.csv')
    lines = lines.merge(data.tpg_stops[['stop_code', 'gtfs_code']], left_on='Code', right_on='stop_code', how='inner')
    lines = lines.rename(columns={'Ligne': 'line_name'})[['line_name', 'gtfs_code']]
    lines['gtfs_code'] = lines.gtfs_code.astype(str)
    counts['stop_id_gtfs_base'] = counts.stop_id_gtfs.astype(str).str.split(':').str[0]
    selected = tpg.stages.line_matching.select_line_ids(counts, lines, data.stop_coordinates, label='TPG')
    return tl.line_modes_of(selected, data.line_modes)


def hourly_tables(frame):
    """Daily totals and hourly means on one fixed cohort for all three metrics."""
    tables = {}
    for label, prefixes in [('Total movements', ['boardings', 'alightings']),
                            ('Boardings', ['boardings']), ('Alightings', ['alightings'])]:
        values = pd.DataFrame({'hour': frame.hour,
            'counts': sum(frame[p + '_raw_mean'] for p in prefixes),
            'matsim': sum(frame[p + '_matsim'] for p in prefixes),
            'variance': sum(frame[p + '_raw_std'] ** 2 for p in prefixes)})
        table = values.groupby('hour').sum().reindex(range(24), fill_value=0)
        table['lower'] = (table.counts - 1.96 * np.sqrt(table.variance)).clip(lower=0)
        table['upper'] = table.counts + 1.96 * np.sqrt(table.variance)
        tables[label] = table
    return tables


def rail_station_totals(data, year, day):
    """SBB station frequency versus rail-only simulation movements, in the perimeter."""
    if not data.cfg.sbb_path:
        return pd.DataFrame(columns=['uic', 'station', 'sbb_year', 'counts', 'matsim'])
    stations = tpg.stages.sbb.load_station_counts(data.cfg.sbb_path, year, day)
    points = gpd.GeoSeries(gpd.points_from_xy(stations.lon, stations.lat), crs=4326)
    perimeter = gpd.read_file(data.cfg.perimeter_shapefile).to_crs(4326).geometry.union_all()
    stations = stations.loc[points.within(perimeter)].copy()
    rail_lines = {line for line, mode in data.line_modes.items() if MODE_NAMES.get(mode) == 'Rail'}
    # A scheduled station with zero passengers is a valid zero. Unmatched stations
    # are omitted from both series instead of being turned into simulated zeros.
    scheduled = set()
    for (line, _), stops in data.route_stops.items():
        if line in rail_lines:
            scheduled.update(str(data.stop_alias.get(str(stop).split('.')[0], str(stop).split('.')[0])).split(':')[0] for stop in stops)
    stations = stations.loc[stations.uic.astype(str).isin(scheduled)].copy()
    counts = data.matsim_counts.loc[data.matsim_counts.line_id.isin(rail_lines)].copy()
    counts['uic'] = counts.stop_id_gtfs.astype(str).str.split(':').str[0]
    totals = counts.groupby('uic')[['boardings', 'alightings']].sum().sum(axis=1) / data.cfg.input_downsampling
    stations['matsim'] = stations.uic.map(totals).fillna(0.)
    return stations.rename(columns={'sbb_total': 'counts'})


def mode_totals(frame, stations):
    """Daily mode totals; replace overlapping local rail stations with SBB totals."""
    base = frame.copy()
    replaced = 0
    if not stations.empty:
        overlap = base['mode'].eq('Rail') & base.gtfs_code.astype(str).str.split(':').str[0].isin(stations.uic.astype(str))
        replaced = int(base.loc[overlap, 'gtfs_code'].nunique())
        base = base.loc[~overlap]
    rows = base.assign(counts=base.boardings_raw_mean + base.alightings_raw_mean,
                       matsim=base.boardings_matsim + base.alightings_matsim)
    result = rows.groupby('mode')[['counts', 'matsim']].sum()
    if not stations.empty:
        if 'Rail' not in result.index:
            result.loc['Rail'] = 0.
        result.loc['Rail'] += stations[['counts', 'matsim']].sum()
    order = ['Bus', 'Trolleybus', 'Tram', 'Metro', 'Rail', 'Other PT']
    return result.reindex([mode for mode in order if mode in result.index]), replaced


def ratio(simulated, observed):
    return 100 * simulated / observed if observed > 0 else np.nan


def plot_dashboard(tables, modes, output, authority, year, rail_note, include_sbb=False):
    """Separate daily scorecards and curves; SBB contributes only to mode bars."""
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False}):
        fig, axes = plt.subplots(2, 2, figsize=(17, 11))
        formatter = FuncFormatter(lambda value, _: f'{value:,.0f}')
        summary = []
        for ax, (label, table), letter in zip(axes.flat, tables.items(), 'ABC'):
            observed, simulated = table[['counts', 'matsim']].sum()
            percent = ratio(simulated, observed)
            summary.append(dict(metric=label, counts=observed, matsim=simulated, matsim_percent_of_counts=percent))
            ax.set_title(f'{letter}   {label}', loc='left', fontweight='bold', pad=66)
            ax.text(0, 1.055, f'{authority} counts  {observed:,.0f}     MATSim  {simulated:,.0f}\n'
                    + (f'MATSim / counts  {percent:.1f}%' if np.isfinite(percent) else 'MATSim / counts  n/a'),
                    transform=ax.transAxes, fontsize=11, linespacing=1.6,
                    bbox=dict(boxstyle='round,pad=0.55', facecolor='#f1f5f9', edgecolor='none'))
            ax.fill_between(table.index, table.lower, table.upper, color=REFERENCE_COLOR, alpha=.12)
            ax.plot(table.index, table.counts, color=REFERENCE_COLOR, lw=2, label=f'{authority} {year} counts')
            ax.plot(table.index, table.matsim, color=SIMULATED_COLOR, lw=2, ls='--', label='MATSim (scaled)')
            ax.set_xticks(range(0, 24, 3))
            ax.set_xlim(0, 23)
            ax.set_xlabel('Hour of service day')
            ax.set_ylabel('Passenger movements / hour' if label == 'Total movements' else label + ' / hour')
            ax.yaxis.set_major_formatter(formatter)
            ax.grid(axis='y', color='#e2e8f0')
            ax.set_axisbelow(True)
            ax.legend(frameon=False, fontsize=9)

        ax = axes[1, 1]
        positions = np.arange(len(modes))
        width = .34
        ax.set_title('D   Daily movements by transport mode', loc='left', fontweight='bold', pad=66)
        cohort_note = ('Operator counts plus matched SBB rail stations (bars only).'
                       if include_sbb else 'Same matched operator cohort as A–C.')
        ax.text(0, 1.055, cohort_note + '\n100% = simulated and observed totals agree.',
                transform=ax.transAxes, fontsize=10, linespacing=1.6)
        for offset, column, color, label in [
            (-width / 2, 'counts', REFERENCE_COLOR, 'Counts'),
            (width / 2, 'matsim', SIMULATED_COLOR, 'MATSim (scaled)'),
        ]:
            bars = ax.bar(positions + offset, modes[column], width, color=color, label=label)
            ax.bar_label(bars, labels=[f'{v:,.0f}' for v in modes[column]], padding=4, fontsize=8)
        largest = float(modes.to_numpy().max()) if len(modes) else 0
        for i, (_, row) in enumerate(modes.iterrows()):
            percent = ratio(row.matsim, row.counts)
            ax.text(i, max(row.counts, row.matsim) + largest * .115,
                    f'{percent:.1f}%' if np.isfinite(percent) else 'n/a', ha='center',
                    fontsize=11, fontweight='bold', color=SIMULATED_COLOR)
        ax.set_xticks(positions, modes.index)
        ax.set_ylim(0, max(largest * 1.35, 1))
        ax.set_ylabel('Boardings + alightings / day')
        ax.yaxis.set_major_formatter(formatter)
        ax.grid(axis='y', color='#e2e8f0')
        ax.set_axisbelow(True)
        ax.legend(frameon=False)
        fig.suptitle(f'{authority} · observed and simulated passenger movements',
                     x=.065, ha='left', fontsize=20, fontweight='bold')
        fig.subplots_adjust(top=.82, bottom=.17, left=.065, right=.98, hspace=.85, wspace=.25)
        fig.text(.065, .035,
                 'A–C: original matched operator stops and 24-hour coverage; SBB is excluded. '
                 'Shading: reference mean ± 1.96 SD.\n' + rail_note +
                 '\nRatios compare daily totals; passenger movements include transfers and are not unique travellers.',
                 fontsize=9, color='#475569', linespacing=1.5)
        fig.savefig(output, dpi=180, facecolor='white')
        plt.close(fig)
    return pd.DataFrame(summary)


def execute_comparison(context, authority):
    data, frame, folder, year = build_data(context, authority)
    folder.mkdir(parents=True, exist_ok=True)
    if frame.empty:
        reason = f'{authority}: no matched passenger observations in this simulation extent.'
        (folder / 'counts_unavailable.txt').write_text(reason)
        return dict(done=True, skipped=True, reason=reason, path=str(folder))
    tables = hourly_tables(frame)
    sbb_year = context.config('analysis.pt.sbb_year' if authority == 'TPG' else 'analysis.pt.tl_sbb_year')
    stations = rail_station_totals(data, sbb_year, context.config('specific_day_scenario'))
    modes, replaced = mode_totals(frame, stations)
    if stations.empty:
        note = 'No matched SBB station reference available; mode bars use operator counts only.'
    else:
        years = ', '.join(map(str, sorted(stations.sbb_year.unique())))
        note = (f'Rail bars add {len(stations)} matched SBB stations (reference year(s): {years}); '
                f'{replaced} overlapping local-rail stations replaced on both sides.')
    summary = plot_dashboard(
        tables, modes, folder / f'{authority.lower()}_global_hourly_comparison.png',
        authority, year, note, include_sbb=not stations.empty,
    )
    for label, table in tables.items():
        table.to_csv(folder / (label.lower().replace(' ', '_') + '_hourly.csv'), index_label='hour')
    summary.to_csv(folder / 'daily_totals.csv', index=False)
    modes.assign(matsim_percent_of_counts=[ratio(row.matsim, row.counts) for row in modes.itertuples()]).to_csv(
        folder / 'mode_totals.csv', index_label='mode',
    )
    stations.to_csv(folder / 'sbb_station_counts.csv', index=False)
    (folder / 'methods.json').write_text(json.dumps(dict(
        reference=authority, year=year, sbb_note=note,
        simulation_path=data.cfg.matsim_output_folder, input_downsampling=data.cfg.input_downsampling,
        hourly_cohort='Original authority matching, active-stop filters and perimeter; SBB excluded',
        mode_cohort='Same authority rows, with matched rail-only SBB station totals; overlapping local rail replaced',
    ), indent=2))
    return dict(done=True, path=str(folder))


def fingerprint(context, authority):
    digest = hashlib.sha256(Path(__file__).read_bytes())
    root = Path(__file__).parent
    for directory in ['TPG_comparison', 'TL_comparison']:
        for path in sorted((root / directory).glob('*.py')):
            digest.update(path.read_bytes())
    digest.update((root / 'counts_matching.py').read_bytes())
    data_root = Path(context.config('data_path'))
    key = authority.lower()
    processed = data_root / context.config(f'analysis.pt.{key}_processed_counts_path')
    paths = [processed] if processed.is_file() else list(processed.glob('*.csv'))
    perimeter = data_root / context.config(f'analysis.pt.{key}_perimeter')
    # Include shapefile sidecars, whose geometries and projection can change.
    paths += list(perimeter.parent.glob(perimeter.stem + '.*'))
    if authority == 'TPG':
        crosswalks = data_root / context.config('analysis.pt.tpg_data') / 'TPG_stops_info'
        paths += list(crosswalks.glob('*.csv'))
    override = context.config('analysis.pt.dib_simulation_path')
    sim = Path(override) if override else (
        Path(context.config('output_path')) / context.config('output_id') / context.config('simulation_directory'))
    paths += list(sim.glob('pt_passenger_counts*')) + list(sim.glob('output_transitSchedule*'))
    if context.config('analysis.pt.counts_source') != 'file':
        paths += list(sim.glob('output_events*'))
    if context.config('analysis.pt.include_sbb'):
        paths.append(data_root / context.config('analysis.pt.sbb_path'))
    for path in sorted(paths):
        stat = path.stat()
        digest.update(f'{path.resolve()}:{stat.st_mtime_ns}:{stat.st_size}'.encode())
    return digest.hexdigest()
