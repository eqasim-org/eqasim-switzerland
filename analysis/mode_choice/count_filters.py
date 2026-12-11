"""Production station-footprint filters applied to saved mode-choice passages."""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.counts import target
from analysis.counts.cantons.ch_overrides import STATION_OSM_OVERRIDES
from analysis.counts.matching.station_overrides import station_key
from analysis.counts.run_utils import (filter_data, simulation_exclusion_reasons,
    compute_statistics, create_comprehensive_plot, create_simple_scatter_plot)
from analysis.mode_choice.report import write_index


class RecordedCounts:
    """Read exact input artifacts; never execute upstream pipeline stages."""

    def __init__(self, inputs, output):
        root = Path(inputs['directory'])
        manifest = root / 'analysis_manifest.json'
        if manifest.is_file():
            root = Path(json.loads(manifest.read_text()).get('source_result', root))
        metadata = json.loads((root.parent / 'pipeline.json').read_text())
        counts = Path(inputs['stage_results']['analysis.counts.target']).name.removesuffix('.p')
        self.settings = metadata[counts]['config']
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        pending, seen, self.paths = [counts], set(), {}
        while pending:
            key = pending.pop()
            if key in seen:
                continue
            seen.add(key)
            name = key.split('__')[0]
            if name in self.paths and self.paths[name] != root.parent / (key + '.p'):
                raise ValueError(f'Ambiguous recorded count input: {name}')
            self.paths[name] = root.parent / (key + '.p')
            pending.extend(metadata.get(key, {}).get('dependencies', {}))
        self.loaded = {}

    def stage(self, name):
        if name == 'geneva_counts':
            name = 'analysis.counts.cantons.' + self.config('analysis.counts.geneva_source')
        if name not in self.loaded:
            path = self.paths[name]
            if not path.is_file() and name == 'analysis.counts.cantons.saint_gallen':
                # The old .p metadata was pruned, but its exact producer cache remains.
                path = path.with_suffix('.cache') / 'processed_data.gpkg'
                if not path.is_file():
                    raise FileNotFoundError(path)
                self.loaded[name] = str(path)
            else:
                with path.open('rb') as stream:
                    self.loaded[name] = pickle.load(stream)
        return self.loaded[name]

    def config(self, name):
        return self.settings[name]

    def path(self):
        return str(self.output)


def station_flows(stations, flows):
    """Sum complete station footprints in expanded vehicles/day, exactly once."""
    lookup = flows.set_index('link_id')
    rows = []
    for row in stations.to_dict('records'):
        ids = [str(value) for value in row['link_id']]
        complete = all(value in lookup.index for value in ids)
        row['missing_saved_link_flows'] = not complete
        if complete:
            selected = lookup.loc[ids]
            row['simulated_flow'] = float((selected.final_flow * selected.permlanes * 24).sum())
            row['initial_simulated_flow'] = float((selected.initial_flow * selected.permlanes * 24).sum())
        else:
            row['simulated_flow'] = row['initial_simulated_flow'] = np.nan
        row['directions_represented'] = len(ids)
        if row['city'] == 'ch' and row.get('is_station_override', False):
            groups = STATION_OSM_OVERRIDES[int(station_key(row['id']))]
            row['directions_represented'] = len({group['direction'] for group in groups})
        rows.append(row)
    result = pd.DataFrame(rows)
    with np.errstate(divide='ignore', invalid='ignore'):
        result['pdiff'] = np.trunc((result.simulated_flow - result.flow) / result.flow * 100)
    result.loc[result.flow.eq(0) & result.simulated_flow.eq(0), 'pdiff'] = 0.
    result['pdiff'] = result.pdiff.replace([np.inf, -np.inf], np.nan)
    return result


def generate(context, inputs, flows, calibration, directory, source, sources):
    from analysis.mode_choice.counts import generate as all_targets, COUNT_GROUPS


    # Preserve the complete calibration diagnostics alongside the station report.

    directory = Path(directory)
    all_targets(flows, calibration, directory / 'all_targets', source, sources=sources)

    # Reconstruct observations on their recorded network, without running producers.

    recorded = RecordedCounts(inputs, directory / 'input_audit')
    network = recorded.stage('analysis.counts.matching.network_from_prepare')
    cities = ('aargau', 'bern', 'ch', 'geneva', 'lausanne_transcality', 'luzern',
              'saint_gallen', 'vaud', 'zurich', 'ticino', 'thurgau', 'fribourg')
    frames = [target._load_counts_and_match(recorded, network, city, ch_minimum_months=8) for city in cities]
    stations = pd.concat([frame for frame in frames if frame is not None and not frame.empty], ignore_index=True)
    stations = station_flows(stations, flows.to_pandas())
    stations['_audit_row'] = np.arange(len(stations))

    # Apply the production canton rules before the combined matching and IQR rules.

    reasons = pd.DataFrame(False, index=stations.index,
        columns=['low_volume', 'large_absolute_error', 'percentage_difference'])
    for city, rows in stations.groupby('city'):
        reasons.loc[rows.index] = simulation_exclusion_reasons(rows, city)
    audit = pd.concat([stations, reasons], axis=1)
    candidates = stations.loc[~stations.missing_saved_link_flows & ~reasons.any(axis=1)].copy()
    filtered = filter_data(candidates, network)
    if filtered is None or filtered.empty:
        raise ValueError('No complete station footprints remain after production count filters')
    audit['kept'] = audit._audit_row.isin(filtered._audit_row)
    audit['common_matching_or_iqr_filter'] = (~audit.kept & ~audit.missing_saved_link_flows & ~reasons.any(axis=1))

    # Keep every reconstructed station in the exclusion audit.

    audit.to_pickle(directory / 'station_filter_audit.pkl')
    audit.drop(columns=['geometry'], errors='ignore').to_csv(directory / 'station_filter_audit.csv', index=False)
    summary = {'stations_before': len(stations), 'stations_after': len(filtered),
        'missing_saved_link_flows': int(audit.missing_saved_link_flows.sum()),
        'simulation_filter_reasons': reasons.sum().astype(int).to_dict(),
        'common_matching_or_iqr_filter': int(audit.common_matching_or_iqr_filter.sum())}
    figures, links, table = [], [('All calibration links (unfiltered)', 'all_targets/index.html'),
        ('Station exclusion audit', 'station_filter_audit.csv')], []
    statistics = {}

    # Render production figures for the combined cohort and requested authorities.

    for name, label in [('combined', 'All sources'), *COUNT_GROUPS.items()]:
        selected = filtered if name == 'combined' else filtered.loc[filtered.city.eq(name)]
        if selected.empty:
            continue
        root = directory / name
        root.mkdir(exist_ok=True)
        stats = {}
        for phase in ('initial', 'final'):
            frame = selected.copy()
            if phase == 'initial':
                frame['simulated_flow'] = frame.initial_simulated_flow
            stats[phase] = compute_statistics(frame)
        stats['selected_stations'] = len(selected)
        (root / 'statistics.json').write_text(json.dumps(stats, indent=2, default=float) + '\n')
        create_comprehensive_plot(selected, stats['final'], output_path=str(root))
        create_simple_scatter_plot(selected, stats['final'], output_path=str(root))
        selected.to_pickle(root / 'comparison.pkl')
        selected.drop(columns=['geometry'], errors='ignore').to_csv(root / 'comparison.csv', index=False)
        pngs = sorted(root.glob('*.png'))
        report = write_index(root, f'Mode-choice counts · {label} · production filters',
            ['Station-footprint totals and the same simulated-flow IQR and source-specific exclusions as analysis.counts.run.',
             'One fixed cohort selected using final predictions is used for both initial and final statistics.',
             'GEH uses the production represented-direction normalization. These station statistics differ from the all-link calibration diagnostic.'],
            [p.name for p in pngs], [('Metrics', 'statistics.json'), ('Station data', 'comparison.csv')])
        links.append((label, str(Path(report).relative_to(directory))))
        figures.extend(str(p) for p in pngs)
        statistics[name] = stats
        table.append({'Source': label, 'Stations': len(selected),
            'Final GEH ≤ 5 (%)': round(stats['final']['geh']['within_5_pct'], 2)})

    # Publish links to both filtered and unfiltered results.

    summary['by_source'] = statistics
    (directory / 'statistics.json').write_text(json.dumps(summary, indent=2, default=float) + '\n')
    report = write_index(directory, 'Mode-choice counts · production analysis filters',
        [f"Retained {len(filtered):,} of {len(stations):,} reconstructed observation records.",
         'Matching and source rules are shared with analysis.counts.run; simulated totals come from saved mode-choice flows.',
         'Stations with incompletely exported link footprints are excluded and identified in the audit; missing flows are never replaced by zero.',
         'Filters depend on final predictions. The all-target report remains available to assess the effect of selection.',
         'Calibration, targets and sampled modes were not changed.'],
        [str(Path(p).relative_to(directory)) for p in figures], links, table)
    return {'directory': str(directory), 'report': report, 'statistics': summary, 'figures': figures}
