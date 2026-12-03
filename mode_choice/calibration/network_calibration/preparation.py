"""One-time spatial grouping, route parsing, expansion and sparse reduction."""
import json
import logging
from pathlib import Path
import shutil

from lxml import etree
import numpy as np
import polars as pl
import pyarrow.parquet as pq
from scipy import sparse
from xopen import xopen

from mode_choice.calibration.network_calibration.routes import route_links
from mode_choice.calibration.network_calibration.regions import H3Regions, H3_COLUMNS
from mode_choice.calibration.network_calibration.settings import BACKGROUND_ROUTE_CHUNK_SIZE
from mode_choice.defaults import HOURS_PER_DAY, SECONDS_PER_HOUR

logger = logging.getLogger(__name__)
DAY_SECONDS = HOURS_PER_DAY * SECONDS_PER_HOUR


class NetworkPreprocessor:
    """Prepare complete-person batches without retaining all routes in memory.

    Polars performs a streaming join/partition of the large CSV once. Python
    decodes each itinerary once. All subsequent evaluations read numeric arrays;
    capacity links which cannot overload even with every candidate driving are
    discarded, keeping the inner loop small.
    """

    def __init__(self, directory, settings, sample_size):
        if isinstance(sample_size, bool) or not np.isfinite(sample_size) or not 0 < sample_size <= 1:
            raise ValueError('Network calibration requires 0 < input_downsampling <= 1')
        self.root = Path(directory).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.settings = settings
        self.expansion = 1.0 / sample_size
        self.regions = H3Regions(settings.h3_resolutions)

    def prepare(self, batch_paths, routes_path, targets_path, links, capacity_period_seconds=3600.0, fixed_pcu=None,
                static_manifest=None):

        # Index the target network and convert capacity to a full-day PCU budget.

        self._network(links, targets_path, capacity_period_seconds)
        paths = [str(Path(path).resolve()) for path in batch_paths]
        if not paths or len(paths) != len(set(paths)):
            raise ValueError('Network calibration needs unique, nonempty tour batches')
        if static_manifest is None:
            self._metadata(paths)
        else:
            self._reuse_metadata(paths, Path(static_manifest))
        self._partition_routes(routes_path)

        # Accumulate fixed road demand and maximum selectable car demand once.

        size = self.network.height
        background, background_pcu = self._background(fixed_pcu)
        upper = background.copy()
        upper_pcu = background_pcu.copy()
        entries = []
        for index, path in enumerate(paths):
            metadata = pl.read_parquet(self.root / f'metadata_{index}.parquet')
            routes = self._read_routes(index)
            eligible = metadata.filter('car_available')
            if routes['identifier'].n_unique() != routes.height:
                raise ValueError(f'Duplicate candidate car routes in batch {index}')
            valid = routes.filter(pl.col('route').is_not_null() & pl.col('travel_time').is_finite()
                                  & (pl.col('travel_time') >= 0) & pl.col('travel_distance').is_finite()
                                  & (pl.col('travel_distance') >= 0))
            missing = eligible.join(valid.select(pl.col('identifier').alias('trip_id')), on='trip_id', how='anti')
            if missing.height:
                raise ValueError(f'{missing.height} available car alternatives have no valid exported route in batch {index}')
            edges = self._edges(valid.join(eligible.select('trip_id', '_row'),
                                           left_on='identifier', right_on='trip_id', how='inner', validate='1:1'))
            passages = edges['multiplicity'].to_numpy().astype(float) * self.expansion
            rows, link_indices = edges['_row'].to_numpy(), edges['link_index'].to_numpy()
            contribution = np.bincount(link_indices, weights=passages, minlength=size)
            upper += contribution
            upper_pcu += contribution
            person_ids = metadata['person_id'].unique(maintain_order=True)
            persons = metadata['person_id'].replace_strict(
                {person: i for i, person in enumerate(person_ids)}, return_dtype=pl.Int32).to_numpy()
            available = metadata['car_available'].to_numpy()
            np.savez(self.root / f'batch_{index}.npz', rows=rows, links=link_indices, passages=passages,
                     trip_person=persons, trip_od=metadata['od_index'].to_numpy(), available=available,
                     tour_car_trips=metadata['tour_car_trips'].to_numpy(),
                     person_trip_count=np.bincount(persons[available], minlength=len(person_ids)))
            person_file = f'persons_{index}.parquet'
            person_ids.cast(pl.String).to_frame().write_parquet(self.root / person_file)
            entries.append({'path': path, 'arrays': f'batch_{index}.npz', 'trips': metadata.height,
                            'persons': len(person_ids), 'person_file': person_file})
            (self.root / f'metadata_{index}.parquet').unlink()

        # Keep counters and only potentially overloaded capacity links.

        target_weights = self.network['weight'].to_numpy()
        capacity = self.network['capacity_daily'].to_numpy()
        capacity_valid = np.isfinite(capacity) & (capacity > 0)
        keep = (target_weights > 0) | (capacity_valid & (upper_pcu > capacity))
        if not np.any(target_weights > 0):
            raise ValueError('No positive-weight traffic count targets')
        indices = np.flatnonzero(keep)
        remap = np.full(size, -1, dtype=np.int32)
        remap[indices] = np.arange(len(indices), dtype=np.int32)
        network = self.network.filter(pl.Series(keep)).with_columns(
            pl.Series('background_daily', background[keep]), pl.Series('background_pcu_daily', background_pcu[keep]),
            pl.Series('maximum_daily', upper[keep]),
            pl.Series('background_exceeds_capacity', capacity_valid[keep] & (background_pcu[keep] > capacity[keep])))
        unreachable = (network['weight'].to_numpy() > 0) & (
            (network['target_daily'].to_numpy() > upper[keep]) | (network['target_daily'].to_numpy() < background[keep]))
        network = network.with_columns(pl.Series('target_outside_route_envelope', unreachable))
        network.write_parquet(self.root / 'network.parquet')
        self._prune(entries, keep, remap, target_weights)
        report = {'schema_version': 2, 'batches': entries, 'od_groups': self.od_groups, 'expansion': self.expansion,
                  'h3_levels': self.levels,
                  'counted_links': int(np.count_nonzero(target_weights)), 'retained_links': len(indices),
                  'targets_outside_route_envelope': int(unreachable.sum()),
                  'counted_links_without_capacity': int(np.count_nonzero((target_weights > 0) & ~capacity_valid)),
                  'background_capacity_violations': int(network['background_exceeds_capacity'].sum()),
                  'unrouted_background_trips': self.unrouted_background_trips,
                  'background': 'fixed prepared scenario car/truck trips plus optional background_flow_path',
                  'passage_convention': 'LinkEnterEvent: full route excluding its first link',
                  'flow_unit': 'vehicles/hour/lane, daily passages divided by 24 and permlanes',
                  'capacity_unit': 'PCU/day, from network capacity and capperiod; daily-average proxy'}
        target = self.root / 'manifest.json'
        target.write_text(json.dumps(report, indent=2) + '\n')
        shutil.rmtree(self.root / 'raw_routes')
        (self.root / 'trip_index.parquet').unlink()
        logger.info('Network calibration prepared %d counters, %d capacity/counter links, %d OD groups; '
                    '%d targets outside the fixed-route demand envelope', report['counted_links'], len(indices),
                    self.od_groups, report['targets_outside_route_envelope'])
        return str(target)

    def _network(self, links, targets_path, period):
        links = links.clone() if isinstance(links, pl.DataFrame) else pl.from_pandas(links)
        if links['link_id'].n_unique() != links.height or links['link_id'].null_count():
            raise ValueError('Network link IDs must be unique and nonnull')
        links = links.with_columns(pl.col('link_id').cast(pl.String)).with_row_index('link_index')
        targets = pl.read_csv(targets_path, schema_overrides={'linkId': pl.String}).rename(
            {'linkId': 'link_id', 'count': 'target'})
        if targets['link_id'].n_unique() != targets.height or targets['link_id'].null_count():
            raise ValueError('Count targets must have unique, nonnull linkId values')
        if targets.filter(~pl.all_horizontal(pl.col('target', 'weight').is_finite()).fill_null(False)
                          | (pl.col('target') < 0) | (pl.col('weight') < 0)).height:
            raise ValueError('Count targets and weights must be finite and nonnegative')
        if targets.join(links.select('link_id'), on='link_id', how='anti').height:
            raise ValueError('Count target link IDs do not match the routing network')
        self.network = links.join(targets, on='link_id', how='left', maintain_order='left').with_columns(
            pl.col('weight').fill_null(0.0), pl.col('target').fill_null(0.0),
            (pl.col('capacity') * (DAY_SECONDS / period)).alias('capacity_daily'))
        invalid_lanes = ~pl.col('permlanes').is_finite().fill_null(False) | (pl.col('permlanes') <= 0)
        if self.network.filter((pl.col('weight') > 0) & invalid_lanes).height:
            raise ValueError('Network calibration requires positive finite lanes on counted links')
        self.network = self.network.with_columns(
            (HOURS_PER_DAY * pl.col('permlanes')).alias('flow_divisor'),
            (pl.col('target') * HOURS_PER_DAY * pl.col('permlanes')).alias('target_daily'))
        # Reuse one native ID dictionary across all batches; do not rebuild a
        # whole-network hash join for each batch's exploded link sequences.
        self.link_dtype = pl.Enum(self.network['link_id'])
        self.lanes = self.network['permlanes'].to_numpy()

    def _metadata(self, paths):
        with pq.ParquetWriter(self.root / 'trip_index.parquet', self._index_schema(paths[0])) as writer:
            for i, path in enumerate(paths):
                table = self._trip_metadata(path, i)
                table.write_parquet(self.root / f'metadata_{i}.parquet')
                writer.write_table(table.select('trip_id', '_batch').to_arrow())
        groups = (pl.concat([pl.scan_parquet(self.root / f'metadata_{i}.parquet').select(H3_COLUMNS)
                            for i in range(len(paths))]).unique().sort(H3_COLUMNS)
                  .collect(engine='streaming').with_row_index('od_index'))
        self.od_groups = groups.height
        groups.write_parquet(self.root / 'od_groups.parquet')
        self.hierarchy = self.regions.hierarchy(groups)
        np.savez(self.root / 'od_hierarchy.npz', **{f'r{resolution}': mapping for resolution, _, mapping in self.hierarchy})
        self.levels = []
        for resolution, parent, _ in self.hierarchy:
            parent.write_parquet(self.root / f'od_groups_r{resolution}.parquet')
            suffix = '' if resolution == self.regions.resolutions[-1] else f'_r{resolution}'
            self.levels.append({'resolution': resolution, 'groups': parent.height, 'stats': f'od{suffix}.npz',
                                'evidence': f'od_links{suffix}.npz', 'influence': f'route_influence{suffix}.npz'})
        for i in range(len(paths)):
            path = self.root / f'metadata_{i}.parquet'
            pl.read_parquet(path).join(groups, on=list(H3_COLUMNS), how='left', validate='m:1',
                                       maintain_order='left').drop(H3_COLUMNS).write_parquet(path)

    def _reuse_metadata(self, paths, manifest_path):
        """Reuse residence/day ordering and H3 groups; only itineraries changed."""
        manifest = json.loads(manifest_path.read_text())
        source = manifest_path.parent
        entries = manifest['batches']
        if len(entries) != len(paths):
            raise ValueError('Rerouting must preserve the complete person batches')
        self.od_groups, self.levels = manifest['od_groups'], manifest['h3_levels']
        for name in ['od_groups.parquet', 'od_hierarchy.npz',
                     *[f"od_groups_r{level['resolution']}.parquet" for level in self.levels]]:
            shutil.copyfile(source / name, self.root / name)
        with np.load(self.root / 'od_hierarchy.npz', allow_pickle=False) as hierarchy:
            self.hierarchy = [(level['resolution'], None, hierarchy[f"r{level['resolution']}"])
                              for level in self.levels]
        with pq.ParquetWriter(self.root / 'trip_index.parquet', self._index_schema(paths[0])) as writer:
            for i, (path, entry) in enumerate(zip(paths, entries)):
                trips = pl.read_parquet(path, columns=['trip_id', 'person_id', 'tour_index', 'utility_car'])
                original = pl.read_parquet(entry['path'], columns=['trip_id', 'person_id'])
                if not trips.select(original.columns).equals(original):
                    raise ValueError('Rerouting changed trip identifiers, person order or batch alignment')
                with np.load(source / entry['arrays'], allow_pickle=False) as arrays:
                    od = arrays['trip_od']
                table = trips.with_row_index('_row').with_columns(
                    pl.lit(i, dtype=pl.Int32).alias('_batch'), pl.col('utility_car').is_finite().alias('car_available'),
                    pl.col('utility_car').is_finite().sum().over('person_id', 'tour_index').cast(pl.Int32).alias('tour_car_trips'),
                    pl.Series('od_index', od)).drop('utility_car', 'tour_index')
                table.write_parquet(self.root / f'metadata_{i}.parquet')
                writer.write_table(table.select('trip_id', '_batch').to_arrow())

    def _index_schema(self, path):
        return pl.DataFrame(schema={'trip_id': pl.read_parquet_schema(path)['trip_id'], '_batch': pl.Int32}).to_arrow().schema

    def _trip_metadata(self, path, index):
        columns = ['trip_id', 'person_id', 'tour_index', 'utility_car', 'origin_x', 'origin_y', 'destination_x', 'destination_y']
        trips = pl.read_parquet(path, columns=columns)
        return (trips.with_row_index('_row').with_columns(
            pl.lit(index, dtype=pl.Int32).alias('_batch'), pl.col('utility_car').is_finite().alias('car_available'),
            pl.col('utility_car').is_finite().sum().over('person_id', 'tour_index').cast(pl.Int32).alias('tour_car_trips'),
            *[pl.Series(f'{end}_h3', self.regions.cells(trips[f'{end}_x'].to_numpy(), trips[f'{end}_y'].to_numpy()))
              for end in ('origin', 'destination')]).drop('utility_car', 'tour_index', *columns[4:]))

    def _partition_routes(self, path):
        if not Path(path).is_file():
            raise FileNotFoundError('Network calibration requires car_routes.csv with Java route exports enabled')
        raw = self.root / 'raw_routes'
        if raw.exists():
            shutil.rmtree(raw)
        routes = (pl.scan_csv(path, schema_overrides={'identifier': pl.String},
                             null_values=['NaN', 'nan', 'Infinity'])
                  .select('identifier', 'mode', 'route', 'travel_time', 'travel_distance')
                  .filter(pl.col('mode').is_in(['car', 'truck']))
                  .join(pl.scan_parquet(self.root / 'trip_index.parquet'), left_on='identifier', right_on='trip_id',
                        how='left', validate='m:1').with_columns(pl.col('_batch').fill_null(-1)))
        routes.sink_parquet(pl.PartitionBy(raw, key='_batch'), mkdir=True, engine='streaming')

    def _read_routes(self, index):
        paths = sorted((self.root / 'raw_routes' / f'_batch={index}').glob('*.parquet'))
        return (pl.read_parquet(paths) if paths else pl.DataFrame(schema={
            'identifier': pl.String, 'mode': pl.String, 'route': pl.String,
            'travel_time': pl.Float64, 'travel_distance': pl.Float64, '_batch': pl.Int32}))

    def _edges(self, routes):
        sequences = [route_links(route) for route in routes['route']]
        if any(sequence is None for sequence in sequences):
            raise ValueError('Missing exported route in network calibration')
        edges = (routes.select('_row').with_columns(pl.Series('link_id', sequences, dtype=pl.List(pl.String)))
                 .explode('link_id').filter(pl.col('link_id').is_not_null())
                 .with_columns(pl.col('link_id').cast(self.link_dtype, strict=False).to_physical().alias('link_index')))
        if edges['link_index'].null_count():
            raise ValueError('Exported route references links absent from the routing network')
        lanes = self.lanes[edges['link_index'].to_numpy()]
        if np.any(~np.isfinite(lanes) | (lanes <= 0)):
            raise ValueError('Routed links require positive finite lane counts')
        return edges.group_by('_row', 'link_index').len(name='multiplicity').sort('_row', 'link_index')

    def _background(self, fixed_pcu):
        size = self.network.height
        daily, pcu = np.zeros(size), np.zeros(size)
        routes = self._read_routes(-1)
        if routes.filter(~pl.col('mode').is_in(['car', 'truck'])).height:
            raise ValueError('Unsupported fixed road mode')
        if routes['identifier'].n_unique() != routes.height:
            raise ValueError('Duplicate fixed road route identifiers')
        if fixed_pcu is not None:
            expected = fixed_pcu.select('identifier', *(['mode'] if 'mode' in fixed_pcu.columns else []))
            if routes.select('identifier').join(expected.select('identifier'), on='identifier', how='anti').height:
                raise ValueError('Exported fixed road route is absent from the prepared scenario')
            # A completely omitted router result is just as unroutable as a NaN row.
            routes = expected.join(routes.drop('mode') if 'mode' in expected.columns else routes,
                                   on='identifier', how='left', validate='1:1')

        valid = (pl.col('route').is_not_null() & ~pl.col('route').is_in(['', 'null', 'NaN', 'nan'])
                 & pl.col('travel_time').is_finite() & (pl.col('travel_time') >= 0)
                 & pl.col('travel_distance').is_finite() & (pl.col('travel_distance') >= 0)).fill_null(False)
        unrouted = routes.filter(~valid)
        self.unrouted_background_trips = unrouted.height
        unrouted.select('identifier', 'mode', 'travel_time', 'travel_distance').write_parquet(
            self.root / 'unrouted_background.parquet')
        if unrouted.height:
            logger.warning('Omitting %d unroutable fixed road trips from fixed network flows; '
                           'identifiers saved in unrouted_background.parquet', unrouted.height)
        routes = routes.filter(valid)
        if routes.height:
            if fixed_pcu is None:
                raise ValueError('Fixed road routes require their exported vehicle PCU equivalents')
            routes = routes.join(fixed_pcu.select('identifier', 'pcu'), on='identifier', how='left', validate='1:1', maintain_order='left')
            if routes.filter(~pl.col('pcu').is_finite().fill_null(False) | (pl.col('pcu') <= 0)).height:
                raise ValueError('Fixed road routes require positive finite fleet PCU equivalents')
        for chunk in routes.iter_slices(BACKGROUND_ROUTE_CHUNK_SIZE):
            edges = self._edges(chunk.with_row_index('_row'))
            daily += np.bincount(edges['link_index'].to_numpy(),
                                 weights=edges['multiplicity'].to_numpy() * self.expansion, minlength=size)
            pcu += np.bincount(edges['link_index'].to_numpy(),
                               weights=edges['multiplicity'].to_numpy() * self.expansion
                                       * chunk['pcu'].to_numpy()[edges['_row'].to_numpy()], minlength=size)
        if self.settings.background_flow_path:
            extra = pl.read_csv(Path(self.settings.background_flow_path).expanduser(),
                                schema_overrides={'linkId': pl.String}).rename({'linkId': 'link_id'})
            if 'daily_pcu' not in extra.columns:
                extra = extra.with_columns(pl.col('daily_flow').alias('daily_pcu'))
            if (extra['link_id'].n_unique() != extra.height or extra['link_id'].null_count()
                    or extra.filter(~pl.all_horizontal(pl.col('daily_flow', 'daily_pcu').is_finite()).fill_null(False)
                                    | (pl.col('daily_flow') < 0) | (pl.col('daily_pcu') < 0)).height):
                raise ValueError('Background flows require unique linkId and finite nonnegative daily_flow/daily_pcu')
            extra = extra.with_columns(pl.col('link_id').cast(self.link_dtype, strict=False).to_physical().alias('link_index'))
            if extra['link_index'].null_count():
                raise ValueError('Background flow link IDs do not match the routing network')
            lanes = self.lanes[extra['link_index'].to_numpy()]
            if np.any(~np.isfinite(lanes) | (lanes <= 0)):
                raise ValueError('Background flow links require positive finite lane counts')
            daily[extra['link_index'].to_numpy()] += extra['daily_flow'].to_numpy()
            pcu[extra['link_index'].to_numpy()] += extra['daily_pcu'].to_numpy()
        return daily, pcu

    def _prune(self, entries, keep, remap, target_weights):
        od_weight = np.zeros(self.od_groups)
        od_support = np.zeros(self.od_groups)
        od_available = np.zeros(self.od_groups)
        evidence_paths, influence_paths = [], []
        for index, entry in enumerate(entries):
            path = self.root / entry['arrays']
            with np.load(path, allow_pickle=False) as source:
                arrays = dict(source)
            selected = keep[arrays['links']]
            old_links = arrays['links'][selected]
            for name in ('rows', 'passages'):
                arrays[name] = arrays[name][selected]
            arrays['links'] = remap[old_links]
            # Rows remain sorted after pruning. Cache reduction boundaries for
            # trip bottlenecks instead of using repeated indexed max updates.
            starts = (np.r_[0, np.flatnonzero(np.diff(arrays['rows'])) + 1]
                      if len(arrays['rows']) else np.empty(0, dtype=np.int64))
            arrays['trip_edge_starts'] = starts
            arrays['trip_edge_rows'] = arrays['rows'][starts]
            # Normalize by counted crossings per trip; long paths must not get
            # larger corrections merely because more counters cover them.
            counted = target_weights[old_links] > 0
            crossings = np.bincount(arrays['rows'][counted], weights=arrays['passages'][counted], minlength=entry['trips'])
            arrays['evidence'] = np.divide(
                target_weights[old_links] * arrays['passages'], crossings[arrays['rows']],
                out=np.zeros(len(old_links)), where=crossings[arrays['rows']] > 0)
            arrays['trip_evidence'] = np.bincount(arrays['rows'], weights=arrays['evidence'], minlength=entry['trips'])
            od_weight += np.bincount(arrays['trip_od'], weights=arrays['trip_evidence'], minlength=self.od_groups)
            observed_person = np.bincount(arrays['trip_person'][arrays['rows'][counted]],
                                           minlength=entry['persons']) > 0
            observed = arrays['available'] & observed_person[arrays['trip_person']]
            od_support += np.bincount(arrays['trip_od'][observed], minlength=self.od_groups) * self.expansion
            od_available += np.bincount(arrays['trip_od'][arrays['available']], minlength=self.od_groups) * self.expansion
            pairs = (pl.DataFrame({'person': arrays['trip_person'][arrays['available']],
                                   'od': arrays['trip_od'][arrays['available']]})
                     .group_by('person', 'od').len().sort('person', 'od'))
            arrays['person_od_rows'], arrays['person_od_cols'] = pairs['person'].to_numpy(), pairs['od'].to_numpy()
            arrays['person_od_weights'] = pairs['len'].to_numpy() / arrays['person_trip_count'][arrays['person_od_rows']]
            # One person's ASC affects every car leg of their day. Project
            # their full counted route exposure through their daily OD mix.
            # Tour car-leg counts approximate the tour-logit response scale.
            person_links = sparse.csr_matrix((
                arrays['passages'][counted] * arrays['tour_car_trips'][arrays['rows'][counted]]
                / self.network['flow_divisor'].to_numpy()[old_links[counted]],
                (arrays['trip_person'][arrays['rows'][counted]], arrays['links'][counted])),
                shape=(entry['persons'], int(keep.sum())))
            person_links.sum_duplicates()
            coo = person_links.tocoo()
            arrays['person_link_rows'], arrays['person_link_cols'] = coo.row, coo.col
            arrays['person_link_values'] = coo.data
            composition = sparse.csr_matrix((arrays['person_od_weights'],
                                             (arrays['person_od_rows'], arrays['person_od_cols'])),
                                            shape=(entry['persons'], self.od_groups))
            influence = (person_links.T @ composition).tocoo()
            influence_path = self.root / f'route_influence_part_{index}.parquet'
            pl.DataFrame({'link': influence.row, 'od': influence.col, 'value': influence.data}).write_parquet(influence_path)
            influence_paths.append(influence_path)
            evidence = (pl.DataFrame({'od': arrays['trip_od'][arrays['rows']], 'link': arrays['links'],
                                      'evidence': arrays['evidence']}).filter(pl.col('evidence') > 0)
                        .group_by('od', 'link').agg(pl.col('evidence').sum()))
            evidence_path = self.root / f'od_evidence_{index}.parquet'
            evidence.write_parquet(evidence_path)
            evidence_paths.append(evidence_path)
            for name in ('tour_car_trips', 'evidence', 'trip_evidence'):
                del arrays[name]
            np.savez(path, **arrays)
        # Collapse repeated OD/link evidence once; updates then need one native
        # sparse matrix/vector product, rather than revisiting every itinerary.
        evidence = (pl.scan_parquet(evidence_paths).group_by('od', 'link').agg(pl.col('evidence').sum())
                    .collect(engine='streaming'))
        matrix = sparse.csr_matrix((evidence['evidence'].to_numpy(),
                                    (evidence['od'].to_numpy(), evidence['link'].to_numpy())),
                                   shape=(self.od_groups, int(keep.sum())))
        sparse.save_npz(self.root / 'od_links.npz', matrix, compressed=False)
        influence = (pl.scan_parquet(influence_paths).group_by('link', 'od').agg(pl.col('value').sum())
                     .collect(engine='streaming'))
        influence = sparse.csr_matrix((influence['value'].to_numpy(),
                                       (influence['link'].to_numpy(), influence['od'].to_numpy())),
                                      shape=(int(keep.sum()), self.od_groups))
        for level, (_, _, mapping) in zip(self.levels, self.hierarchy):
            projection = sparse.csr_matrix((np.ones(self.od_groups), (np.arange(self.od_groups), mapping)),
                                           shape=(self.od_groups, level['groups']))
            sparse.save_npz(self.root / level['evidence'], (projection.T @ matrix).tocsr(), compressed=False)
            sparse.save_npz(self.root / level['influence'], (influence @ projection).tocsr(), compressed=False)
            np.savez(self.root / level['stats'], weight=np.asarray(projection.T @ od_weight),
                     support=np.asarray(projection.T @ od_support), available=np.asarray(projection.T @ od_available))
        for path in evidence_paths + influence_paths:
            path.unlink()


def capacity_period(path):
    """Read MATSim's capacity period; the shared network reader omits this field."""
    with xopen(str(path), 'rb') as stream:
        for _, element in etree.iterparse(stream, events=('end', 'start')):
            if element.tag == 'links':
                value = element.get('capperiod', '01:00:00')
                try:
                    parts = value.split(':')
                    seconds = (sum(float(part) * scale for part, scale in zip(parts, (3600, 60, 1)))
                               if len(parts) == 3 else float(value))
                except ValueError as exc:
                    raise ValueError(f'Invalid network capacity period: {value}') from exc
                if not np.isfinite(seconds) or seconds <= 0:
                    raise ValueError('Network capacity period must be positive and finite')
                return seconds
            if element.tag == 'node':
                element.clear()
                while element.getprevious() is not None:
                    del element.getparent()[0]
    raise ValueError('Network XML has no links element')
