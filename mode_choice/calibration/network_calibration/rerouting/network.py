"""Build compact in-memory station/capacity contributions directly from arc CSR."""
import json
from pathlib import Path
import shutil

import numpy as np
import polars as pl

from mode_choice.defaults import MODES
from mode_choice.calibration.network_calibration.arrays import MemoryBatchStore, PreparedNetwork
from mode_choice.calibration.network_calibration.preparation import NetworkPreprocessor


class MemoryNetworkBuilder:
    """Reuse static day/H3 metadata; retain only counting and overloadable links."""

    def __init__(self, manifest, inputs, feedback, settings, directory):
        self.source = Path(manifest)
        self.manifest = json.loads(self.source.read_text())
        self.inputs, self.feedback, self.settings = inputs, feedback, settings
        self.paths = tuple(Path(entry['path']).resolve() for entry in self.manifest['batches'])
        self.templates, self.people = {}, {}
        self.batch_index = np.full(feedback.engine.trips, -1, dtype=np.int32)
        self.trip_rows = np.zeros(feedback.engine.trips, dtype=np.uint32)
        self.available = np.zeros(feedback.engine.trips, dtype=np.uint8)
        for i, (path, entry, index) in enumerate(zip(self.paths, self.manifest['batches'], feedback.indices)):
            with np.load(self.source.parent / entry['arrays'], allow_pickle=False) as arrays:
                self.templates[path] = {name: arrays[name] for name in ('trip_person', 'trip_od')}
            self.people[path] = pl.read_parquet(self.source.parent / entry['person_file'])['person_id'].cast(pl.String)
            self.batch_index[index] = i
            self.trip_rows[index] = np.arange(len(index), dtype=np.uint32)
        links = pl.read_parquet(Path(inputs['graph'])/'links.parquet').select(
            'arc', 'link_id', 'permlanes', pl.col('hourly_capacity').alias('capacity'))
        if links.height != feedback.engine.arcs or not np.array_equal(links['arc'].to_numpy(), np.arange(links.height)):
            raise ValueError('Native graph and counting-link arc order disagree')
        helper = NetworkPreprocessor(directory, settings, 1. / self.manifest['expansion'])
        helper._network(links, inputs['targets'], 3600.)
        self.base = helper.network
        self.latest = None

    def build(self, model):
        """Reduce repeated passages in C++, then materialize small immutable arrays."""
        if tuple(Path(path).resolve() for path in model.paths) != self.paths:
            raise ValueError('Memory routing changed the complete-person batch set')
        batches = {}
        for i, (path, prepared) in enumerate(model.prepared_batches()):
            path = Path(path).resolve()
            template = self.templates[path]
            available = np.isfinite(prepared.base[:, MODES.index('car')])
            if len(available) != len(self.feedback.indices[i]):
                raise ValueError('Route probabilities and daily trip indices are not aligned')
            self.available[self.feedback.indices[i]] = available
            tour_counts = np.add.reduceat(available.astype(np.int32), prepared.boundaries[:-1])
            arrays = {**template, 'available': available,
                      'tour_car_trips': np.repeat(tour_counts, np.diff(prepared.boundaries)).astype(np.int32),
                      'person_trip_count': np.bincount(template['trip_person'][available], minlength=len(self.people[path]))}
            pairs = pl.DataFrame({'person': template['trip_person'][available], 'od': template['trip_od'][available]}).group_by(
                'person', 'od').len().sort('person', 'od')
            arrays['person_od_rows'], arrays['person_od_cols'] = pairs['person'].to_numpy(), pairs['od'].to_numpy()
            arrays['person_od_weights'] = pairs['len'].to_numpy() / arrays['person_trip_count'][arrays['person_od_rows']]
            batches[path] = arrays

        expansion = self.manifest['expansion']
        bg, bgpcu, upper, upperpcu = self.feedback.engine.envelopes(self.batch_index, self.available, expansion)
        capacity, weight = self.base['capacity_daily'].to_numpy(), self.base['weight'].to_numpy()
        capacity_valid = np.isfinite(capacity) & (capacity > 0)
        keep = (weight > 0) | (capacity_valid & (upperpcu > capacity))
        remap = np.full(self.base.height, -1, dtype=np.int32)
        remap[keep] = np.arange(int(keep.sum()), dtype=np.int32)
        network = self.base.filter(pl.Series(keep)).with_columns(
            pl.Series('background_daily', bg[keep]), pl.Series('background_pcu_daily', bgpcu[keep]),
            pl.Series('maximum_daily', upper[keep]),
            pl.Series('background_exceeds_capacity', capacity_valid[keep] & (bgpcu[keep] > capacity[keep])))
        outside = (weight[keep] > 0) & ((network['target_daily'].to_numpy() > upper[keep])
                                       | (network['target_daily'].to_numpy() < bg[keep]))
        network = network.with_columns(pl.Series('target_outside_route_envelope', outside))
        edge_offsets, rows, links, multiplicities = self.feedback.engine.collect(
            self.batch_index, self.trip_rows, self.available, len(self.paths), remap)
        for i, path in enumerate(self.paths):
            selected = slice(int(edge_offsets[i]), int(edge_offsets[i+1]))
            arrays = batches[path]
            arrays.update(rows=rows[selected].copy(), links=links[selected].copy(),
                          passages=multiplicities[selected].astype(float)*expansion)
            counted = network['weight'].to_numpy()[arrays['links']] > 0
            arrays['person_link_rows'] = np.unique(arrays['trip_person'][arrays['rows'][counted]])
            for values in arrays.values():
                values.flags.writeable = False
        reachable = self.feedback.engine.view(3, np.uint8, (self.feedback.engine.trips,))
        unrouted = int(((self.batch_index < 0) & (reachable == 0)).sum())
        manifest = {**self.manifest, 'expected_only': True, 'representation': 'packed-native-memory',
                    'retained_links': network.height, 'targets_outside_route_envelope': int(outside.sum()),
                    'background_capacity_violations': int(network['background_exceeds_capacity'].sum()),
                    'unrouted_background_trips': unrouted}
        store = MemoryBatchStore(self.source.parent, manifest['batches'], batches, self.people)
        self.latest = PreparedNetwork(self.source.parent, manifest, network, store)
        return self.latest

    def checkpoint(self, directory, paths):
        """Write final numeric arrays once; intermediate assignments stay in RAM."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        state = self.latest
        entries = []
        for original, target, entry in zip(self.paths, paths, state.manifest['batches']):
            np.savez(directory / entry['arrays'], **state.store.read(original))
            self.people[original].to_frame().write_parquet(directory / entry['person_file'])
            entries.append({**entry, 'path': str(Path(target).resolve())})
        for name in ['od_hierarchy.npz', 'od_groups.parquet',
                     *[f"od_groups_r{level['resolution']}.parquet" for level in state.manifest['h3_levels']]]:
            shutil.copyfile(self.source.parent / name, directory / name)
        state.network.write_parquet(directory/'network.parquet')
        manifest = directory/'manifest.json'
        manifest.write_text(json.dumps({**state.manifest, 'batches': entries}, indent=2)+'\n')
        return manifest
