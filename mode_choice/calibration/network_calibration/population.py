"""Streaming expected counts and exact agent/tour ASC derivatives."""
from pathlib import Path
import numpy as np
import polars as pl

from mode_choice.defaults import MODES
from mode_choice.selection.expectations import TourExpectations


class ExpectedPopulation:
    """One optimization coordinate per selected agent or complete tour."""

    def __init__(self, model, store, size, canton_names=(), native=None):
        self.model, self.store, self.size = model, store, size
        self.engine = TourExpectations(model.sampler, native)
        self.cantons = tuple(canton_names)
        self.canton_index = {name: i for i, name in enumerate(self.cantons)}
        self.slices, self.validated = {}, set()
        count, identifiers = 0, []
        for path in model.paths:
            key = Path(path).resolve()
            entry = store.entries[key]
            persons = store.person_ids(key)
            if len(persons) != entry['persons']:
                raise ValueError('Prepared person index does not match its batch')
            identifiers.append(store.unit_keys(key) if getattr(store, 'asc_scope', 'agent') == 'tour'
                               else persons.to_frame())
            self.slices[key] = slice(count, count+len(persons))
            count += len(persons)
        ids = pl.concat(identifiers)
        if count == 0 or ids.unique().height != count:
            raise ValueError('Each ASC key must occur in exactly one complete batch')
        self.persons = count

    def _batches(self, theta):
        for path, prepared in self.model.prepared_batches():
            path = Path(path).resolve()
            arrays = self.store.read(path)
            if len(arrays['trip_person']) != prepared.keys.height:
                raise ValueError('Tour probabilities and route contributions are not aligned')
            if path not in self.validated:
                if getattr(self.store, 'asc_scope', 'agent') == 'tour':
                    self.store.validate_batch(path, prepared)
                people = self.store.person_ids(path).to_numpy()
                actual = prepared.keys['person_id'].cast(pl.String).to_numpy()
                if not np.array_equal(people[arrays['trip_person']], actual):
                    raise ValueError('Daily person indices and trip ordering disagree')
                if self.cantons and (prepared.eligible is None or not prepared.canton_names):
                    raise ValueError('Expected canton calibration requires eligible-trip canton attributes')
                if self.cantons and set(prepared.canton_names)-set(self.cantons):
                    raise ValueError('Expected canton targets are missing a population canton')
                self.validated.add(path)
            offsets = theta[self.slices[path]][arrays['trip_person']]
            yield path, prepared, arrays, offsets

    def forward(self, theta, *, mapping=None, groups=0, canton_offsets=None):
        flows = np.zeros(self.size)
        counts = np.zeros((len(self.cantons), len(MODES)))
        self.prior_statistics = None if mapping is None else [np.zeros(groups), np.zeros(groups), 0.]
        for path, prepared, arrays, offsets in self._batches(theta):
            local_cantons = (None if canton_offsets is None else
                              np.asarray([canton_offsets[self.canton_index[name]] for name in prepared.canton_names]))
            probabilities, _ = self.engine.evaluate(prepared, offsets,canton_offsets=local_cantons)
            flows += np.bincount(arrays['links'], weights=arrays['passages']*probabilities[arrays['rows'], MODES.index('car')],
                                 minlength=self.size)
            if self.cantons:
                for code, name in enumerate(prepared.canton_names):
                    rows = prepared.eligible[prepared.canton_codes[prepared.eligible] == code]
                    counts[self.canton_index[name]] += probabilities[rows].sum(axis=0)
            if mapping is not None:
                rows, columns, values = arrays['person_od_rows'], mapping[arrays['person_od_cols']], arrays['person_od_weights']
                local = theta[self.slices[path]][rows]
                self.prior_statistics[0] += np.bincount(columns, weights=values*local, minlength=groups)
                self.prior_statistics[1] += np.bincount(columns, weights=values, minlength=groups)
                self.prior_statistics[2] += float(values @ local**2)
        return flows, counts

    def reverse(self, theta, flow_gradient, share_gradient, *, spatial=None, canton_offsets=None, return_canton=False):
        result = np.zeros(self.persons)
        canton_gradient = np.zeros((len(self.cantons),len(MODES)))
        for path, prepared, arrays, offsets in self._batches(theta):
            rewards = np.zeros_like(prepared.base)
            rewards[:, MODES.index('car')] = np.bincount(
                arrays['rows'], weights=arrays['passages']*flow_gradient[arrays['links']], minlength=len(rewards))
            if self.cantons:
                for code, name in enumerate(prepared.canton_names):
                    rows = prepared.eligible[prepared.canton_codes[prepared.eligible] == code]
                    rewards[rows] += share_gradient[self.canton_index[name]]
            local_cantons = (None if canton_offsets is None else
                              np.asarray([canton_offsets[self.canton_index[name]] for name in prepared.canton_names]))
            _, derivative = self.engine.evaluate(prepared, offsets, rewards, canton_offsets=local_cantons)
            if return_canton and self.cantons:
                for code,name in enumerate(prepared.canton_names):
                    canton_gradient[self.canton_index[name]] += derivative[prepared.canton_codes==code].sum(axis=0)
            result[self.slices[path]] = np.bincount(arrays['trip_person'], weights=derivative[:, MODES.index('car')],
                                                    minlength=self.store.entries[path]['persons'])
            if spatial is not None:
                mapping, means, strength = spatial
                rows, columns, values = arrays['person_od_rows'], mapping[arrays['person_od_cols']], arrays['person_od_weights']
                result[self.slices[path]] += strength/self.persons*np.bincount(
                    rows, weights=values*(theta[self.slices[path]][rows]-means[columns]),
                    minlength=self.store.entries[path]['persons'])
        return (result,canton_gradient) if return_canton else result

    def spatial_value(self, strength):
        """Reuse statistics from forward; reverse adds its gradient in the same pass."""
        sums, weights, square = self.prior_statistics
        means = np.divide(sums, weights, out=np.zeros_like(sums), where=weights > 0)
        return .5*strength/self.persons*max(0., square-float(sums @ means)), means

    def spatial_prior(self, theta, mapping, groups, strength):
        """Convex weighted within-H3 variance of complete-person daily OD mixes."""
        if strength == 0:
            return 0., np.zeros_like(theta)
        sums, weights = np.zeros(groups), np.zeros(groups)
        square = 0.
        for path, selected in self.slices.items():
            arrays = self.store.read(path)
            rows, columns, values = arrays['person_od_rows'], mapping[arrays['person_od_cols']], arrays['person_od_weights']
            sums += np.bincount(columns, weights=values*theta[selected][rows], minlength=groups)
            weights += np.bincount(columns, weights=values, minlength=groups)
            square += float(values @ theta[selected][rows]**2)
        means = np.divide(sums, weights, out=np.zeros_like(sums), where=weights > 0)
        gradient = np.zeros_like(theta)
        scale = strength/self.persons
        for path, selected in self.slices.items():
            arrays = self.store.read(path)
            rows, columns, values = arrays['person_od_rows'], mapping[arrays['person_od_cols']], arrays['person_od_weights']
            gradient[selected] = scale*np.bincount(rows, weights=values*(theta[selected][rows]-means[columns]),
                                                   minlength=self.store.entries[path]['persons'])
        return .5*scale*max(0., square-float(sums @ means)), gradient
