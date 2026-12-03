"""Exact tour-logit marginals and covariance products on cached vehicle graphs."""
from collections import OrderedDict
import numpy as np

from mode_choice.defaults import MODES, SAMPLING_WORKSPACE_BYTES


class TourExpectations:
    """Forward/backward expectation semiring, without enumerating alternatives.

    A reward pass returns Hessian(log Z) @ reward. Summing its car entries
    over a person's WHOLE day gives the exact gradient for their single car
    ASC, including cross-trip and cross-station covariances. Computational
    splits preserve vehicle locations and passenger-history states.
    """

    def __init__(self, sampler, native=None):
        self.sampler = sampler
        self.cache = OrderedDict()
        self.edges = 0
        self.native = native

    def evaluate(self, prepared, car_offsets, rewards=None, canton_offsets=None):
        offsets = np.asarray(car_offsets, dtype=float)
        if offsets.shape != (len(prepared.base),) or not np.isfinite(offsets).all():
            raise ValueError('Expected a finite car ASC for every trip')
        if rewards is not None:
            rewards = np.asarray(rewards, dtype=float)
            if rewards.shape != prepared.base.shape or not np.isfinite(rewards).all():
                raise ValueError('Expected finite per-trip/per-mode rewards')
        if canton_offsets is not None:
            canton_offsets = np.asarray(canton_offsets,dtype=float)
            if canton_offsets.shape!=(len(prepared.canton_names),len(MODES)) or not np.isfinite(canton_offsets).all():
                raise ValueError('Expected one finite mode vector per prepared canton')
        probabilities = np.zeros_like(prepared.base, dtype=float)
        derivative = np.zeros_like(prepared.base, dtype=float) if rewards is not None else None
        for plan, group in prepared.groups:
            layers = self._layers(plan)
            cells = sum(len(layer['target']) + layer['states'] for layer in layers)
            size = max(1, min(self.sampler.group_size, SAMPLING_WORKSPACE_BYTES // max(1, 64*cells)))
            if self.native is not None:
                size = max(1,SAMPLING_WORKSPACE_BYTES//max(1,32*plan.num_trips*len(MODES)))
            for start in range(0, len(group), size):
                indices = group[start:start+size]
                rows = prepared.boundaries[indices, None] + np.arange(plan.num_trips)
                values = np.array(prepared.base[rows], dtype=float)
                values[:, :, MODES.index('car')] += offsets[rows]
                if canton_offsets is not None:
                    values += canton_offsets[prepared.tour_canton_codes[indices]][:,None,:]
                function = self._group if self.native is None else self.native.evaluate
                result, tangent = function(values, layers, plan, None if rewards is None else rewards[rows])
                probabilities[rows] = result
                if derivative is not None:
                    derivative[rows] = tangent
        return probabilities, derivative

    def _layers(self, plan):
        if plan in self.cache:
            self.cache.move_to_end(plan)
            return self.cache[plan]
        layers = []
        for segment in plan.segments:
            for layer in self.sampler.cache.get(*segment.key).layers:
                target = np.repeat(np.arange(len(layer.offsets)-1), np.diff(layer.offsets))
                order = np.argsort(layer.sources, kind='stable')
                sources = layer.sources[order]
                starts = np.r_[0, np.flatnonzero(np.diff(sources))+1]
                layers.append({'source': layer.sources, 'mode': layer.modes, 'target': target,
                               'offsets': layer.offsets[:-1], 'states': len(layer.offsets)-1,
                               'order': order, 'starts': starts, 'unique': sources[starts],
                               'history': None if layer.history is None else layer.history @ plan.passenger_history})
        count = sum(len(layer['target']) for layer in layers)
        if self.sampler.cache.max_entries and count <= self.sampler.cache.max_edges:
            while self.cache and (len(self.cache) >= self.sampler.cache.max_entries
                                  or self.edges+count > self.sampler.cache.max_edges):
                _, old = self.cache.popitem(last=False)
                self.edges -= sum(len(layer['target']) for layer in old)
            self.cache[plan] = layers
            self.edges += count
        return layers

    @staticmethod
    def _conditional(scores, normalizer):
        shifted = np.full_like(scores, -np.inf)
        np.subtract(scores, normalizer, out=shifted, where=np.isfinite(scores) & np.isfinite(normalizer))
        return np.exp(shifted)

    @classmethod
    def _group(cls, values, layers, plan, rewards):
        count = len(values)
        forward = [np.zeros((count, 1))]
        forward_reward = [np.zeros((count, 1))]
        utilities = []
        for t, layer in enumerate(layers):
            utility = values[:, t, layer['mode']].copy()
            if layer['history'] is not None:
                utility += layer['history']
            utilities.append(utility)
            score = forward[-1][:, layer['source']] + utility
            weights = np.logaddexp.reduceat(score, layer['offsets'], axis=1)
            if rewards is not None:
                probability = cls._conditional(score, weights[:, layer['target']])
                value = forward_reward[-1][:, layer['source']] + rewards[:, t, layer['mode']]
                forward_reward.append(np.add.reduceat(probability*value, layer['offsets'], axis=1))
            forward.append(weights)
        targets = plan.final_targets or (plan.final_target,)
        total = np.logaddexp.reduce(forward[-1][:, targets], axis=1)
        if not np.isfinite(total).all():
            raise ValueError('Tour has no feasible sequence returning its vehicles')
        expected_reward = (np.sum(cls._conditional(forward[-1][:, targets], total[:, None])
                                  * forward_reward[-1][:, targets], axis=1)
                           if rewards is not None else None)
        backward = np.full_like(forward[-1], -np.inf)
        backward[:, targets] = 0
        backward_reward = np.zeros_like(backward)
        probabilities = np.zeros_like(values)
        derivative = np.zeros_like(values) if rewards is not None else None
        for t in range(len(layers)-1, -1, -1):
            layer = layers[t]
            source, target, modes = layer['source'], layer['target'], layer['mode']
            score = forward[t][:, source] + utilities[t] + backward[:, target]
            probability = cls._conditional(score, total[:, None])
            if rewards is not None:
                tangent = probability*(forward_reward[t][:, source] + rewards[:, t, modes]
                                       + backward_reward[:, target] - expected_reward[:, None])
            for mode in range(len(MODES)):
                mask = modes == mode
                probabilities[:, t, mode] = probability[:, mask].sum(axis=1)
                if derivative is not None:
                    derivative[:, t, mode] = tangent[:, mask].sum(axis=1)
            score = utilities[t] + backward[:, target]
            previous = np.full_like(forward[t], -np.inf)
            previous[:, layer['unique']] = np.logaddexp.reduceat(score[:, layer['order']], layer['starts'], axis=1)
            if rewards is not None:
                conditional = cls._conditional(score, previous[:, source])
                value = rewards[:, t, modes] + backward_reward[:, target]
                new_reward = np.zeros_like(previous)
                new_reward[:, layer['unique']] = np.add.reduceat(
                    (conditional*value)[:, layer['order']], layer['starts'], axis=1)
                backward_reward = new_reward
            backward = previous
        return probabilities, derivative
