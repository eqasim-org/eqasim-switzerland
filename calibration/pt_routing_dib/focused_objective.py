"""Explicit PT priorities, with fixed training-baseline normalization."""
import numpy as np

from calibration.pt_routing_dib.objective import DistributionObjective, SPECS


class FocusedObjective(DistributionObjective):
    specs = {k: v for k, v in SPECS.items() if v[0] in ('transfers', 'usage')}
    specs.update({name: ('in_vehicle', [300, 600, 900, 1800, 2700, 3600, 5400, 7200, 10800], True)
                  for name in ['in_vehicle_time_s', 'in_vehicle_rail_s', 'in_vehicle_bus_s',
                               'in_vehicle_tram_s', 'in_vehicle_other_s']})

    def __init__(self, reference, settings, enabled=None, scales=None):
        self.scales = scales or dict.fromkeys(settings.group_weights, 1.)
        super().__init__(reference, settings, enabled)

    def observation_mask(self, name):
        if name.startswith('in_vehicle_') and name != 'in_vehicle_time_s':
            mode = name.removeprefix('in_vehicle_').removesuffix('_s')
            return self.reference['used_'+mode].to_numpy() > 0
        return super().observation_mask(name)

    def component_loss(self, target, p, q):
        # Failed routes have a separate penalty; never let failures count as
        # observed long journeys or high-transfer journeys.
        p = p[:-1] / max(p[:-1].sum(), 1e-15)
        q = q[:-1] / max(q[:-1].sum(), 1e-15)
        if target['ordinal']:
            residual = np.cumsum(q)[:-1] - np.cumsum(p)[:-1]
            multiplier = np.ones_like(residual)
            if target['group'] == 'transfers':
                # F_sim(k)>F_obs(k) means too few trips with transfers > k.
                multiplier[residual > 0] = self.settings.transfer_underestimate_multiplier
            return float(np.mean(multiplier * residual**2))
        loss = float(.5*np.sum((np.sqrt(p)-np.sqrt(q))**2))
        if target['metric'] == 'used_rail' and q[1] > p[1]:
            loss *= self.settings.rail_overuse_multiplier
        return loss

    def group_loss(self, group, metric_losses):
        values = {k:v for k,v in metric_losses.items() if self.specs[k][0] == group}
        # Total transfers dominates transfer subtypes. Total in-vehicle duration
        # receives half the duration weight, mode-specific durations the other half.
        primary = {'transfers': ('transfers', .7), 'in_vehicle': ('in_vehicle_time_s', .5)}
        if group in primary:
            name, weight = primary[group]
            secondary = [v for k,v in values.items() if k != name]
            if name in values and secondary:
                return float(weight*values[name] + (1-weight)*np.mean(secondary))
        return float(np.mean(list(values.values())))

    def evaluate_statistics(self, statistics, failure_fraction):
        result = super().evaluate_statistics(statistics, failure_fraction)
        result['unscaled_groups'] = result['groups'].copy()
        result['groups'] = {k:v/self.scales[k] for k,v in result['groups'].items()}
        result['failure_penalty'] = result['failure_weight_fraction']
        result['loss'] = (sum(self.settings.group_weights[k]*v for k,v in result['groups'].items()) /
                          sum(self.settings.group_weights[k] for k in result['groups']) + result['failure_penalty'])
        return result
