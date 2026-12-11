"""Survey-weighted distribution distances with explicit missing/no-path mass."""
import numpy as np
import pandas as pd


# Upper thresholds; the final category always contains overflow. A separate category
# contains routing failures, so difficult observations cannot disappear from the fit.
SPECS = {
    "transfers": ("transfers", [.5, 1.5, 2.5, 3.5, 4.5], True),
    "rail_transfers": ("transfers", [.5, 1.5, 2.5, 3.5], True),
    "intermodal_transfers": ("transfers", [.5, 1.5, 2.5, 3.5], True),
    "other_transfers": ("transfers", [.5, 1.5, 2.5, 3.5], True),
    **{"used_" + mode: ("usage", [.5], False) for mode in ("rail", "bus", "tram", "other")},
    "mode_combination": ("usage", [x+.5 for x in range(15)], False),
    "route_distance_m": ("distance", [1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000], True),
    "detour_ratio": ("distance", [1, 1.2, 1.5, 2, 3, 5], True),
    "total_time_s": ("duration", [300, 600, 900, 1800, 2700, 3600, 5400, 7200, 10800], True),
    "access_distance_m": ("access_egress", [0.1, 100, 250, 500, 1000, 2000, 5000], True),
    "egress_distance_m": ("access_egress", [0.1, 100, 250, 500, 1000, 2000, 5000], True),
    "walk_time_s": ("walk", [0.1, 120, 300, 600, 900, 1800, 3600], True),
    "wait_time_s": ("wait", [0.1, 120, 300, 600, 900, 1800, 3600], True),
}


def aligned(reference, response):
    if response.request_index.duplicated().any() or set(response.request_index) != set(reference.request_index):
        raise ValueError("Router returned missing, duplicate or foreign request IDs")
    result = response.set_index("request_index").loc[reference.request_index].reset_index()
    if result.success.isna().any():
        raise ValueError("Router did not report success for every request")
    for name in SPECS:
        if name not in ("detour_ratio", "mode_combination") and name not in result:
            raise ValueError("Missing router metric: " + name)
    return result


class DistributionObjective:
    specs = SPECS

    def __init__(self, reference, settings, enabled=None):
        self.reference = reference.reset_index(drop=True).copy()
        self.settings = settings
        self.reference["detour_ratio"] = self.reference.route_distance_m / self.reference.od_distance_m.clip(lower=100)
        self.reference["mode_combination"] = mode_combination(self.reference)
        self.enabled = set(enabled if enabled is not None else self.specs)
        self.targets = self.statistics(self.reference, reference=True)
        if not self.targets:
            raise ValueError("No valid distribution targets")

    def statistics(self, frame, reference=False):
        result = {}
        for name, (group, thresholds, ordinal) in self.specs.items():
            if name not in self.enabled:
                continue
            values = frame[name].to_numpy(float)
            observed = self.reference[name].to_numpy(float)
            for distance_bin in sorted(self.reference.distance_bin.unique()):
                mask = (self.reference.distance_bin.to_numpy() == distance_bin) & np.isfinite(observed) & self.observation_mask(name)
                weights = self.reference.weight.to_numpy(float)[mask]
                if not len(weights):
                    continue
                valid = np.isfinite(values[mask]) & frame.success.to_numpy(bool)[mask]
                categories = np.searchsorted(thresholds, values[mask], side="right")
                categories[~valid] = len(thresholds) + 1
                probabilities = np.bincount(categories, weights=weights, minlength=len(thresholds)+2) / weights.sum()
                key = f"{name}/distance_{distance_bin}"
                result[key] = dict(metric=name, group=group, distance_bin=int(distance_bin),
                    thresholds=thresholds, ordinal=ordinal, probabilities=probabilities.tolist(),
                    n=int(mask.sum()), weight=float(weights.sum()), effective_n=float(weights.sum()**2 / (weights @ weights)))
        return result

    def observation_mask(self, name):
        return np.ones(len(self.reference), dtype=bool)

    def component_loss(self, target, p, q):
        if target['ordinal']:
            return float(np.mean((np.cumsum(p[:-1])-np.cumsum(q[:-1]))**2) + (p[-1]-q[-1])**2)
        return float(.5*np.sum((np.sqrt(p)-np.sqrt(q))**2))

    def group_loss(self, group, metric_losses):
        return float(np.mean([v for k,v in metric_losses.items() if self.specs[k][0] == group]))

    def evaluate(self, response):
        frame = response.copy()
        frame["detour_ratio"] = frame.route_distance_m.to_numpy() / self.reference.od_distance_m.clip(lower=100).to_numpy()
        frame["mode_combination"] = mode_combination(frame)
        statistics = self.statistics(frame)
        return self.evaluate_statistics(statistics, float(np.average(~frame.success.to_numpy(bool), weights=self.reference.weight)))

    def evaluate_statistics(self, statistics, failure_fraction):
        for key, target in self.targets.items():
            candidate = statistics[key]
            if candidate['thresholds'] != target['thresholds'] or candidate['metric'] != target['metric']:
                raise ValueError('Cached routing statistic schema differs: '+key)
            probabilities = np.asarray(candidate['probabilities'], float)
            if probabilities.shape != np.asarray(target['probabilities']).shape or not np.isfinite(probabilities).all() or (probabilities < 0).any() or not np.isclose(probabilities.sum(),1.,rtol=0.,atol=1e-10):
                raise ValueError('Invalid cached probabilities: '+key)
        if not np.isfinite(failure_fraction) or not 0 <= failure_fraction <= 1:
            raise ValueError('Invalid cached route failure fraction')
        metric_losses = {}
        details = {}
        for name in sorted(self.enabled):
            items = [(key, target) for key, target in self.targets.items() if target["metric"] == name]
            if not items:
                continue
            masses = np.array([item[1]["weight"] for item in items], float)
            masses /= masses.sum()
            balance = self.settings.bin_balance
            weights = (1-balance)*masses + balance / len(items)
            # Shrink the contribution of sparse bins without throwing them away.
            precision = np.array([item[1]["effective_n"] for item in items])
            weights *= precision / (precision + self.settings.minimum_observations)
            weights /= weights.sum()
            loss = 0.
            for weight, (key, target) in zip(weights, items):
                p = np.array(target["probabilities"])
                q = np.array(statistics[key]["probabilities"])
                component = self.component_loss(target, p, q)
                details[key] = dict(loss=component, bin_weight=float(weight))
                loss += weight * component
            metric_losses[name] = float(loss)
        group_losses = {}
        for group in self.settings.group_weights:
            values = [value for name, value in metric_losses.items() if self.specs[name][0] == group]
            if values:
                group_losses[group] = self.group_loss(group, metric_losses)
        denominator = sum(self.settings.group_weights[group] for group in group_losses)
        loss = sum(self.settings.group_weights[group] * value for group, value in group_losses.items()) / denominator
        return dict(loss=float(loss), groups=group_losses, metrics=metric_losses,
                    components=details, statistics=statistics,
                    failure_weight_fraction=float(failure_fraction))


def bootstrap_loss(reference, response, settings, enabled, seed, scales=None):
    """Respondent cluster bootstrap of final fit, not parameter confidence intervals."""
    rng = np.random.default_rng(seed)
    people = np.sort(reference.person_id.unique())
    losses = []
    for _ in range(settings.bootstrap_replicates):
        counts = pd.Series(rng.choice(people, len(people), replace=True)).value_counts()
        weights = reference.person_id.map(counts).fillna(0).to_numpy()
        keep = weights > 0
        sample = reference.loc[keep].copy().reset_index(drop=True)
        sample["weight"] *= weights[keep]
        if settings.objective_profile == 'pt_priorities':
            from calibration.pt_routing_dib.focused_objective import FocusedObjective
            objective = FocusedObjective(sample, settings, enabled, scales=scales)
        else:
            objective = DistributionObjective(sample, settings, enabled)
        losses.append(objective.evaluate(response.loc[keep].reset_index(drop=True))['loss'])
    return dict(replicates=len(losses), mean=float(np.mean(losses)),
                percentile_95=np.quantile(losses, [.025, .975]).tolist(),
                interpretation="Respondent-bootstrap uncertainty in distribution loss; not coefficient uncertainty")


def mode_combination(frame):
    return sum(frame["used_" + mode].to_numpy() * 2**i for i, mode in enumerate(("rail", "bus", "tram", "other")))
