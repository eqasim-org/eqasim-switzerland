"""Shared respondent-cluster bootstrap for weighted trip-mode shares."""
import numpy as np
import pandas as pd

MODES = ["car", "pt", "walk", "bike", "car_passenger"]


def compute_confidence_interval(observations, by=None, *, confidence_level=0.95,
                                bootstrap_samples=1000, random_seed=0):
    """Return weighted shares and percentile bounds from respondent bootstrap draws.

    Required columns: person_id, mode, weight and optionally ``by``. All trips of
    a sampled respondent in a group travel together. Groups are resampled
    independently; these are marginal intervals conditional on each group's sample.
    Survey weights remain fixed. The input frame is never modified.
    """
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between zero and one")
    if not isinstance(bootstrap_samples, (int, np.integer)) or bootstrap_samples < 2:
        raise ValueError("bootstrap_samples must be an integer of at least two")
    data = observations.copy()
    if data.person_id.isna().any():
        raise ValueError("Confidence intervals require respondent identifiers")
    if not np.isfinite(data.weight).all() or data.weight.lt(0).any():
        raise ValueError("Survey weights must be finite and nonnegative")
    data = data.loc[data['mode'].isin(MODES) & data.weight.gt(0)].copy()
    data["group"] = data[by] if by else "global"
    rng = np.random.default_rng(random_seed)
    tail = (1 - confidence_level) / 2
    rows = []
    for group, sample in data.groupby("group", observed=False, sort=True):
        person_mode = (sample.groupby(["person_id", "mode"], observed=True).weight.sum()
                       .unstack("mode", fill_value=0).reindex(columns=MODES, fill_value=0))
        values = person_mode.to_numpy(dtype=float)
        n_persons = len(values)
        total = values.sum()
        estimate = values.sum(axis=0) / total if total else np.full(len(MODES), np.nan)
        lower = upper = np.full(len(MODES), np.nan)
        if n_persons >= 2:
            draws = []
            # Bound temporary arrays even for the national 34,000-person sample.
            batch_size = max(1, min(64, 1_000_000 // n_persons))
            for start in range(0, bootstrap_samples, batch_size):
                indices = rng.integers(n_persons, size=(min(batch_size, bootstrap_samples - start), n_persons))
                sums = values[indices].sum(axis=1)
                draws.append(sums / sums.sum(axis=1, keepdims=True))
            lower, upper = np.quantile(np.concatenate(draws), [tail, 1 - tail], axis=0)
        counts = sample['mode'].value_counts()
        for i, mode in enumerate(MODES):
            rows.append(dict(group=group, mode=mode, share=estimate[i], lower=lower[i], upper=upper[i],
                             sample_trips=int(counts.get(mode, 0)), group_sample_trips=len(sample),
                             group_sample_persons=n_persons, weighted_trips=values[:, i].sum(),
                             group_weighted_trips=total))
    columns = ["group", "mode", "share", "lower", "upper", "sample_trips", "group_sample_trips",
               "group_sample_persons", "weighted_trips", "group_weighted_trips"]
    return pd.DataFrame(rows, columns=columns)
