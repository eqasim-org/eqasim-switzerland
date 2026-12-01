"""Select the common observed and simulated cohort for passenger comparisons."""

import pandas as pd


def filter_to_simulated_flow(reference, simulated, keys):
    """Retain pairs with recorded daily movements, including their zero-flow hours."""
    daily = simulated.groupby(keys, as_index = False)[["boardings", "alightings"]].sum()
    supported = daily.loc[daily["boardings"].add(daily["alightings"]).gt(0), keys]
    keep = pd.MultiIndex.from_frame(reference[keys]).isin(pd.MultiIndex.from_frame(supported))
    return reference.loc[keep].copy()
