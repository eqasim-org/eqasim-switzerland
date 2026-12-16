"""Shared selection of reference trips inside the daily routing time window."""
import logging

import pandas as pd


def filter_daytime_trips(trips):
    """Keep original departure times in [0, 24 h), without wrapping late trips."""
    departure = pd.to_numeric(trips['departure_time'], errors='coerce')
    valid = departure.ge(0) & departure.lt(24 * 3600)
    logging.getLogger('synpp').info(
        'Excluded %s reference trips outside the 0–24 h departure window', int((~valid).sum()))
    return trips.loc[valid].copy().reset_index(drop=True)
