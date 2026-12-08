"""Conservative, soft remaining-chain feasibility for every joint-model choice."""

import numpy as np
from .chain_state import CHAIN_STATE_FEATURES


def cell_distance_bounds(bounds, origin_x, origin_y, uncertainty_m=0.0):
    """Conservative radial support of cell boxes, including catalogue label uncertainty."""
    bounds = np.asarray(bounds, dtype=np.float64)
    dx = np.maximum(
        np.maximum(bounds[..., 0] - origin_x, origin_x - bounds[..., 2]), 0.0
    )
    dy = np.maximum(
        np.maximum(bounds[..., 1] - origin_y, origin_y - bounds[..., 3]), 0.0
    )
    far_x = np.maximum(abs(bounds[..., 0] - origin_x), abs(bounds[..., 2] - origin_x))
    far_y = np.maximum(abs(bounds[..., 1] - origin_y), abs(bounds[..., 3] - origin_y))
    return np.stack(
        [
            np.maximum(0.0, np.hypot(dx, dy) - uncertainty_m),
            np.hypot(far_x, far_y) + uncertainty_m,
        ],
        axis=-1,
    ).astype(np.float32)


def soft_chain_weights(
    home_distance, work_distance, origin_distance, state, cell_radius=0.0
):
    """Penalize detours that cannot fit the remaining budget; never exclude a place."""
    result = np.ones_like(np.asarray(origin_distance), dtype=np.float64)
    if state is None:
        return result
    values = dict(zip(CHAIN_STATE_FEATURES, np.asarray(state).reshape(-1)))
    if not values.get("has_next_anchor", 0):
        return result
    if values.get("next_anchor_home", 0):
        onward = np.asarray(home_distance)
    elif values.get("next_anchor_work", 0):
        onward = np.asarray(work_distance)
    else:
        return result
    budget = max(
        float(values["remaining_distance_budget_m"]),
        float(values["next_anchor_distance_m"]),
    )
    # Cell boxes and catalogue matching uncertainty keep coarse cells conservative.
    uncertainty = np.asarray(cell_radius) + 250.0
    minimum = np.maximum(0.0, np.asarray(origin_distance) - uncertainty) + np.maximum(
        0.0, onward - uncertainty
    )
    excess = np.maximum(0.0, minimum - budget)
    return 0.05 + 0.95 * np.exp(-excess / max(250.0, 0.2 * budget))
