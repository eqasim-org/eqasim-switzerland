"""Distance supervision for choices among large regional cells."""

import torch
from torch.nn.functional import smooth_l1_loss


def relative_range_penalty(bounds, observed):
    """Score equal relative underestimation and overestimation equally."""
    observed = observed[:, None]
    tolerance = torch.minimum(observed * 0.1 + 1.0, observed.new_tensor(25.0))
    under = torch.relu(observed - bounds[..., 1] - tolerance)
    over = torch.relu(bounds[..., 0] - observed - tolerance)
    error = (under + over) / (observed + 100.0)
    return smooth_l1_loss(error, torch.zeros_like(error), reduction="none")


def configure_distance_prior(context):
    context.config("secondary_nn_joint_distance_prior", True)
    context.config("secondary_nn_joint_distance_prior_sigma_fraction", 0.1)
    context.config("secondary_nn_joint_distance_prior_floor", 0.001)
    context.config("secondary_nn_match_max_m", 250.0)


def distance_prior_settings(context):
    import math

    if not context.config("secondary_nn_use_target_distance") or not context.config(
        "secondary_nn_joint_distance_prior"
    ):
        return None
    sigma = float(context.config("secondary_nn_joint_distance_prior_sigma_fraction"))
    floor = float(context.config("secondary_nn_joint_distance_prior_floor"))
    tolerance = float(context.config("secondary_nn_match_max_m"))
    if (
        not all(math.isfinite(x) for x in [sigma, floor, tolerance])
        or sigma <= 0
        or not 0 < floor <= 1
        or tolerance < 0
    ):
        raise ValueError("Invalid target-distance prior settings")
    return dict(sigma_fraction=sigma, floor=floor, tolerance_m=tolerance)


def cell_log_distance_prior(bounds, origin_x, origin_y, target, settings):
    """Symmetric soft compatibility with a cell's radial range; never a hard mask."""
    import numpy as np
    from .joint_geometry import cell_distance_bounds

    ranges = cell_distance_bounds(bounds, origin_x, origin_y, settings["tolerance_m"])
    gap = np.maximum(np.maximum(ranges[..., 0] - target, target - ranges[..., 1]), 0.0)
    sigma = np.maximum(100.0, settings["sigma_fraction"] * np.asarray(target))
    return np.maximum(-0.5 * (gap / sigma) ** 2, np.log(settings["floor"])).astype(
        np.float32
    )
