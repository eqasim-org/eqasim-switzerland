"""Distance supervision for choices among large regional cells."""

import torch
from torch.nn.functional import smooth_l1_loss


def relative_range_penalty(bounds, observed):
    """Score incompatible radii, with twice the penalty for underestimation."""
    observed = observed[:, None]
    tolerance = torch.minimum(observed * 0.1 + 1.0, observed.new_tensor(25.0))
    under = torch.relu(observed - bounds[..., 1] - tolerance)
    over = torch.relu(bounds[..., 0] - observed - tolerance)
    error = (under + over) / (observed + 100.0)
    return smooth_l1_loss(
        error, torch.zeros_like(error), reduction="none"
    ) * torch.where(under > 0, 2.0, 1.0)
