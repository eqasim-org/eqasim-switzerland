"""Shared representations and calibrated geometry for all destination experts."""

import numpy as np
import torch
from torch import nn
from .choice_model import NeuralChoiceModel, ResidualBlock
from .feature_encoding import N_PERSON_STATIC, OSM_CANDIDATE_INDICES


class LogGeometryScaler:
    """Fast, identical physical distance encoding for every head and inference."""

    def transform(self, values):
        values = np.maximum(np.nan_to_num(np.asarray(values, dtype=np.float32)), 0.0)
        result = np.log1p(values)
        result[..., :3] /= np.log(100001.0)
        result[..., 3] /= 5.0
        return result


class SharedContext(nn.Module):
    def __init__(self, input_dim, width=32, trip_width=16):
        super().__init__()
        self.person = ResidualBlock(N_PERSON_STATIC, width, dropout_rate=0.1)
        self.trip = ResidualBlock(
            input_dim - N_PERSON_STATIC, trip_width, dropout_rate=0.1
        )
        self.fusion = nn.Sequential(nn.Linear(width + trip_width, width), nn.SiLU())
        self._cached = None

    def train(self, mode=True):
        self._cached = None
        return super().train(mode)

    def forward(self, inputs):
        if (
            not self.training
            and not torch.is_grad_enabled()
            and self._cached is not None
        ):
            previous, output = self._cached
            if inputs.shape == previous.shape and torch.equal(inputs, previous):
                return output
        result = self.fusion(
            torch.cat(
                [
                    self.person(inputs[..., :N_PERSON_STATIC]),
                    self.trip(inputs[..., N_PERSON_STATIC:]),
                ],
                dim=-1,
            )
        )
        if not self.training and not torch.is_grad_enabled():
            self._cached = (inputs.detach().clone(), result.detach())
        return result


class JointChoiceHead(NeuralChoiceModel):
    def __init__(
        self, person_input_dim, candidate_input_dim, context_encoder, radial_head
    ):
        super().__init__(
            person_input_dim,
            candidate_input_dim,
            hidden_dim=48,
            dropout_rate=0.1,
            osm_feature_indices=OSM_CANDIDATE_INDICES,
        )
        self.person_tower = context_encoder
        self.radial_head = radial_head
        centres = np.log1p(
            np.array([10, 50, 200, 500, 1000, 1800, 5000, 15000, 50000])
        ) / np.log(100001.0)
        self.register_buffer(
            "radial_centres", torch.as_tensor(centres, dtype=torch.float32)
        )

    def forward(
        self, person_static, person_dynamic, candidate_static, candidate_dynamic
    ):
        context = self.person_tower(torch.cat([person_static, person_dynamic], dim=-1))
        utilities = super().forward(
            person_static,
            person_dynamic,
            candidate_static,
            candidate_dynamic,
            person_embedding=context,
        )
        radius = candidate_dynamic[..., 2]
        basis = torch.exp(
            -0.5 * ((radius[..., None] - self.radial_centres) / 0.12) ** 2
        )
        return utilities + (basis * self.radial_head(context)[:, None, :]).sum(-1)


def local_taper(distance_m, inner_m=1200.0, outer_m=1800.0):
    """A C1-continuous handoff; no observed target or proposed radius is an input."""
    if not 0 <= inner_m < outer_m:
        raise ValueError("Local transition needs 0 <= inner < outer")
    value = np.clip((np.asarray(distance_m) - inner_m) / (outer_m - inner_m), 0.0, 1.0)
    return 1.0 - value * value * (3.0 - 2.0 * value)
