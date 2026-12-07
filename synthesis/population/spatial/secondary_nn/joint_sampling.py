"""Normalized overlapping experts and vectorized within-cell destination scoring."""

import numpy as np
from .joint_network import local_taper
from .tools import (
    DistanceDestinationSampler,
    base_activity_purpose,
    require_purpose_mask,
)


def facility_catalogue(wrapper, purpose):
    base = base_activity_purpose(purpose)
    cache = getattr(wrapper, "_joint_facility_cache", None)
    if cache is None:
        wrapper._joint_facility_cache = cache = {}
    if base not in cache:
        sampler = DistanceDestinationSampler(
            wrapper.s.all_h3,
            wrapper.destination_index[base],
            wrapper.destination_index_xy[base],
        )
        prior = np.concatenate(
            [
                wrapper.car_available_probabilities[base][cell]
                for cell in wrapper.s.all_h3
                if cell in wrapper.destination_index[base]
            ]
        )
        qualities = np.asarray(
            [
                wrapper._pt_facility_weights[facility[0]]
                for facility in sampler.facilities
            ]
        )
        cache[base] = (
            sampler,
            prior,
            qualities,
            {cell: i for i, cell in enumerate(wrapper.s.all_h3)},
        )
    return cache[base]


def radial_weights(wrapper, distances):
    centres = wrapper.c.model.radial_centres.detach().cpu().numpy()
    radius = np.log1p(distances) / np.log(100001.0)
    basis = np.exp(-0.5 * ((radius[:, None] - centres) / 0.12) ** 2)
    utilities = basis @ wrapper._joint_radial_coefficients
    return np.exp(utilities - utilities.max())


def sample_local(wrapper, person_matrix, geometry, target_distance=None):
    purpose = geometry["purpose"]
    leaves, probability = wrapper.s.predict_level2_short(
        person_matrix,
        **geometry,
        target_distance=target_distance,
        radius_m=wrapper.local_query_radius_m,
        min_candidates=1,
        strict_radius=True,
        return_distribution=True,
        purpose_supported_mask=require_purpose_mask(
            wrapper.short_destination_support_masks, purpose
        ),
        candidate_weights=lambda indices: wrapper._pt_weights(
            "short", purpose, candidate_indices=indices
        ),
    )
    if not len(leaves):
        return None
    sampler, prior, quality, positions = facility_catalogue(wrapper, purpose)
    cell_indices = np.asarray([positions[cell] for cell in leaves], np.int64)
    counts = sampler.offsets[cell_indices + 1] - sampler.offsets[cell_indices]
    group = np.repeat(np.arange(len(leaves)), counts)
    starts = np.repeat(sampler.offsets[cell_indices], counts)
    in_group = np.arange(counts.sum()) - np.repeat(
        np.r_[0, np.cumsum(counts)[:-1]], counts
    )
    indices = starts + in_group
    xy = sampler.xy[indices]
    distances = np.hypot(
        xy[:, 0] - geometry["origin_x"], xy[:, 1] - geometry["origin_y"]
    )
    weights = (
        prior[indices]
        * quality[indices] ** wrapper._pt_strength
        * radial_weights(wrapper, distances)
    )
    ids = [sampler.facilities[i][0] for i in indices]
    weights *= wrapper.opening_policy.facility_mask(
        purpose, ids, wrapper._activity_start_time, wrapper._activity_duration_seconds
    )
    normalizers = np.bincount(group, weights=weights, minlength=len(leaves))
    weights = weights / np.maximum(normalizers[group], 1e-30) * probability[group]
    if target_distance is None:
        weights *= local_taper(distances, wrapper.local_inner_m, wrapper.local_outer_m)
    else:
        sigma = max(1.0, 0.1 * float(target_distance))
        logits = -0.5 * ((distances - target_distance) / sigma) ** 2
        allowed = weights > 0
        if not allowed.any():
            return None
        weights[allowed] *= np.exp(logits[allowed] - logits[allowed].max())
    total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        return None
    index = int(geometry["rng"].choice(len(indices), p=weights / total))
    return sampler.facilities[indices[index]]


def predict_joint(wrapper, person_matrix, geometry, target_distance):
    wrapper.last_selected_expert = "hierarchy"
    wrapper.last_short_probability = 0.0
    wrapper.last_routing_level = "hierarchy"
    if (
        wrapper.use_target_distance
        and target_distance <= wrapper.short_trip_threshold_m
    ):
        local = sample_local(wrapper, person_matrix, geometry, target_distance)
        if local is not None:
            wrapper.last_selected_expert, wrapper.last_short_probability = "short", 1.0
            wrapper.last_routing_level = "target_distance"
            return local
    root = wrapper._predict_level0_from_person(person_matrix, **geometry)
    middle = wrapper._predict_level1_from_person(
        person_matrix, level0_h3=root, **geometry
    )
    leaf = wrapper._predict_level2_from_person(
        person_matrix, level0_h3=root, level1_h3=middle, **geometry
    )
    candidate = wrapper.sample_company_in_l2(
        geometry["purpose"],
        middle,
        leaf,
        geometry["rng"],
        wrapper._current_can_drive,
        geometry["home_x"],
        geometry["home_y"],
        origin_x=geometry["origin_x"],
        origin_y=geometry["origin_y"],
        target_distance=target_distance if wrapper.use_target_distance else None,
    )
    if wrapper.use_target_distance:
        return candidate
    distance = np.hypot(
        candidate[1].x - geometry["origin_x"], candidate[1].y - geometry["origin_y"]
    )
    chance = float(local_taper(distance, wrapper.local_inner_m, wrapper.local_outer_m))
    wrapper.last_short_probability = chance
    if chance > 0 and geometry["rng"].random() < chance:
        local = sample_local(wrapper, person_matrix, geometry)
        if local is not None:
            wrapper.last_selected_expert, wrapper.last_routing_level = (
                "short",
                "smooth_overlap",
            )
            return local
    return candidate
