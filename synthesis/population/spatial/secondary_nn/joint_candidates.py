"""Ragged, purpose-eligible alternatives, prepared once rather than every epoch."""

from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from .feature_encoding import STATIC_CANDIDATE_FEATURES
from .tools import (
    destination_offer_masks,
    pt_destination_support,
    soft_pt_weights,
    base_activity_purpose,
)
from .joint_network import LogGeometryScaler
from .joint_geometry import soft_chain_weights, cell_distance_bounds

PREFIX = "synthesis.population.spatial.secondary_nn."


class LogStaticScaler:
    def transform(self, values):
        return (
            np.log1p(
                np.maximum(np.nan_to_num(np.asarray(values, dtype=np.float32)), 0.0)
            )
            / 10.0
        )


def configure_inputs(context):
    context.config("secondary_nn_use_target_distance", True)
    context.config("secondary_nn_match_max_m", 250.0)
    for name in ["joint_inputs", "h3"]:
        context.stage(PREFIX + name)
    context.stage("synthesis.population.destinations")
    context.stage("synthesis.population.spatial.secondary.detour_factors.factors")
    context.config("secondary_nn_no_car_no_pt_weight", 0.02)
    context.config("secondary_nn_local_outer_m", 1800.0)


def prepare_candidates(context, head):
    base = context.stage(PREFIX + "joint_inputs")
    frame = base["frame"]
    data, levels, tree = context.stage(PREFIX + "h3")
    level = dict(regional=0, subregional=1, local=2, short=2)[head]
    cells = levels[f"level_{level}"].reset_index(drop=True)
    ids = cells.h3_index.astype(str).tolist()
    positions = {cell: i for i, cell in enumerate(ids)}
    xy = np.column_stack([cells.centroid.x, cells.centroid.y])
    destinations = context.stage("synthesis.population.destinations")
    mapping = data["destinations"][["destination_id", "level_2"]].merge(
        destinations[
            ["destination_id"] + [c for c in destinations if c.startswith("offers_")]
        ],
        on="destination_id",
        validate="one_to_one",
    )
    leaves = {
        purpose: set(mapping.loc[mask, "level_2"])
        for purpose, mask in destination_offer_masks(mapping).items()
    }
    middle = {
        purpose: {
            branch
            for branches in tree.values()
            for branch, children in branches.items()
            if any(c in eligible for c in children)
        }
        for purpose, eligible in leaves.items()
    }
    roots = {
        purpose: {
            root
            for root, branches in tree.items()
            if any(branch in middle[purpose] for branch in branches)
        }
        for purpose in leaves
    }
    support = [roots, middle, leaves][level]
    qualities = pt_destination_support(data, destinations, tree, frame.purpose.unique())
    pt = soft_pt_weights(
        ids,
        qualities[level],
        frame.purpose.unique(),
        context.config("secondary_nn_no_car_no_pt_weight"),
    )
    static = cells[STATIC_CANDIDATE_FEATURES].to_numpy(np.float32)
    geometry = LogGeometryScaler()
    search = cKDTree(xy)
    eligible_ids = {
        purpose: np.asarray(
            [i for i, cell in enumerate(ids) if cell in supported], np.int32
        )
        for purpose, supported in support.items()
    }
    eligible_masks = {
        purpose: np.isin(np.arange(len(ids)), selected)
        for purpose, selected in eligible_ids.items()
    }
    branches = {}
    if head == "subregional":
        branches = {
            root: np.asarray([positions[c] for c in children], np.int32)
            for root, children in tree.items()
        }
    if head == "local":
        branches = {
            middle: np.asarray([positions[c] for c in children], np.int32)
            for sub in tree.values()
            for middle, children in sub.items()
        }
    detour = context.stage(
        "synthesis.population.spatial.secondary.detour_factors.factors"
    )
    destination_detour = detour.get_cell_indices(xy[:, 0], xy[:, 1])
    origin_detour = detour.get_cell_indices(
        frame.origin_x.to_numpy(), frame.origin_y.to_numpy()
    )

    # Store flat arrays plus offsets; batches pad only their own alternatives.

    offsets = [0]
    radial_bounds = []
    prepare_distance = context.config("secondary_nn_use_target_distance") and head in (
        "regional",
        "subregional",
    )
    all_choices, dynamics, radii, biases, labels, rows = [], [], [], [], [], []
    bounds = cells.geometry.bounds.to_numpy()
    cell_radii = np.hypot(
        np.maximum(abs(bounds[:, 0] - xy[:, 0]), abs(bounds[:, 2] - xy[:, 0])),
        np.maximum(abs(bounds[:, 1] - xy[:, 1]), abs(bounds[:, 3] - xy[:, 1])),
    )
    cell_radius = float(cell_radii.max())
    outer = float(context.config("secondary_nn_local_outer_m"))
    for row_id, row in enumerate(frame.itertuples(index=False)):
        if head == "short" and row.target_distance > outer:
            continue
        purpose = base_activity_purpose(row.purpose)
        if head == "regional":
            chosen = eligible_ids[purpose]
        elif head == "short":
            chosen = np.asarray(
                sorted(
                    search.query_ball_point(
                        [row.origin_x, row.origin_y], outer + cell_radius
                    )
                ),
                np.int32,
            )
            chosen = chosen[eligible_masks[purpose][chosen]]
        else:
            parent = (
                row.destination_level_0
                if head == "subregional"
                else row.destination_level_1
            )
            chosen = branches[parent]
            chosen = chosen[eligible_masks[purpose][chosen]]
        node_open = base["opening_policy"].candidates(
            level,
            [ids[i] for i in chosen],
            purpose,
            row.arrival_time,
            row.activity_duration_h * 3600.0,
        )
        chosen = chosen[node_open]
        target = positions[getattr(row, f"destination_level_{level}")]
        found = np.flatnonzero(chosen == target)
        if not len(found):
            continue
        points = xy[chosen]
        distances = np.hypot(points[:, 0] - row.origin_x, points[:, 1] - row.origin_y)
        work = (
            np.hypot(points[:, 0] - row.work_x, points[:, 1] - row.work_y)
            if np.isfinite([row.work_x, row.work_y]).all()
            else np.zeros(len(chosen))
        )
        factors = detour.get_detour_factor_by_index(
            np.full(len(chosen), origin_detour[row_id]), destination_detour[chosen]
        )
        raw = np.column_stack(
            [
                np.hypot(points[:, 0] - row.home_x, points[:, 1] - row.home_y),
                work,
                distances,
                factors,
            ]
        )
        mobility = base["mobility"][row_id]
        driver = bool(row.car_availability) and mobility[5] > 0.5
        strength = 0.15 if driver else (1.25 if mobility[0] < 0.5 else 1.0)
        all_choices.append(chosen)
        dynamics.append(geometry.transform(raw))
        radii.append(distances.astype(np.float32))
        if prepare_distance:
            radial_bounds.append(
                cell_distance_bounds(
                    bounds[chosen],
                    row.origin_x,
                    row.origin_y,
                    uncertainty_m=float(context.config("secondary_nn_match_max_m")),
                )
            )
        chain_weight = soft_chain_weights(
            raw[:, 0], raw[:, 1], raw[:, 2], row.chain_state, cell_radii[chosen]
        )
        biases.append(
            np.log(np.maximum(pt[row.purpose][chosen], 1e-9)) * strength
            + np.log(chain_weight)
        )
        labels.append(int(found[0]))
        rows.append(row_id)
        offsets.append(offsets[-1] + len(chosen))
    if not rows:
        raise ValueError(f"No eligible alternatives for {head}")
    root = Path(context.path())
    arrays = dict(
        choices=np.concatenate(all_choices),
        dynamic=np.concatenate(dynamics),
        radius=np.concatenate(radii),
        log_bias=np.concatenate(biases),
        offsets=np.asarray(offsets, np.int64),
        labels=np.asarray(labels, np.int64),
        rows=np.asarray(rows, np.int64),
        static=static,
        xy=xy,
        cell_radii=cell_radii,
    )
    for name, value in arrays.items():
        np.save(root / (name + ".npy"), value, allow_pickle=False)
    if prepare_distance:
        np.save(
            root / "radius_bounds.npy",
            np.concatenate(radial_bounds),
            allow_pickle=False,
        )
    return dict(
        directory=str(root),
        ids=ids,
        head=head,
        query_radius_m=outer + cell_radius,
        quality_weights=pt,
        groups=branches,
        alternatives=int(offsets[-1]),
        observations=len(rows),
    )


def validate_inputs(context):
    from .joint_policy import schema_fingerprint

    return schema_fingerprint()
