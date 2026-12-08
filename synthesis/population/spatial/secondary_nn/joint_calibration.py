"""Exact hierarchy neighbourhood mass; no sampled alternatives or selector labels."""

import numpy as np
import torch
from scipy.spatial import cKDTree
from .joint_network import LogGeometryScaler
from .joint_geometry import soft_chain_weights
from .joint_distance import cell_log_distance_prior


class HierarchyCalibration:
    def __init__(self, packs, base, tree, detour):
        self.packs, self.base, self.detour = packs, base, detour
        self.middle_root = {
            middle: root for root, branches in tree.items() for middle in branches
        }
        self.leaf_middle = {
            leaf: middle
            for branches in tree.values()
            for middle, leaves in branches.items()
            for leaf in leaves
        }
        self.positions = {
            head: {cell: i for i, cell in enumerate(pack["ids"])}
            for head, pack in packs.items()
        }
        self.search = cKDTree(packs["local"]["xy"])
        self.detour_indices = {
            head: detour.get_cell_indices(pack["xy"][:, 0], pack["xy"][:, 1])
            for head, pack in packs.items()
        }
        self.geometry = LogGeometryScaler()
        self.cache = {}

    def distribution(self, models, head, row_id, candidates, static, dynamic):
        key = (head, int(row_id), tuple(candidates), str(static.device))
        if key not in self.cache:
            row = self.base["frame"].iloc[row_id]
            pack = self.packs[head]
            xy = pack["xy"][candidates]
            radius = np.hypot(xy[:, 0] - row.origin_x, xy[:, 1] - row.origin_y)
            work = (
                np.hypot(xy[:, 0] - row.work_x, xy[:, 1] - row.work_y)
                if np.isfinite([row.work_x, row.work_y]).all()
                else np.zeros(len(xy))
            )
            origin = self.detour.get_cell_indices([row.origin_x], [row.origin_y])[0]
            factor = self.detour.get_detour_factor_by_index(
                np.full(len(xy), origin), self.detour_indices[head][candidates]
            )
            geom = np.column_stack(
                [
                    np.hypot(xy[:, 0] - row.home_x, xy[:, 1] - row.home_y),
                    work,
                    radius,
                    factor,
                ]
            )
            mobility = self.base["mobility"][row_id]
            driver = bool(row.car_availability) and mobility[5] > 0.5
            strength = 0.15 if driver else (1.25 if mobility[0] < 0.5 else 1.0)
            bias = (
                np.log(
                    np.maximum(pack["quality_weights"][row.purpose][candidates], 1e-12)
                )
                * strength
            )
            bias += np.log(
                soft_chain_weights(
                    geom[:, 0],
                    geom[:, 1],
                    radius,
                    row.chain_state,
                    pack["cell_radii"][candidates],
                )
            )
            if pack.get("distance_prior") is not None:
                bias += cell_log_distance_prior(
                    pack["bounds"][candidates],
                    row.origin_x,
                    row.origin_y,
                    row.target_distance,
                    pack["distance_prior"],
                )
            if len(self.cache) >= 256:
                self.cache.clear()
            self.cache[key] = (
                torch.as_tensor(self.geometry.transform(geom), device=static.device)[
                    None
                ],
                torch.as_tensor(bias, device=static.device),
                torch.as_tensor(radius, device=static.device),
            )
        geometry, bias, radius = self.cache[key]
        logits = (
            models[head](
                static[row_id : row_id + 1],
                dynamic[row_id : row_id + 1],
                self.packs[head]["static_tensor"][
                    torch.as_tensor(candidates, device=static.device)
                ][None],
                geometry,
            )[0]
            + bias
        )
        return torch.softmax(logits, -1), radius

    def loss(self, models, row_id, static, dynamic):
        row = self.base["frame"].iloc[row_id]
        policy = self.base["opening_policy"]
        masks = policy.node_masks(
            row.purpose, row.arrival_time, row.activity_duration_h * 3600.0
        )
        near = np.asarray(
            self.search.query_ball_point([row.origin_x, row.origin_y], 5000.0), np.int64
        )
        near = near[masks[2][near]]
        # No local opportunities means zero nearby mass under any admissible hierarchy.
        if not len(near):
            return static.new_zeros(())
        local = self.packs["local"]
        regional = self.packs["regional"]
        medium = self.packs["subregional"]
        near_middle = {self.leaf_middle[local["ids"][i]] for i in near}
        roots = {self.middle_root[middle] for middle in near_middle}
        root_indices = np.flatnonzero(masks[0])
        root_p, _ = self.distribution(
            models, "regional", row_id, root_indices, static, dynamic
        )
        root_offsets = {regional["ids"][i]: j for j, i in enumerate(root_indices)}
        mass = static.new_zeros(3)
        thresholds = static.new_tensor([500.0, 1500.0, 5000.0])
        for root in sorted(roots):
            children = medium["groups"][root]
            children = children[masks[1][children]]
            mid_p, _ = self.distribution(
                models, "subregional", row_id, children, static, dynamic
            )
            for j, index in enumerate(children):
                middle = medium["ids"][index]
                if middle not in near_middle:
                    continue
                leaves = local["groups"][middle]
                leaves = leaves[masks[2][leaves]]
                leaf_p, radius = self.distribution(
                    models, "local", row_id, leaves, static, dynamic
                )
                mass = mass + root_p[root_offsets[root]] * mid_p[j] * (
                    leaf_p[:, None] * (radius[:, None] <= thresholds)
                ).sum(0)
        observed = thresholds.ge(float(row.target_distance)).float()
        return torch.nn.functional.binary_cross_entropy(
            mass.clamp(1e-9, 1.0 - 1e-7), observed
        )
