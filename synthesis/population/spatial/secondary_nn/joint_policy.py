"""Purpose and exact opening-hour eligibility shared by preparation and inference."""

from collections import OrderedDict
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from synthesis.population.spatial.secondary import opening_hours
from .tools import destination_offer_masks, base_activity_purpose


class OpeningEligibility:
    def __init__(self, data, levels, destinations, tolerance_seconds=600.0):
        self.ids = [
            levels[f"level_{i}"].h3_index.astype(str).tolist() for i in range(3)
        ]
        self.positions = [{cell: i for i, cell in enumerate(ids)} for ids in self.ids]
        self.destination_positions = {
            key: i for i, key in enumerate(destinations.destination_id)
        }
        mapped = data["destinations"][
            ["destination_id", "level_0", "level_1", "level_2"]
        ].merge(destinations, on="destination_id", validate="one_to_one")
        offers = destination_offer_masks(mapped)
        nodes = [
            mapped[f"level_{i}"].map(self.positions[i]).to_numpy(dtype=np.int64)
            for i in range(3)
        ]
        mapped_positions = np.asarray(
            [self.destination_positions[key] for key in mapped.destination_id], np.int64
        )
        self.schedules, self.groups, self.membership = {}, {}, {}
        self.tolerance = float(tolerance_seconds)
        self.cache, self.schedule_cache = OrderedDict(), OrderedDict()

        # Evaluate each unique schedule once; sparse membership avoids scanning all facilities per trip.

        for purpose, offered in offers.items():
            column = purpose + "_open_intervals"
            values = (
                destinations[column]
                if column in destinations
                else pd.Series([None] * len(destinations))
            )
            codes, unique = pd.factorize(values.fillna("null"), sort=False)
            self.groups[purpose] = codes
            self.schedules[purpose] = opening_hours.encode_schedules(pd.Series(unique))
            groups = codes[mapped_positions]
            self.membership[purpose] = [
                csr_matrix(
                    (
                        np.ones(int(offered.sum()), bool),
                        (node[offered], groups[offered]),
                    ),
                    shape=(len(ids), len(unique)),
                    dtype=bool,
                )
                for ids, node in zip(self.ids, nodes)
            ]

    def open_groups(self, purpose, start, duration):
        purpose = base_activity_purpose(purpose)
        key = (purpose, None if start is None else float(start), float(duration))
        if key not in self.schedule_cache:
            schedules = self.schedules[purpose]
            self.schedule_cache[key] = (
                np.ones(len(schedules), bool)
                if start is None
                else opening_hours.eligible_candidates(
                    schedules,
                    np.arange(len(schedules)),
                    float(start),
                    float(start) + float(duration),
                    self.tolerance,
                )
            )
            if len(self.schedule_cache) > 128:
                self.schedule_cache.popitem(last=False)
        self.schedule_cache.move_to_end(key)
        return self.schedule_cache[key]

    def facility_mask(self, purpose, destination_ids, start, duration):
        purpose = base_activity_purpose(purpose)
        indices = np.asarray(
            [self.destination_positions[key] for key in destination_ids], np.int64
        )
        return self.open_groups(purpose, start, duration)[self.groups[purpose][indices]]

    def node_masks(self, purpose, start, duration):
        purpose = base_activity_purpose(purpose)
        key = (purpose, None if start is None else float(start), float(duration))
        if key not in self.cache:
            opened = self.open_groups(purpose, start, duration).astype(np.float32)
            self.cache[key] = [
                matrix @ opened > 0 for matrix in self.membership[purpose]
            ]
            if len(self.cache) > 4:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def candidates(self, level, ids, purpose, start, duration):
        purpose = base_activity_purpose(purpose)
        positions = np.asarray([self.positions[level][cell] for cell in ids], np.int64)
        opened = self.open_groups(purpose, start, duration).astype(np.float32)
        return self.membership[purpose][level][positions] @ opened > 0


def schema_fingerprint():
    """Invalidate stages when imported preparation, model or policy helpers change."""
    files = sorted(Path(__file__).parent.glob("*.py")) + [Path(opening_hours.__file__)]
    return hashlib.sha256(
        b"".join(path.name.encode() + path.read_bytes() for path in files)
    ).hexdigest()


def synchronize_hard_masks(wrapper):
    """Propagate restrictions through all heads and their opening-hour support."""
    import torch

    short_positions = {cell: i for i, cell in enumerate(wrapper.s.all_h3)}
    for purpose in wrapper._purpose_categories:
        base = base_activity_purpose(purpose)
        allowed = np.asarray(wrapper.s.mask[base], bool).copy()
        for root, attrs in wrapper.m.level1_candidate_attributes_by_level0.items():
            root_index = wrapper.c.all_h3.index(root)
            root_allowed = bool(wrapper.c.mask[base][root_index])
            for j, middle in enumerate(attrs["children"]):
                key = (root, middle)
                children = wrapper.d.level2_candidate_attributes_by_level1[key][
                    "children"
                ]
                indices = np.asarray(
                    [short_positions[cell] for cell in children], np.int64
                )
                allowed[indices] &= np.asarray(wrapper.d.mask[key][base], bool)[
                    : len(children)
                ]
                allowed[indices] &= root_allowed and bool(wrapper.m.mask[root][base][j])
        wrapper.s.mask[base] = torch.as_tensor(allowed)
        for key, attrs in wrapper.d.level2_candidate_attributes_by_level1.items():
            indices = np.asarray(
                [short_positions[cell] for cell in attrs["children"]], np.int64
            )
            wrapper.d.mask[key][base] = np.pad(
                allowed[indices], (0, len(attrs["x"]) - len(indices))
            )
        for root, attrs in wrapper.m.level1_candidate_attributes_by_level0.items():
            mask = [
                np.any(wrapper.d.mask[(root, middle)][base])
                for middle in attrs["children"]
            ]
            wrapper.m.mask[root][base] = np.pad(mask, (0, len(attrs["x"]) - len(mask)))
        wrapper.c.mask[base] = torch.as_tensor(
            [np.any(wrapper.m.mask[root][base]) for root in wrapper.c.all_h3]
        )
        # Every diary alias must see the same base-purpose arrays.
        for head in [
            wrapper.c.mask,
            wrapper.s.mask,
            *wrapper.m.mask.values(),
            *wrapper.d.mask.values(),
        ]:
            for alias in list(head):
                if base_activity_purpose(alias) == base:
                    head[alias] = head[base]
        policy = wrapper.opening_policy
        # Removing fine nodes also removes their schedules from ancestor eligibility.
        leaf_allowed = np.asarray(
            [allowed[short_positions[cell]] for cell in policy.ids[2]]
        )
        fine = policy.membership[base][2].multiply(leaf_allowed[:, None]).tocsr()
        policy.membership[base][2] = fine
        for level in [0, 1]:
            ancestors = np.asarray(
                [
                    policy.positions[level]["/".join(cell.split("/")[: level + 1])]
                    for cell in policy.ids[2]
                ],
                np.int64,
            )
            incidence = csr_matrix(
                (np.ones(len(ancestors), bool), (ancestors, np.arange(len(ancestors)))),
                shape=(len(policy.ids[level]), len(ancestors)),
                dtype=bool,
            )
            policy.membership[base][level] = (incidence @ fine).astype(bool)
    wrapper.opening_policy.cache.clear()
    wrapper.short_destination_support_masks = wrapper.s.mask
