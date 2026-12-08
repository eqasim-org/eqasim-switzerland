import joblib
import numpy as np
from .location_helpers import _prepare_destination_level2_index, _reverse_tree
import torch
import logging
from sklearn.neighbors import KDTree
from .feature_encoding import (CANDIDATE_FEATURES, STATIC_CANDIDATE_FEATURES, DYNAMIC_CANDIDATE_FEATURES, N_PERSON_STATIC,
                               transform_candidate_static_matrix, transform_candidate_dynamic_matrix, transform_person_static_vector, 
                               transform_person_dynamic_vector, transform_person_trip_vector)

from .choice_model import NeuralChoiceModel, predict_choice_proba
from .hierarchical_utils import build_dynamic_vector, ORIGIN_PURPOSE_REMAP
from .tools import (base_activity_purpose, destination_support_masks, require_purpose_mask,
                    origin_candidate_indices, DistanceDestinationSampler, MOBILITY_FEATURES,
                    pt_destination_support, soft_pt_weights)

def _torch_load_checkpoint(path, map_location=None):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _to_float_array(values):
    return np.asarray(values, dtype=np.float64)


def _candidate_column_indices(candidate_cols):
    if list(candidate_cols) != CANDIDATE_FEATURES:
        raise ValueError("Retrain secondary_nn models: the candidate feature schema has changed")
    static_indices = [candidate_cols.index(name) for name in STATIC_CANDIDATE_FEATURES]
    dynamic_indices = [candidate_cols.index(name) for name in DYNAMIC_CANDIDATE_FEATURES]
    return static_indices, dynamic_indices


def _freeze_candidate_attr_map(attr_map, max_candidates=None, candidate_static_scaler=None):
    """Freeze and optionally pad all per-key attribute arrays to max_candidates.

    Padding with zeros ensures every key's arrays have the same length, which
    gives the model fixed-shape tensors on every call — preventing torch.compile
    from recompiling on each new candidate-set size.  Padded positions carry
    value 0 for every attribute, so amenity masks (e.g. num_statent > 0) are
    automatically False for those slots.  The 'children' list is never padded;
    it always reflects the true candidate H3 IDs.
    """
    frozen = {}
    for key, attrs in attr_map.items():
        x = _to_float_array(attrs["x"])
        y = _to_float_array(attrs["y"])
        # Build static feature matrix in STATIC_CANDIDATE_FEATURES order (scaled block first, passthrough block after).
        # If attrs is already frozen (loaded from a checkpoint) it already has a "static_features" matrix; reuse it
        # directly to avoid a KeyError on the individual per-feature keys that are no longer stored.
        if "static_features" in attrs:
            static_features = np.asarray(attrs["static_features"], dtype=np.float64)
        else:
            static_features = np.column_stack([
                _to_float_array(attrs[name]) for name in STATIC_CANDIDATE_FEATURES
            ]).astype(np.float64)  # [N, 17]

        # Pad to max_candidates so every call produces the same tensor shape — prevents
        # torch.compile from recompiling on each new candidate-set size.  Padded rows
        # carry zeros, so amenity masks (num_statent > 0, etc.) are False for them.
        n_children = len(attrs["children"])  # true (unpadded) candidate count
        pad = max(0, (max_candidates - len(x))) if max_candidates is not None else 0
        if pad > 0:
            z1d = np.zeros(pad, dtype=np.float64)
            x = np.concatenate([x, z1d])
            y = np.concatenate([y, z1d])
            static_features = np.vstack([static_features, np.zeros((pad, static_features.shape[1]), dtype=np.float64)])

        _ss = transform_candidate_static_matrix(static_features, candidate_static_scaler).astype(np.float32) if candidate_static_scaler is not None else static_features.astype(np.float32)
        frozen[key] = {
            "children": list(attrs["children"]),
            "n_children": n_children,
            "x": x,
            "y": y,
            # Unscaled matrix kept so the torch tensor can always be rebuilt (e.g. after
            # loading a checkpoint without a GPU) via transform_candidate_static_matrix.
            "static_features": static_features,
            "scaled_static_features_torch": torch.tensor(_ss, dtype=torch.float32).unsqueeze(0),
            **({"policy_cell_radii": np.asarray(attrs["policy_cell_radii"])} if "policy_cell_radii" in attrs else {}),
            **({"policy_bounds": np.asarray(attrs["policy_bounds"])} if "policy_bounds" in attrs else {}),
        }
    return frozen


class RegionalChoiceWrapper:
    def __init__(self, model, person_static_scaler, person_dynamic_scaler, candidate_static_scaler, candidate_dynamic_scaler, 
                 person_trip_cols, candidate_cols, all_h3, centroid_x, centroid_y, static_candidate_features, purpose_categories):
        self.model = model
        self.person_static_scaler    = person_static_scaler
        self.person_dynamic_scaler   = person_dynamic_scaler
        self.candidate_static_scaler  = candidate_static_scaler
        self.candidate_dynamic_scaler = candidate_dynamic_scaler
        self.person_trip_cols = list(person_trip_cols)
        self.candidate_cols = list(candidate_cols)
        self.all_h3 = list(all_h3)
        self.centroid_x = np.asarray(centroid_x, dtype=np.float64)
        self.centroid_y = np.asarray(centroid_y, dtype=np.float64)
        self.static_candidate_features = np.asarray(static_candidate_features, dtype=np.float32)
        # Pre-scale static features once at init — avoids per-trip scaler.transform() calls.
        scaled_static_candidate_features = transform_candidate_static_matrix(self.static_candidate_features, self.candidate_static_scaler).astype(np.float32)
        self.scaled_static_features_torch = torch.tensor(scaled_static_candidate_features, dtype=torch.float32).unsqueeze(0)  # [1, N, 13]
        self.static_feature_indices, self.dynamic_feature_indices = _candidate_column_indices(self.candidate_cols)
        assert self.static_candidate_features.ndim == 2, "coarse static_candidate_features must be 2D"
        assert self.static_candidate_features.shape[1] == len(self.static_feature_indices), (
            f"coarse static_candidate_features width mismatch: expected {len(self.static_feature_indices)} got {self.static_candidate_features.shape[1]}"
        )
        self.purpose_categories = [str(p) for p in purpose_categories]
        self.mask = self.build_mask()

    def save(self, path):
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "model_config": self.model.architecture_config(),
                "person_static_scaler":    self.person_static_scaler,
                "person_dynamic_scaler":   self.person_dynamic_scaler,
                "candidate_static_scaler":  self.candidate_static_scaler,
                "candidate_dynamic_scaler": self.candidate_dynamic_scaler,
                "person_trip_cols": self.person_trip_cols,
                "candidate_cols": self.candidate_cols,
                "all_h3": self.all_h3,
                "centroid_x": self.centroid_x,
                "centroid_y": self.centroid_y,
                "static_candidate_features": self.static_candidate_features,
                "purpose_categories": self.purpose_categories,
            },
            path,
        )

    @classmethod
    def load(cls, path, map_location=None):
        state = _torch_load_checkpoint(path, map_location=map_location)
        cfg = state["model_config"]
        model = NeuralChoiceModel(
            person_input_dim=cfg["person_input_dim"],
            candidate_input_dim=cfg["candidate_input_dim"],
            person_hidden_dim=cfg["person_hidden_dim"],
            hidden_dim=cfg["hidden_dim"],
            dropout_rate=cfg["dropout_rate"],
            osm_feature_indices=cfg.get("osm_feature_indices"),
            osm_hidden_dim=cfg.get("osm_hidden_dim",8),
            osm_embedding_dim=cfg.get("osm_embedding_dim",4),
        )
        model.load_state_dict(state["model_state"])
        model.eval()
        return cls(
            model=model,
            person_static_scaler=state["person_static_scaler"],
            person_dynamic_scaler=state["person_dynamic_scaler"],
            candidate_static_scaler=state["candidate_static_scaler"],
            candidate_dynamic_scaler=state["candidate_dynamic_scaler"],
            person_trip_cols=state["person_trip_cols"],
            candidate_cols=state["candidate_cols"],
            all_h3=state["all_h3"],
            centroid_x=state["centroid_x"],
            centroid_y=state["centroid_y"],
            static_candidate_features=state["static_candidate_features"],
            purpose_categories=state["purpose_categories"],
        )

    def predict_from_inputs(self, person_matrix, candidate_static, candidate_dynamic, candidate_mask=None, rng=None, return_probabilities=False, internal_mask=False, purpose=None, candidate_weights=None):
        if internal_mask:
            cand_mask = require_purpose_mask(self.mask, purpose)
        else:
            cand_mask = candidate_mask
        p_static  = person_matrix[:, :N_PERSON_STATIC]
        p_dynamic = person_matrix[:, N_PERSON_STATIC:]
        probs = predict_choice_proba(self.model, p_static, p_dynamic, candidate_static, candidate_dynamic, cand_mask, candidate_weights=candidate_weights)
        probs = probs.cpu().numpy()
        chooser = np.random.choice if rng is None else rng.choice
        indices = np.array([chooser(probs.shape[1], p=probs[i]) for i in range(probs.shape[0])], dtype=np.int64)
        if return_probabilities:
            return indices, probs
        return indices

    def _build_candidate_dynamic(self, home_x, home_y, work_x, work_y, origin_x, origin_y, has_work):
        return build_dynamic_vector(hx=home_x, hy=home_y, wx=work_x, wy=work_y, ox=origin_x, oy=origin_y, centroid_x=self.centroid_x, centroid_y=self.centroid_y, has_work=has_work)

    def predict_level0(self, home_x, home_y, work_x, work_y, origin_x, origin_y, age, sex, employed, car_availability, income_class,
                       daily_longest_distance_from_home, daily_crowfly_total, daily_longest_distance_from_work,
                       crowfly_consumed_before_trip, trip_position_class, departure_time_normalized, target_distance, activity_chain_vector, purpose, origin_purpose,
                       candidate_mask=None, rng=None, chain_state_vector=None, mobility_vector=None, activity_duration_h=0.):
        safe_daily_longest = float(daily_longest_distance_from_home) if np.isfinite(daily_longest_distance_from_home) and float(daily_longest_distance_from_home) >= 0.0 else 0.0
        safe_daily_total = float(daily_crowfly_total) if np.isfinite(daily_crowfly_total) and float(daily_crowfly_total) >= 0.0 else 0.0
        safe_daily_longest_work = float(daily_longest_distance_from_work) if np.isfinite(daily_longest_distance_from_work) and float(daily_longest_distance_from_work) >= 0.0 else 0.0
        safe_consumed = float(crowfly_consumed_before_trip) if np.isfinite(crowfly_consumed_before_trip) and float(crowfly_consumed_before_trip) >= 0.0 else 0.0
        safe_trip_position = float(trip_position_class) if np.isfinite(trip_position_class) else 2.0
        safe_departure_time = float(departure_time_normalized) if np.isfinite(departure_time_normalized) else 0.5
        safe_target_distance = float(target_distance) if np.isfinite(target_distance) and float(target_distance) >= 0.0 else 0.0

        purpose_idx = self.purpose_categories.index(str(purpose)) if str(purpose) in self.purpose_categories else 0
        purpose_hot = np.eye(len(self.purpose_categories), dtype=np.float32)[purpose_idx]
        remapped_origin = ORIGIN_PURPOSE_REMAP.get(str(origin_purpose), str(origin_purpose))
        origin_purpose_idx = self.purpose_categories.index(remapped_origin) if remapped_origin in self.purpose_categories else -1
        origin_purpose_hot = np.eye(len(self.purpose_categories), dtype=np.float32)[origin_purpose_idx] if origin_purpose_idx >= 0 else np.zeros(len(self.purpose_categories), dtype=np.float32)
        person = transform_person_trip_vector(age=age, income_class=income_class, daily_longest=safe_daily_longest, daily_total=safe_daily_total,
            daily_longest_work=safe_daily_longest_work, activity_chain_vector=activity_chain_vector,
            sex=sex, employed=employed, car_availability=car_availability,
            consumed_before=safe_consumed, trip_position=safe_trip_position, departure_time=safe_departure_time, activity_duration_h=activity_duration_h, target_distance=safe_target_distance,
            purpose_hot=purpose_hot, origin_purpose_hot=origin_purpose_hot,
            static_scaler=self.person_static_scaler, dynamic_scaler=self.person_dynamic_scaler,
            chain_state_vector=chain_state_vector, mobility_vector=mobility_vector, origin_x=origin_x, origin_y=origin_y)
        has_work = np.isfinite(work_x) and np.isfinite(work_y)
        candidate_dynamic        = self._build_candidate_dynamic(home_x, home_y, work_x, work_y, origin_x, origin_y, has_work)
        candidate_dynamic_scaled = transform_candidate_dynamic_matrix(candidate_dynamic, self.candidate_dynamic_scaler)[None, :, :]
        candidate_static_scaled  = self.scaled_static_features_torch
        indices = self.predict_from_inputs(person, candidate_static_scaled, candidate_dynamic_scaled, candidate_mask=candidate_mask, rng=rng, return_probabilities=False)
        return self.all_h3[int(indices[0])]

    def build_mask(self):
        static_pos = {name: idx for idx, name in enumerate(STATIC_CANDIDATE_FEATURES)}
        masks = dict()
        masks["statent"]   = torch.tensor(self.static_candidate_features[:, static_pos["num_statent"]] > 0.0, dtype=torch.bool)
        masks["shop"]      = torch.tensor(self.static_candidate_features[:, static_pos["shop"]]        > 0.0, dtype=torch.bool)
        masks["leisure"]   = torch.tensor(self.static_candidate_features[:, static_pos["leisure"]]     > 0.0, dtype=torch.bool)
        masks["education"] = torch.tensor(self.static_candidate_features[:, static_pos["education"]]   > 0.0, dtype=torch.bool)
        return masks


class DistrictChoiceWrapper:
    logger: logging.Logger = logging.getLogger("synpp: HierarchicalLocationChoiceModel")

    def __init__(self, model, person_static_scaler, person_dynamic_scaler, candidate_static_scaler, candidate_dynamic_scaler, person_trip_cols, candidate_cols, 
                 children_by_level0, level1_candidate_attributes_by_level0, purpose_categories, ragged=False):
        self.model = model
        self.person_static_scaler    = person_static_scaler
        self.person_dynamic_scaler   = person_dynamic_scaler
        self.candidate_static_scaler  = candidate_static_scaler
        self.candidate_dynamic_scaler = candidate_dynamic_scaler
        self.person_trip_cols = list(person_trip_cols)
        self.candidate_cols = list(candidate_cols)
        self.static_feature_indices, self.dynamic_feature_indices = _candidate_column_indices(self.candidate_cols)
        self.children_by_level0 = children_by_level0
        # Compute the maximum number of level-1 children across all level-0 hexagons
        # BEFORE freezing so that every key's arrays are padded to the same length.
        # Fixed tensor shapes prevent torch.compile from recompiling on each new
        # candidate-set size.  Padded rows carry zeros, so amenity masks block them.
        _max_cand_m = max((len(a.get("children", [])) for a in level1_candidate_attributes_by_level0.values()), default=0)
        self.max_candidates = _max_cand_m
        self.level1_candidate_attributes_by_level0 = _freeze_candidate_attr_map(level1_candidate_attributes_by_level0, max_candidates=None if ragged else _max_cand_m, candidate_static_scaler=candidate_static_scaler)
        for level0_h3, attrs in self.level1_candidate_attributes_by_level0.items():
            static_features = attrs["static_features"]
            assert static_features.ndim == 2 and static_features.shape[1] == len(STATIC_CANDIDATE_FEATURES), (
                f"Invalid medium static_features format for level0_h3 '{level0_h3}'"
            )
            assert np.issubdtype(static_features.dtype, np.floating), (
                f"Invalid medium static_features dtype for level0_h3 '{level0_h3}'"
            )
        self.purpose_categories = [str(p) for p in purpose_categories]
        self.mask = self.build_mask()

    def save(self, path):
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "model_config": self.model.architecture_config(),
                "person_static_scaler":    self.person_static_scaler,
                "person_dynamic_scaler":   self.person_dynamic_scaler,
                "candidate_static_scaler":  self.candidate_static_scaler,
                "candidate_dynamic_scaler": self.candidate_dynamic_scaler,
                "person_trip_cols": self.person_trip_cols,
                "candidate_cols": self.candidate_cols,
                "children_by_level0": self.children_by_level0,
                "level1_candidate_attributes_by_level0": self.level1_candidate_attributes_by_level0,
                "purpose_categories": self.purpose_categories,
            },
            path,
        )

    @classmethod
    def load(cls, path, map_location=None):
        state = _torch_load_checkpoint(path, map_location=map_location)
        cfg = state["model_config"]
        model = NeuralChoiceModel(
            person_input_dim=cfg["person_input_dim"],
            candidate_input_dim=cfg["candidate_input_dim"],
            person_hidden_dim=cfg["person_hidden_dim"],
            hidden_dim=cfg["hidden_dim"],
            dropout_rate=cfg["dropout_rate"],
            osm_feature_indices=cfg.get("osm_feature_indices"),
            osm_hidden_dim=cfg.get("osm_hidden_dim",8),
            osm_embedding_dim=cfg.get("osm_embedding_dim",4),
        )
        model.load_state_dict(state["model_state"])
        model.eval()
        return cls(
            model=model,
            person_static_scaler=state["person_static_scaler"],
            person_dynamic_scaler=state["person_dynamic_scaler"],
            candidate_static_scaler=state["candidate_static_scaler"],
            candidate_dynamic_scaler=state["candidate_dynamic_scaler"],
            person_trip_cols=state["person_trip_cols"],
            candidate_cols=state["candidate_cols"],
            children_by_level0=state["children_by_level0"],
            level1_candidate_attributes_by_level0=state["level1_candidate_attributes_by_level0"],
            purpose_categories=state["purpose_categories"],
        )

    def predict_from_inputs(self, person_matrix, candidate_static, candidate_dynamic, valid_mask=None, rng=None, return_probabilities=False,
                            internal_mask=False, purpose=None, level0_h3=None, candidate_weights=None):
        if internal_mask:
            if level0_h3 is None:
                raise ValueError("level0_h3 must be provided when using internal_mask")
            cand_mask = require_purpose_mask(self.mask[level0_h3], purpose)
        else:
            cand_mask = valid_mask
        p_static  = person_matrix[:, :N_PERSON_STATIC]
        p_dynamic = person_matrix[:, N_PERSON_STATIC:]
        probs = predict_choice_proba(self.model, p_static, p_dynamic, candidate_static, candidate_dynamic, cand_mask, candidate_weights=candidate_weights)
        probs = probs.cpu().numpy()
        chooser = np.random.choice if rng is None else rng.choice
        indices = np.array([chooser(probs.shape[1], p=probs[i]) for i in range(probs.shape[0])], dtype=np.int64)
        if return_probabilities:
            return indices, probs
        return indices

    def _build_candidate_dynamic(self, attrs, home_x, home_y, work_x, work_y, origin_x, origin_y, has_work):
        return build_dynamic_vector(hx=home_x, hy=home_y, wx=work_x, wy=work_y, ox=origin_x, oy=origin_y,
                                    centroid_x=attrs["x"], centroid_y=attrs["y"], has_work=has_work)

    def build_mask(self):
        _si = {name: i for i, name in enumerate(STATIC_CANDIDATE_FEATURES)}
        masks = dict()
        for level0_h3, attrs in self.level1_candidate_attributes_by_level0.items():
            sf = attrs["static_features"]
            masks[level0_h3] = {
                "statent":             sf[:, _si["num_statent"]] > 0.0,
                "shop":                sf[:, _si["shop"]]        > 0.0,
                "leisure":             sf[:, _si["leisure"]]     > 0.0,
                "education":           sf[:, _si["education"]]   > 0.0,
            }
        return masks


class LocalChoiceWrapper:
    def __init__(self, model, person_static_scaler, person_dynamic_scaler, candidate_static_scaler, candidate_dynamic_scaler, person_trip_cols, candidate_cols, children_by_level1, level2_candidate_attributes_by_level1, purpose_categories, ragged=False):
        self.model = model
        self.person_static_scaler    = person_static_scaler
        self.person_dynamic_scaler   = person_dynamic_scaler
        self.candidate_static_scaler  = candidate_static_scaler
        self.candidate_dynamic_scaler = candidate_dynamic_scaler
        self.person_trip_cols = list(person_trip_cols)
        self.candidate_cols = list(candidate_cols)
        self.static_feature_indices, self.dynamic_feature_indices = _candidate_column_indices(self.candidate_cols)
        self.children_by_level1 = children_by_level1
        # Same fixed-shape padding strategy as the medium wrapper.
        _max_cand_d = max((len(a.get("children", [])) for a in level2_candidate_attributes_by_level1.values()), default=0)
        self.max_candidates = _max_cand_d
        self.level2_candidate_attributes_by_level1 = _freeze_candidate_attr_map(level2_candidate_attributes_by_level1, max_candidates=None if ragged else _max_cand_d, candidate_static_scaler=candidate_static_scaler)
        for key, attrs in self.level2_candidate_attributes_by_level1.items():
            static_features = attrs["static_features"]
            assert static_features.ndim == 2 and static_features.shape[1] == len(STATIC_CANDIDATE_FEATURES), (
                f"Invalid detailed static_features format for key {key}"
            )
            assert np.issubdtype(static_features.dtype, np.floating), (
                f"Invalid detailed static_features dtype for key {key}"
            )
        self.purpose_categories = [str(p) for p in purpose_categories]
        self.mask = self.build_mask()

    def save(self, path):
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "model_config": self.model.architecture_config(),
                "person_static_scaler":    self.person_static_scaler,
                "person_dynamic_scaler":   self.person_dynamic_scaler,
                "candidate_static_scaler":  self.candidate_static_scaler,
                "candidate_dynamic_scaler": self.candidate_dynamic_scaler,
                "person_trip_cols": self.person_trip_cols,
                "candidate_cols": self.candidate_cols,
                "children_by_level1": self.children_by_level1,
                "level2_candidate_attributes_by_level1": self.level2_candidate_attributes_by_level1,
                "purpose_categories": self.purpose_categories,
            },
            path,
        )

    @classmethod
    def load(cls, path, map_location=None):
        state = _torch_load_checkpoint(path, map_location=map_location)
        cfg = state["model_config"]
        model = NeuralChoiceModel(
            person_input_dim=cfg["person_input_dim"],
            candidate_input_dim=cfg["candidate_input_dim"],
            person_hidden_dim=cfg["person_hidden_dim"],
            hidden_dim=cfg["hidden_dim"],
            dropout_rate=cfg["dropout_rate"],
            osm_feature_indices=cfg.get("osm_feature_indices"),
            osm_hidden_dim=cfg.get("osm_hidden_dim",8),
            osm_embedding_dim=cfg.get("osm_embedding_dim",4),
        )
        model.load_state_dict(state["model_state"])
        model.eval()
        return cls(
            model=model,
            person_static_scaler=state["person_static_scaler"],
            person_dynamic_scaler=state["person_dynamic_scaler"],
            candidate_static_scaler=state["candidate_static_scaler"],
            candidate_dynamic_scaler=state["candidate_dynamic_scaler"],
            person_trip_cols=state["person_trip_cols"],
            candidate_cols=state["candidate_cols"],
            children_by_level1=state["children_by_level1"],
            level2_candidate_attributes_by_level1=state["level2_candidate_attributes_by_level1"],
            purpose_categories=state["purpose_categories"],
        )

    def predict_from_inputs(self, person_matrix, candidate_static, candidate_dynamic, valid_mask=None, rng=None, return_probabilities=False,
                            internal_mask=False, purpose=None, level0_h3=None, level1_h3=None, candidate_weights=None):
        if internal_mask:
            if level0_h3 is None or level1_h3 is None:
                raise ValueError("level0_h3 and level1_h3 must be provided when using internal_mask")
            key = (level0_h3, level1_h3)
            cand_mask = require_purpose_mask(self.mask[key], purpose)
        else:
            cand_mask = valid_mask
        p_static  = person_matrix[:, :N_PERSON_STATIC]
        p_dynamic = person_matrix[:, N_PERSON_STATIC:]
        probs = predict_choice_proba(self.model, p_static, p_dynamic, candidate_static, candidate_dynamic, cand_mask, candidate_weights=candidate_weights)
        probs = probs.cpu().numpy()
        chooser = np.random.choice if rng is None else rng.choice
        indices = np.array([chooser(probs.shape[1], p=probs[i]) for i in range(probs.shape[0])], dtype=np.int64)
        if return_probabilities:
            return indices, probs
        return indices

    def _build_candidate_dynamic(self, attrs, home_x, home_y, work_x, work_y, origin_x, origin_y, has_work):
        return build_dynamic_vector(hx=home_x, hy=home_y, wx=work_x, wy=work_y, ox=origin_x, oy=origin_y,
                                    centroid_x=attrs["x"], centroid_y=attrs["y"], has_work=has_work)

    def predict_level2(self, level0_h3, level1_h3, home_x, home_y, work_x, work_y, origin_x, origin_y, age, daily_longest_distance_from_home, daily_crowfly_total, daily_longest_distance_from_work, crowfly_consumed_before_trip, trip_position_class, departure_time_normalized, target_distance, activity_chain_vector, sex, employed, car_availability, income_class, purpose, origin_purpose, max_utility=False, rng=None, **kwargs):
        key = (level0_h3, level1_h3)
        attrs = self.level2_candidate_attributes_by_level1.get(key)
        if attrs is None:
            raise KeyError(f"Unknown key {key} in detailed model candidates")

        children = attrs["children"]
        n_children = len(children)
        if n_children == 0:
            raise RuntimeError(f"No level2 candidates available for key {key}")

        safe_daily_longest = float(daily_longest_distance_from_home) if np.isfinite(daily_longest_distance_from_home) and float(daily_longest_distance_from_home) >= 0.0 else 0.0
        safe_daily_total = float(daily_crowfly_total) if np.isfinite(daily_crowfly_total) and float(daily_crowfly_total) >= 0.0 else 0.0
        safe_daily_longest_work = float(daily_longest_distance_from_work) if np.isfinite(daily_longest_distance_from_work) and float(daily_longest_distance_from_work) >= 0.0 else 0.0
        safe_consumed = float(crowfly_consumed_before_trip) if np.isfinite(crowfly_consumed_before_trip) and float(crowfly_consumed_before_trip) >= 0.0 else 0.0
        safe_trip_position = float(trip_position_class) if np.isfinite(trip_position_class) else 2.0
        safe_departure_time = float(departure_time_normalized) if np.isfinite(departure_time_normalized) else 0.5
        safe_target_distance = float(target_distance) if np.isfinite(target_distance) and float(target_distance) >= 0.0 else 0.0

        purpose_idx = self.purpose_categories.index(str(purpose)) if str(purpose) in self.purpose_categories else 0
        purpose_hot = np.eye(len(self.purpose_categories), dtype=np.float32)[purpose_idx]
        remapped_origin = ORIGIN_PURPOSE_REMAP.get(str(origin_purpose), str(origin_purpose))
        origin_purpose_idx = self.purpose_categories.index(remapped_origin) if remapped_origin in self.purpose_categories else -1
        origin_purpose_hot = np.eye(len(self.purpose_categories), dtype=np.float32)[origin_purpose_idx] if origin_purpose_idx >= 0 else np.zeros(len(self.purpose_categories), dtype=np.float32)
        person = transform_person_trip_vector(age=age, income_class=income_class, daily_longest=safe_daily_longest, daily_total=safe_daily_total,
            daily_longest_work=safe_daily_longest_work, activity_chain_vector=activity_chain_vector,
            sex=sex, employed=employed, car_availability=car_availability,
            consumed_before=safe_consumed, trip_position=safe_trip_position, departure_time=safe_departure_time, activity_duration_h=kwargs.get("activity_duration_h", 0.), target_distance=safe_target_distance,
            purpose_hot=purpose_hot, origin_purpose_hot=origin_purpose_hot,
            static_scaler=self.person_static_scaler, dynamic_scaler=self.person_dynamic_scaler,
            chain_state_vector=kwargs.get("chain_state_vector"), mobility_vector=kwargs.get("mobility_vector"), origin_x=origin_x, origin_y=origin_y)
        has_work = np.isfinite(work_x) and np.isfinite(work_y)
        candidate_dynamic        = self._build_candidate_dynamic(attrs, home_x, home_y, work_x, work_y, origin_x, origin_y, has_work)
        candidate_dynamic_scaled = transform_candidate_dynamic_matrix(candidate_dynamic, self.candidate_dynamic_scaler)[None, :, :]
        candidate_static_scaled  = attrs["scaled_static_features_torch"]

        _, probs = self.predict_from_inputs(person, candidate_static_scaled, candidate_dynamic_scaled, rng=rng, return_probabilities=True)
        probs = probs[0, :n_children]
        company_mask = attrs["static_features"][:n_children, STATIC_CANDIDATE_FEATURES.index("num_statent")] > 0.0
        if not np.any(company_mask):
            raise RuntimeError(f"No level2 candidates with num_statent > 0 for key {key}")

        probs = probs * company_mask.astype(np.float64)
        prob_sum = float(probs.sum())
        if prob_sum <= 0.0:
            raise RuntimeError(f"No valid probability mass on non-empty level2 candidates for key {key}")
        probs = probs / prob_sum

        chosen_idx = int(np.random.choice(n_children, p=probs)) if rng is None else int(rng.choice(n_children, p=probs))
        return {"level2_h3": children[chosen_idx], "choice_index": chosen_idx, "candidates": children, "probabilities": probs}

    def build_mask(self):
        _si = {name: i for i, name in enumerate(STATIC_CANDIDATE_FEATURES)}
        masks = dict()
        for key, attrs in self.level2_candidate_attributes_by_level1.items():
            sf = attrs["static_features"]
            masks[key] = {
                "statent":             sf[:, _si["num_statent"]] > 0.0,
                "shop":                sf[:, _si["shop"]]        > 0.0,
                "leisure":             sf[:, _si["leisure"]]     > 0.0,
                "education":           sf[:, _si["education"]]   > 0.0,
            }
        return masks


class ShortRangeChoiceWrapper:
    def __init__(self, model, person_static_scaler, person_dynamic_scaler, candidate_static_scaler, candidate_dynamic_scaler,
                 person_trip_cols, candidate_cols, all_h3, centroid_x, centroid_y, static_candidate_features, purpose_categories):
        self.model = model
        self.person_static_scaler = person_static_scaler
        self.person_dynamic_scaler = person_dynamic_scaler
        self.candidate_static_scaler = candidate_static_scaler
        self.candidate_dynamic_scaler = candidate_dynamic_scaler
        self.person_trip_cols = list(person_trip_cols)
        self.candidate_cols = list(candidate_cols)
        self.static_feature_indices, self.dynamic_feature_indices = _candidate_column_indices(self.candidate_cols)
        self.all_h3 = list(all_h3)
        self.centroid_x = np.asarray(centroid_x, dtype=np.float64)
        self.centroid_y = np.asarray(centroid_y, dtype=np.float64)
        self.static_candidate_features = np.asarray(static_candidate_features, dtype=np.float32)
        assert self.static_candidate_features.ndim == 2, "short static_candidate_features must be 2D"
        assert self.static_candidate_features.shape[1] == len(STATIC_CANDIDATE_FEATURES), (
            "short static_candidate_features width mismatch with STATIC_CANDIDATE_FEATURES"
        )
        if self.candidate_static_scaler is not None:
            scaled_static = transform_candidate_static_matrix(self.static_candidate_features, self.candidate_static_scaler).astype(np.float32)
        else:
            scaled_static = self.static_candidate_features.astype(np.float32)
        self.scaled_static_features_torch = torch.tensor(scaled_static, dtype=torch.float32).unsqueeze(0)
        self.purpose_categories = [str(p) for p in purpose_categories]
        self.mask = self.build_mask()

        if len(self.all_h3) > 0:
            self._kdtree = KDTree(np.column_stack([self.centroid_x, self.centroid_y]), leaf_size=32)
        else:
            self._kdtree = None

    def save(self, path):
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "model_config": self.model.architecture_config(),
                "person_static_scaler": self.person_static_scaler,
                "person_dynamic_scaler": self.person_dynamic_scaler,
                "candidate_static_scaler": self.candidate_static_scaler,
                "candidate_dynamic_scaler": self.candidate_dynamic_scaler,
                "person_trip_cols": self.person_trip_cols,
                "candidate_cols": self.candidate_cols,
                "all_h3": self.all_h3,
                "centroid_x": self.centroid_x,
                "centroid_y": self.centroid_y,
                "static_candidate_features": self.static_candidate_features,
                "purpose_categories": self.purpose_categories,
            },
            path,
        )

    @classmethod
    def load(cls, path, map_location=None):
        state = _torch_load_checkpoint(path, map_location=map_location)
        cfg = state["model_config"]
        model = NeuralChoiceModel(
            person_input_dim=cfg["person_input_dim"],
            candidate_input_dim=cfg["candidate_input_dim"],
            person_hidden_dim=cfg["person_hidden_dim"],
            hidden_dim=cfg["hidden_dim"],
            dropout_rate=cfg["dropout_rate"],
            osm_feature_indices=cfg.get("osm_feature_indices"),
            osm_hidden_dim=cfg.get("osm_hidden_dim",8),
            osm_embedding_dim=cfg.get("osm_embedding_dim",4),
        )
        model.load_state_dict(state["model_state"])
        model.eval()
        return cls(
            model=model,
            person_static_scaler=state["person_static_scaler"],
            person_dynamic_scaler=state["person_dynamic_scaler"],
            candidate_static_scaler=state["candidate_static_scaler"],
            candidate_dynamic_scaler=state["candidate_dynamic_scaler"],
            person_trip_cols=state["person_trip_cols"],
            candidate_cols=state["candidate_cols"],
            all_h3=state["all_h3"],
            centroid_x=state["centroid_x"],
            centroid_y=state["centroid_y"],
            static_candidate_features=state["static_candidate_features"],
            purpose_categories=state["purpose_categories"],
        )

    def build_mask(self):
        static_pos = {name: idx for idx, name in enumerate(STATIC_CANDIDATE_FEATURES)}
        masks = dict()
        masks["statent"] = torch.tensor(self.static_candidate_features[:, static_pos["num_statent"]] > 0.0, dtype=torch.bool)
        masks["shop"] = torch.tensor(self.static_candidate_features[:, static_pos["shop"]] > 0.0, dtype=torch.bool)
        masks["leisure"] = torch.tensor(self.static_candidate_features[:, static_pos["leisure"]] > 0.0, dtype=torch.bool)
        masks["education"] = torch.tensor(self.static_candidate_features[:, static_pos["education"]] > 0.0, dtype=torch.bool)
        return masks

    def predict_from_inputs(self, person_matrix, candidate_static, candidate_dynamic, candidate_mask=None, rng=None, return_probabilities=False, candidate_weights=None):
        p_static = person_matrix[:, :N_PERSON_STATIC]
        p_dynamic = person_matrix[:, N_PERSON_STATIC:]
        probs = predict_choice_proba(self.model, p_static, p_dynamic, candidate_static, candidate_dynamic, candidate_mask, candidate_weights=candidate_weights)
        probs = probs.cpu().numpy()
        chooser = np.random.choice if rng is None else rng.choice
        indices = np.array([chooser(probs.shape[1], p=probs[i]) for i in range(probs.shape[0])], dtype=np.int64)
        if return_probabilities:
            return indices, probs
        return indices

    def _query_candidate_indices(self, origin_x, origin_y, radius_m, min_candidates, pad_to_min=True,
                                 expand_step_m=None, support_mask=None):
        if self._kdtree is None:
            raise ValueError("No H3 cells are available for short-range prediction")
        support = self.mask["statent"] if support_mask is None else support_mask
        if isinstance(support, torch.Tensor):
            support = support.detach().cpu().numpy()
        return origin_candidate_indices(
            self._kdtree, origin_x, origin_y, support, radius_m=radius_m,
            min_candidates=min_candidates, expand_step_m=expand_step_m, pad_to_min=pad_to_min)

    def _build_candidate_dynamic(self, home_x, home_y, work_x, work_y, origin_x, origin_y, has_work, candidate_indices):
        cx = self.centroid_x[candidate_indices]
        cy = self.centroid_y[candidate_indices]
        return build_dynamic_vector(hx=home_x, hy=home_y, wx=work_x, wy=work_y, ox=origin_x, oy=origin_y, centroid_x=cx, centroid_y=cy, has_work=has_work)

    def predict_level2_short(self, person_matrix, home_x, home_y, work_x, work_y, origin_x, origin_y, has_work,
                             purpose, target_distance=None, radius_m=200.0, expand_step_m=200.0,
                             min_candidates=12, rng=None, purpose_supported_mask=None, return_distribution=False, candidate_weights=None, strict_radius=False):
        if len(self.all_h3) == 0:
            raise RuntimeError("No level2 candidates are available in short-range wrapper")

        safe_origin_x = float(origin_x) if np.isfinite(origin_x) else float(home_x)
        safe_origin_y = float(origin_y) if np.isfinite(origin_y) else float(home_y)        

        start_radius_m = max(0.0, float(radius_m))
        step_radius_m = max(1.0, float(expand_step_m))
        support_mask_full = purpose_supported_mask if purpose_supported_mask is not None else self.mask["statent"]
        candidate_indices = self._query_candidate_indices(
            safe_origin_x,
            safe_origin_y,
            radius_m=start_radius_m,
            min_candidates=min_candidates,
            pad_to_min=not strict_radius,
            expand_step_m=None if strict_radius else step_radius_m,
            support_mask=support_mask_full,
        )

        if candidate_indices.size == 0 and return_distribution:
            return [], np.empty(0)
        if candidate_indices.size == 0:
            raise RuntimeError("Short-range wrapper returned an empty candidate set")

        index_tensor = torch.as_tensor(candidate_indices, dtype=torch.long)
        local_weights = (None if candidate_weights is None else
                         torch.as_tensor(candidate_weights(candidate_indices)) if callable(candidate_weights) else
                         torch.as_tensor(candidate_weights).index_select(0, index_tensor))
        if local_weights is not None and not torch.any(local_weights > 0):
            if return_distribution:
                return [], np.empty(0)
            raise RuntimeError('No eligible open short-range candidates')
        candidate_static_scaled = self.scaled_static_features_torch.index_select(1, index_tensor.to(self.scaled_static_features_torch.device))

        candidate_dynamic = self._build_candidate_dynamic(
            home_x=home_x,
            home_y=home_y,
            work_x=work_x,
            work_y=work_y,
            origin_x=safe_origin_x,
            origin_y=safe_origin_y,
            has_work=has_work,
            candidate_indices=candidate_indices,
        )
        if not hasattr(self, "_detour_factor") or self._current_origin_detour_index is None:
            raise RuntimeError("Short-range detour-factor cache has not been initialized")
        detour_factors = self._detour_factor.get_detour_factor_by_index(
            self._current_origin_detour_index,
            self._detour_candidate_indices[candidate_indices],
        )
        candidate_dynamic = np.column_stack([candidate_dynamic, detour_factors]).astype(np.float32)
        if self.candidate_dynamic_scaler is not None:
            candidate_dynamic_scaled = transform_candidate_dynamic_matrix(candidate_dynamic, self.candidate_dynamic_scaler)[None, :, :]
        else:
            candidate_dynamic_scaled = candidate_dynamic.astype(np.float32)[None, :, :]

        purpose_key = str(purpose)
        candidate_mask = require_purpose_mask(self.mask, purpose_key).index_select(0, index_tensor)

        if return_distribution:
            probabilities = predict_choice_proba(
                self.model, person_matrix[:, :N_PERSON_STATIC], person_matrix[:, N_PERSON_STATIC:],
                candidate_static_scaled, candidate_dynamic_scaled, candidate_mask, candidate_weights=local_weights).cpu().numpy()[0]
            return [self.all_h3[i] for i in candidate_indices], probabilities

        idx = self.predict_from_inputs(
            person_matrix,
            candidate_static_scaled,
            candidate_dynamic_scaled,
            candidate_mask=candidate_mask,
            rng=rng,
            return_probabilities=False,
            candidate_weights=local_weights,
        )

        safe_idx = min(int(idx[0]), int(candidate_indices.size) - 1)
        chosen_global_idx = int(candidate_indices[safe_idx])
        return self.all_h3[chosen_global_idx]




class HierarchicalLocationChoiceModel:
    logger: logging.Logger = logging.getLogger("synpp: HierarchicalLocationChoiceModel")

    def __init__(self, coarse_wrapper:RegionalChoiceWrapper, medium_wrapper:DistrictChoiceWrapper,
                 detailed_wrapper:LocalChoiceWrapper, short_wrapper:ShortRangeChoiceWrapper=None, optimize=True):
        self.wrappers = dict(coarse=coarse_wrapper, medium=medium_wrapper, detailed=detailed_wrapper)
        if short_wrapper is not None:
            self.wrappers["short"] = short_wrapper
        self.use_target_distance = "target_distance" in self.c.person_trip_cols
        self.no_distance_routing = "hierarchy"
        self.hierarchy_short_threshold_m = 1600.0
        self.short_trip_classifier = None
        self.short_trip_threshold_m = 1500.0
        self.short_query_radius_m = 200.0
        self.short_min_candidates = 6
        self.accessibility_weight = 1.0
        self._apply_pt_weights = False
        self.short_sampling = "neural"
        self.short_distance_sigma_fraction = 0.1
        self.short_distance_sigma_min_m = 25.0
        self.same_person_scaler = self.check_if_similar_person_scalers()
        self.build_internal_state()
        assert self.same_person_scaler, ("Person scalers differ across model levels; this may lead to inconsistent predictions if the same person features are used at multiple levels. "+
                                         "Please verify that the scalers are intended to be different, in that case, you need to modify the predict method.")
        self._assert_wrapper_compatibility()
        if optimize:
            self.log("Optimizing location choice model wrappers with torch.compile (if available)")
            self.optimize_wrapper()            

    #################### Static and class methods for loading/optimizing ####################
    def build_internal_state(self):
        self._optimized = False
        self._last_person_id = None
        self._last_person_static = None  # cached scaled static vector per person_id
        self.destination_index = None
        self.destination_fallback = None
        self.destination_index_xy = None    # {purpose: {level2_h3: np.ndarray [N,2]}} — company (x,y) per L2 pool
        self.destination_fallback_xy = None  # {purpose: {level1_h3: np.ndarray [N,2]}} — company (x,y) per L1 fallback pool
        self.level2_to_level1 = None
        self.l1_siblings = None  # {level1_h3: [sibling_level1_h3s]} — built once, used for O(1) fallback widening
        self.short_destination_support_masks = None
        self._short_distance_samplers = {}
        self._short_distance_pt_weights = {}
        self._pt_soft_weights = {}
        self.detour_factor = None
        self._current_origin_detour_index = None
        self._coarse_detour_indices = None
        self._short_detour_indices = None
        self._purpose_categories = [str(p) for p in self.c.purpose_categories]
        self._purpose_identity = np.eye(len(self._purpose_categories), dtype=np.float32)
        self._purpose_index = {p: i for i, p in enumerate(self._purpose_categories)}

    @classmethod
    def load(cls, coarse_path:str, medium_path:str, detailed_path:str, short_path:str=None, map_location=None, optimize=True, short_trip_classifier_path=None):
        cls.log("Loading models")
        coarse_wrapper = RegionalChoiceWrapper.load(coarse_path, map_location=map_location)
        medium_wrapper = DistrictChoiceWrapper.load(medium_path, map_location=map_location)
        detailed_wrapper = LocalChoiceWrapper.load(detailed_path, map_location=map_location)
        short_wrapper = None
        if short_path is not None:
            short_wrapper = ShortRangeChoiceWrapper.load(short_path, map_location=map_location)
        obj = cls(
            coarse_wrapper=coarse_wrapper,
            medium_wrapper=medium_wrapper,
            detailed_wrapper=detailed_wrapper,
            short_wrapper=short_wrapper,
            optimize=optimize,
        )
        if short_trip_classifier_path is not None:
            obj.short_trip_classifier = joblib.load(short_trip_classifier_path)
            obj.no_distance_routing = "learned_selector"
        return obj

    @classmethod
    def build(cls, context, map_location=None, optimize=True, load_selector=True, accessibility_weight=1.0):
        use_target_distance = bool(context.config("secondary_nn_use_target_distance"))
        from synpp.pipeline import PipelineError
        try:
            joint = bool(context.config("secondary_nn_joint_training"))
        except PipelineError:
            # Historical selector stages do not request the joint checkpoint option.
            joint = False
        if joint:
            payload = _torch_load_checkpoint(context.stage("synthesis.population.spatial.secondary_nn.joint_model"), map_location=map_location)
            if payload.get('format') != 'secondary_joint_v1':
                raise ValueError('Unknown joint secondary checkpoint format')
            heads = payload['wrappers']
            obj = cls(heads['regional'], heads['subregional'], heads['local'], heads['short'], optimize=False)
            obj.local_inner_m = payload['local_inner_m']
            obj.local_outer_m = payload['local_outer_m']
            obj.joint_training = True
            obj.opening_policy = payload['opening_policy']
            obj.local_query_radius_m = payload['query_radius_m']
            obj.distance_prior = payload.get('distance_prior')
            routing = 'hierarchy'
        else:
            regional_model_path, _, _ = context.stage("synthesis.population.spatial.secondary_nn.regional_model")
            subregional_model_path = context.stage("synthesis.population.spatial.secondary_nn.subregional_model")[0]
            local_model_path = context.stage("synthesis.population.spatial.secondary_nn.local_model")[0]
            short_model_path = context.stage("synthesis.population.spatial.secondary_nn.short_range_model")[0]
            use_target_distance = bool(context.config("secondary_nn_use_target_distance"))
            routing = context.config("secondary_nn_no_distance_routing") or "hierarchy"
            if routing not in ("hierarchy", "learned_selector"):
                raise ValueError("Distance-free routing must be hierarchy or learned_selector")
            classifier_path = None
            if not use_target_distance and load_selector and routing == "learned_selector":
                classifier_path = context.stage("synthesis.population.spatial.secondary_nn.short_trip_classifier")[0]

            obj = cls.load(
                coarse_path=regional_model_path,
                medium_path=subregional_model_path,
                detailed_path=local_model_path,
                short_path=short_model_path,
                map_location=map_location,
                optimize=optimize,
                short_trip_classifier_path=classifier_path,
            )
        try:
            obj.short_trip_threshold_m = float(context.config("secondary_nn_short_trip_threshold_m"))
            obj.short_query_radius_m = float(context.config("secondary_nn_short_query_radius_m"))
            obj.short_min_candidates = int(context.config("secondary_nn_short_min_candidates"))
        except Exception:
            # Keep safe defaults when config keys are not declared by caller.
            pass
        if ("target_distance" in obj.c.person_trip_cols) != bool(context.config("secondary_nn_use_target_distance")):
            raise ValueError("Retrain secondary_nn models for the configured target-distance option")
        if "remaining_distance_budget_m" not in obj.c.person_trip_cols:
            raise ValueError("Retrain all secondary_nn experts with remaining-chain features")
        if not use_target_distance and load_selector and routing == "learned_selector" and not hasattr(obj.short_trip_classifier, "feature_scaler"):
            raise ValueError("Retrain the distance-free selector as a cross-fitted probabilistic mixture")
        obj.no_distance_routing = routing
        threshold = context.config("secondary_nn_hierarchy_short_threshold_m") if routing == "hierarchy" and load_selector else None
        obj.hierarchy_short_threshold_m = 1600. if threshold is None else float(threshold)
        if not np.isfinite(obj.hierarchy_short_threshold_m) or obj.hierarchy_short_threshold_m <= 0:
            raise ValueError("Hierarchy short threshold must be finite and positive")
        obj.accessibility_weight = float(accessibility_weight)
        if not np.isfinite(obj.accessibility_weight) or not 0 < obj.accessibility_weight <= 1:
            raise ValueError("Accessibility weight must lie in (0, 1]")
        from .tools import AccessibilityLookup
        obj.origin_accessibility = AccessibilityLookup(context.stage("data.spatial.ovgk"))
        obj.build_candidates_and_trees(context)
        if use_target_distance:
            # Missing controls identify legacy completed runs, which used neural leaf selection.
            obj.short_sampling = context.config("secondary_nn_short_sampling") or "neural"
            if obj.short_sampling not in ("distance", "neural"):
                raise ValueError("secondary_nn_short_sampling must be distance or neural")
            fraction = context.config("secondary_nn_short_distance_sigma_fraction")
            floor = context.config("secondary_nn_short_distance_sigma_min_m")
            obj.short_distance_sigma_fraction = 0.1 if fraction is None else float(fraction)
            obj.short_distance_sigma_min_m = 25.0 if floor is None else float(floor)
            if (not np.isfinite([obj.short_distance_sigma_fraction, obj.short_distance_sigma_min_m]).all()
                    or min(obj.short_distance_sigma_fraction, obj.short_distance_sigma_min_m) <= 0):
                raise ValueError("Short-range distance kernel widths must be finite and positive")
        try:
            requested_device = context.config('secondary_nn_inference_device') or 'cpu'
        except PipelineError:
            requested_device = 'cpu'
        obj.to_device(requested_device)
        return obj

    def to_device(self, requested='auto'):
        from .joint_runtime import select_device
        device = select_device(requested)
        for wrapper in self.wrappers.values():
            wrapper.model.to(device)
            wrapper.model._device = device
            wrapper.model.eval()
            if hasattr(wrapper,'scaled_static_features_torch'):
                wrapper.scaled_static_features_torch = wrapper.scaled_static_features_torch.to(device)
            for name in ['level1_candidate_attributes_by_level0','level2_candidate_attributes_by_level1']:
                for attributes in getattr(wrapper,name,{}).values():
                    attributes['scaled_static_features_torch'] = attributes['scaled_static_features_torch'].to(device)
        self.log('Inference device: '+str(device))
        return self

    def build_candidates_and_trees(self, context):
        h3_data, h3_geo, h3_tree = context.stage("synthesis.population.spatial.secondary_nn.h3")
        self._validate_coordinate_tree(h3_tree)
        (self.destination_index, self.destination_fallback, self.car_available_probabilities,
            self.no_car_available_probabilities, self.destination_index_xy,
            self.destination_fallback_xy) = _prepare_destination_level2_index(context, h3_data, h3_geo,
                no_pt_weight=self.accessibility_weight if self.accessibility_weight < 1 else .01)
        self.level2_to_level1 = {leaf: middle for branches in h3_tree.values() for middle, leaves in branches.items() for leaf in leaves}
        self.l1_siblings = _reverse_tree(h3_tree)  # {level1: [sibling_level1s]} — built once for O(1) fallback widening
        # Cache enclosing boxes once; inference needs only a few scalar operations per level.
        self._routing_bounds = ({str(cell): bounds for cells in h3_geo.values()
                                 for cell, bounds in zip(cells.h3_index, cells.geometry.bounds.to_numpy())}
                                if not self.use_target_distance and self.no_distance_routing == "hierarchy" else {})
        self._build_destination_support_masks(h3_tree)
        if self.accessibility_weight < 1 or getattr(self, "joint_training", False):
            self._build_pt_soft_weights(h3_tree, h3_data, context.stage("synthesis.population.destinations"))
        self._build_detour_factor_cache(
            context.stage("synthesis.population.spatial.secondary.detour_factors.factors")
        )

    def _validate_coordinate_tree(self, tree):
        """Reject stale checkpoints before prediction can mix incompatible branches."""
        expected_middle = {root: set(branches) for root, branches in tree.items()}
        expected_leaves = {(root, middle): set(leaves)
                           for root, branches in tree.items() for middle, leaves in branches.items()}
        actual_middle = {root: set(attrs["children"])
                         for root, attrs in self.m.level1_candidate_attributes_by_level0.items()}
        actual_leaves = {key: set(attrs["children"])
                         for key, attrs in self.d.level2_candidate_attributes_by_level1.items()}
        if (set(self.c.all_h3) != set(tree) or actual_middle != expected_middle
                or actual_leaves != expected_leaves):
            raise ValueError("Retrain secondary_nn models for the current coordinate-based destination tree")
        if self.s is not None and set(self.s.all_h3) != set().union(*expected_leaves.values()):
            raise ValueError("Retrain the short-range model for the current coordinate-based destination tree")

    def _build_detour_factor_cache(self, detour_factor):
        """Snap all fixed candidate centroids once for fast prediction lookups."""
        self.detour_factor = detour_factor
        self._coarse_detour_indices = detour_factor.get_cell_indices(
            self.c.centroid_x, self.c.centroid_y
        )
        for attrs in self.m.level1_candidate_attributes_by_level0.values():
            attrs["detour_cell_indices"] = detour_factor.get_cell_indices(attrs["x"], attrs["y"])
        for attrs in self.d.level2_candidate_attributes_by_level1.values():
            attrs["detour_cell_indices"] = detour_factor.get_cell_indices(attrs["x"], attrs["y"])
        if self.s is not None:
            self._short_detour_indices = detour_factor.get_cell_indices(
                self.s.centroid_x, self.s.centroid_y
            )
            self.s._detour_factor = detour_factor
            self.s._detour_candidate_indices = self._short_detour_indices
            self.s._current_origin_detour_index = None

    def _add_cached_detour_feature(self, candidate_dynamic, destination_indices, n_children=None):
        if self.detour_factor is None or self._current_origin_detour_index is None:
            raise RuntimeError("Detour-factor cache has not been initialized")
        factors = self.detour_factor.get_detour_factor_by_index(
            self._current_origin_detour_index, destination_indices
        )
        if n_children is not None and int(n_children) < len(factors):
            factors = factors.copy()
            factors[int(n_children):] = 0.0
        return np.column_stack([candidate_dynamic, factors]).astype(np.float32)

    def _build_destination_support_masks(self, tree):
        """Propagate actual facility eligibility from leaves to every ancestor."""
        purposes = self._purpose_categories
        leaf_pools = self.destination_index
        middle_pools = {}
        root_pools = {}
        for purpose in purposes:
            base = base_activity_purpose(purpose)
            eligible = leaf_pools[base]
            middle_pools[base] = {
                middle: any(bool(eligible.get(leaf)) for leaf in leaves)
                for branches in tree.values() for middle, leaves in branches.items()
            }
            root_pools[base] = {
                root: any(middle_pools[base][middle] for middle in branches)
                for root, branches in tree.items()
            }

        # Padded alternatives stay false; a selected parent always has a valid child.
        coarse = destination_support_masks(self.c.all_h3, root_pools, purposes)
        self.c.mask = {key: torch.as_tensor(value) for key, value in coarse.items()}
        self.m.mask = {
            root: destination_support_masks(
                attrs["children"] + [None] * (len(attrs["x"]) - len(attrs["children"])),
                middle_pools, purposes)
            for root, attrs in self.m.level1_candidate_attributes_by_level0.items()
        }
        self.d.mask = {
            key: destination_support_masks(
                attrs["children"] + [None] * (len(attrs["x"]) - len(attrs["children"])),
                leaf_pools, purposes)
            for key, attrs in self.d.level2_candidate_attributes_by_level1.items()
        }
        self.short_destination_support_masks = None
        if self.s is not None:
            masks = destination_support_masks(self.s.all_h3, leaf_pools, purposes)
            self.s.mask = {key: torch.as_tensor(value) for key, value in masks.items()}
            self.short_destination_support_masks = self.s.mask

    def _build_pt_soft_weights(self, tree, h3_data, destinations):
        roots, middle, leaves = pt_destination_support(h3_data, destinations, tree, self._purpose_categories)
        from .tools import encode_ovgk
        quality = encode_ovgk(destinations.ovgk)
        scores = self.accessibility_weight+(1-self.accessibility_weight)*(np.exp(-.65*quality)-np.exp(-.65*4))/(1-np.exp(-.65*4))
        self._pt_facility_weights = dict(zip(destinations.destination_id, scores))
        self._pt_accessible_ids = set(destinations.loc[destinations.ovgk.isin(["A", "B", "C", "D"]), "destination_id"])
        weight = self.accessibility_weight
        self._pt_soft_weights = dict(
            coarse=soft_pt_weights(self.c.all_h3, roots, self._purpose_categories, weight),
            medium={root: soft_pt_weights(
                attrs["children"] + [None] * (len(attrs["x"]) - len(attrs["children"])),
                middle, self._purpose_categories, weight)
                for root, attrs in self.m.level1_candidate_attributes_by_level0.items()},
            detailed={key: soft_pt_weights(
                attrs["children"] + [None] * (len(attrs["x"]) - len(attrs["children"])),
                leaves, self._purpose_categories, weight)
                for key, attrs in self.d.level2_candidate_attributes_by_level1.items()},
            short=soft_pt_weights(self.s.all_h3, leaves, self._purpose_categories, weight))

    def _with_origin_accessibility(self, state, origin_x, origin_y):
        if state is None or "origin_ovgk" not in self.c.person_trip_cols:
            return state
        from .chain_state import CHAIN_STATE_FEATURES
        result = np.asarray(state, dtype=np.float32).copy()
        result[CHAIN_STATE_FEATURES.index("origin_ovgk")] = self.origin_accessibility.at(origin_x, origin_y)
        return result

    def _set_accessibility_person(self, car_available, mobility_vector):
        policy = getattr(self, "accessibility_weight", 1.) < 1
        licence = (mobility_vector is not None and
                   np.asarray(mobility_vector).reshape(-1)[MOBILITY_FEATURES.index("driving_license")] > .5)
        self._current_can_drive = bool(car_available) and (bool(licence) if policy else True)
        subscription = mobility_vector is not None and np.asarray(mobility_vector).reshape(-1)[0] < .5
        self._pt_strength = .15 if self._current_can_drive else (1.25 if subscription else 1.)
        self._apply_pt_weights = policy

    def _pt_weights(self, level, purpose, key=None, candidate_indices=None):
        if not getattr(self, "_apply_pt_weights", False) and not getattr(self, "joint_training", False):
            return None
        weights = self._pt_soft_weights[level]
        result = require_purpose_mask(weights if key is None else weights[key], purpose)
        if candidate_indices is not None:
            result = result[candidate_indices]
        result = result**getattr(self, "_pt_strength", 1.)
        if getattr(self, 'joint_training', False):
            if level == 'coarse':
                ids, index = self.c.all_h3, 0
                x, y, radii = self.c.centroid_x, self.c.centroid_y, self.c.policy_cell_radii
            elif level == 'short':
                ids, index = (self.s.all_h3 if candidate_indices is None else
                    [self.s.all_h3[i] for i in candidate_indices]), 2
                selected = slice(None) if candidate_indices is None else candidate_indices
                x, y, radii = self.s.centroid_x[selected], self.s.centroid_y[selected], self.s.policy_cell_radii[selected]
            else:
                attrs = self.m.level1_candidate_attributes_by_level0[key] if level == 'medium' else self.d.level2_candidate_attributes_by_level1[key]
                ids, index = attrs['children'], 1 if level == 'medium' else 2
                x, y, radii = attrs['x'][:len(ids)], attrs['y'][:len(ids)], attrs['policy_cell_radii']
            mask = self.opening_policy.candidates(index,ids,purpose,self._activity_start_time,self._activity_duration_seconds)
            result = result*np.pad(mask,(0,len(result)-len(mask)))
            from .joint_geometry import soft_chain_weights
            hx,hy,wx,wy,ox,oy = self._joint_locations
            chain = soft_chain_weights(np.hypot(x-hx,y-hy),np.hypot(x-wx,y-wy),np.hypot(x-ox,y-oy),
                self._joint_chain_state,radii)
            result *= np.pad(chain,(0,len(result)-len(chain)),constant_values=1.)
            if level != 'short' and self.use_target_distance and getattr(self,'distance_prior',None) is not None:
                from .joint_distance import cell_log_distance_prior
                bounds = self.c.policy_bounds if level == 'coarse' else attrs['policy_bounds']
                distance_weight = np.exp(cell_log_distance_prior(bounds,ox,oy,self._joint_target_distance,self.distance_prior))
                result *= np.pad(distance_weight,(0,len(result)-len(distance_weight)),constant_values=1.)
        return result

    @classmethod
    def log(cls, message, level=logging.INFO):
        cls.logger.log(level, "\t\t" + message)

    def optimize_wrapper(self, enable_compile=True, compile_mode="max-autotune"):
        if getattr(self, "joint_training", False):
            enable_compile = False
        for key in self.wrappers:
            key_enable_compile = bool(enable_compile)
            # Short-range candidate-set size is intentionally variable, which can trigger
            # repeated graph recompiles/autotune when compiled; keep it eager by default.
            if key == "short":
                key_enable_compile = False
            self.wrappers[key] = self._optimize_wrapper(self.wrappers[key], enable_compile=key_enable_compile, compile_mode=compile_mode)
        self._optimized = True

    def _optimize_wrapper(self, wrapper, enable_compile=True, compile_mode="max-autotune"):
        wrapper.model = wrapper.model.float()
        wrapper.model.eval()

        if not enable_compile:
            return wrapper

        if not hasattr(torch, "compile"):
            self.log("torch.compile not available in this PyTorch build; continuing without compile", level=logging.WARNING)
            return wrapper

        try:
            wrapper.model = torch.compile(wrapper.model, mode=compile_mode)
        except Exception as e:
            self.log(f"torch.compile failed ({e}); continuing with eager model", level=logging.WARNING)

        return wrapper

    @property
    def m(self):
        return self.wrappers["medium"]
        
    @property
    def d(self):
        return self.wrappers["detailed"]

    @property
    def s(self):
        return self.wrappers.get("short")
        
    @property
    def c(self):
        return self.wrappers["coarse"]

    def _same_scaler(self, a, b):
        return (a.get_params() == b.get_params() and np.allclose(a.quantiles_, b.quantiles_) and np.allclose(a.references_, b.references_))

    def check_if_similar_person_scalers(self):
        checks = [
            self._same_scaler(self.c.person_static_scaler, self.m.person_static_scaler),
            self._same_scaler(self.c.person_static_scaler, self.d.person_static_scaler),
            self._same_scaler(self.c.person_dynamic_scaler, self.m.person_dynamic_scaler),
            self._same_scaler(self.c.person_dynamic_scaler, self.d.person_dynamic_scaler),
        ]
        if self.s is not None:
            checks.extend([
                self._same_scaler(self.c.person_static_scaler, self.s.person_static_scaler),
                self._same_scaler(self.c.person_dynamic_scaler, self.s.person_dynamic_scaler),
            ])
        return all(checks)

    def _assert_wrapper_compatibility(self):
        assert self.c.candidate_cols == self.m.candidate_cols == self.d.candidate_cols, (
            "Candidate feature columns differ across wrapper levels."
        )
        assert self.c.candidate_cols == list(CANDIDATE_FEATURES), (
            "Candidate feature columns do not match feature_encoding.CANDIDATE_FEATURES"
        )
        assert self.c.person_trip_cols == self.m.person_trip_cols == self.d.person_trip_cols, (
            "Person feature columns differ across wrapper levels."
        )
        assert self.c.purpose_categories == self.m.purpose_categories == self.d.purpose_categories, (
            "Purpose categories differ across wrapper levels."
        )
        assert int(self.c.model.person_input_dim) == int(self.m.model.person_input_dim) == int(self.d.model.person_input_dim), (
            "Person input dimensions differ across wrapper levels."
        )
        assert len(self.c.person_trip_cols) == int(self.c.model.person_input_dim), (
            "Person feature column count does not match model input dimension."
        )
        assert int(self.c.model.candidate_input_dim) == int(self.m.model.candidate_input_dim) == int(self.d.model.candidate_input_dim), (
            "Candidate input dimensions differ across wrapper levels."
        )
        assert int(self.c.model.candidate_input_dim) == len(CANDIDATE_FEATURES), (
            "Candidate input dimension does not match CANDIDATE_FEATURES."
        )
        if self.s is not None:
            assert self.s.candidate_cols == self.c.candidate_cols, (
                "Candidate feature columns differ between short and long wrappers."
            )
            assert self.s.person_trip_cols == self.c.person_trip_cols, (
                "Person feature columns differ between short and long wrappers."
            )
            assert self.s.purpose_categories == self.c.purpose_categories, (
                "Purpose categories differ between short and long wrappers."
            )
            assert int(self.s.model.person_input_dim) == int(self.c.model.person_input_dim), (
                "Person input dimensions differ between short and long wrappers."
            )
            assert int(self.s.model.candidate_input_dim) == int(self.c.model.candidate_input_dim), (
                "Candidate input dimensions differ between short and long wrappers."
            )

        # Coarse wrapper static candidate features should be persisted and aligned with candidate columns.
        assert getattr(self.c, "static_candidate_features", None) is not None, "Missing coarse static_candidate_features"
        assert self.c.static_candidate_features.ndim == 2, "coarse static_candidate_features must be a 2D matrix"
        assert self.c.static_candidate_features.shape[1] == len(STATIC_CANDIDATE_FEATURES), (
            "coarse static_candidate_features width mismatch with candidate columns"
        )

        # Medium wrapper pre-frozen attributes should include static features with coherent dimensions.
        for level0_h3, attrs in self.m.level1_candidate_attributes_by_level0.items():
            assert "static_features" in attrs and attrs["static_features"].ndim == 2, (
                f"Missing/invalid medium static_features for level0_h3 '{level0_h3}'"
            )
            assert attrs["static_features"].shape[1] == len(STATIC_CANDIDATE_FEATURES), (
                f"Medium static_features width mismatch for level0_h3 '{level0_h3}'"
            )

        for key, attrs in self.d.level2_candidate_attributes_by_level1.items():
            assert "static_features" in attrs and attrs["static_features"].ndim == 2, (
                f"Missing/invalid detailed static_features for key {key}"
            )
            assert attrs["static_features"].shape[1] == len(STATIC_CANDIDATE_FEATURES), (
                f"Detailed static_features width mismatch for key {key}"
            )
        if self.s is not None:
            assert self.s.static_candidate_features.ndim == 2, "short static_candidate_features must be a 2D matrix"
            assert self.s.static_candidate_features.shape[1] == len(STATIC_CANDIDATE_FEATURES), (
                "short static_candidate_features width mismatch with candidate columns"
            )

    def assert_ready_for_prediction(self):
        if not self.use_target_distance and self.s is None:
            raise RuntimeError("Distance-free routing requires the short-range expert")
        if not self.use_target_distance and self.no_distance_routing == "learned_selector" and self.short_trip_classifier is None:
            raise RuntimeError("The learned-selector policy requires its saved selector")
        assert self.destination_index is not None and self.destination_fallback is not None and self.l1_siblings is not None, (
            "Destination pools / sibling map are not initialized. Call build_candidates_and_trees(context) before predict()."
        )

    def _get_cached_person_static(self, person_id, age, income_class, daily_longest, daily_total, daily_longest_work, activity_chain_vector, sex, employed, car_availability, mobility_vector=None):
        if person_id != self._last_person_id:
            self._last_person_static = transform_person_static_vector(age, income_class, daily_longest, daily_total, daily_longest_work, activity_chain_vector, sex, employed, car_availability, self.c.person_static_scaler, mobility_vector=mobility_vector)
            self._last_person_id = person_id
        return self._last_person_static

    def _build_person_dynamic(self, consumed_before, trip_position, departure_time, activity_duration_h, target_distance, purpose, origin_purpose, chain_state_vector=None):
        purpose_key = str(purpose)
        purpose_idx = self._purpose_index.get(purpose_key, self._purpose_index.get("other", 0))
        purpose_hot = self._purpose_identity[purpose_idx]

        remapped_origin = ORIGIN_PURPOSE_REMAP.get(str(origin_purpose), str(origin_purpose))
        origin_idx = self._purpose_index.get(remapped_origin, -1)
        if origin_idx >= 0:
            origin_purpose_hot = self._purpose_identity[origin_idx]
        else:
            # Match training-time behavior for unknown origin purpose: all-zero one-hot.
            origin_purpose_hot = np.zeros(len(self._purpose_categories), dtype=np.float32)
        return transform_person_dynamic_vector(consumed_before, trip_position, departure_time, activity_duration_h, target_distance, purpose_hot, origin_purpose_hot, self.c.person_dynamic_scaler, chain_state_vector=chain_state_vector, origin_context=getattr(self, "_current_origin_context", None))

    def _predict_level0_from_person(self, person_matrix, home_x, home_y, work_x, work_y, origin_x, origin_y, has_work, rng, purpose):
        candidate_dynamic = self.c._build_candidate_dynamic(home_x, home_y, work_x, work_y, origin_x, origin_y, has_work)
        candidate_dynamic = self._add_cached_detour_feature(candidate_dynamic, self._coarse_detour_indices)
        candidate_dynamic_scaled = transform_candidate_dynamic_matrix(candidate_dynamic, self.c.candidate_dynamic_scaler)[None, :, :]
        candidate_static_scaled  = self.c.scaled_static_features_torch
        indices = self.c.predict_from_inputs(person_matrix, candidate_static_scaled, candidate_dynamic_scaled, rng=rng, return_probabilities=False, internal_mask=True, purpose=purpose, candidate_weights=self._pt_weights("coarse", purpose))
        return self.c.all_h3[indices[0]]

    def _predict_level1_from_person(self, person_matrix, level0_h3, home_x, home_y, work_x, work_y, origin_x, origin_y, has_work, purpose, rng):
        attrs = self.m.level1_candidate_attributes_by_level0.get(level0_h3)
        if attrs is None:
            raise KeyError(f"Unknown level0_h3 '{level0_h3}' in medium model candidates")
        children = attrs["children"]
        n_children = attrs["n_children"]
        if n_children == 0:
            raise RuntimeError(f"No level1 candidates available for level0_h3 '{level0_h3}'")
        candidate_dynamic = self.m._build_candidate_dynamic(attrs, home_x, home_y, work_x, work_y, origin_x, origin_y, has_work)
        candidate_dynamic = self._add_cached_detour_feature(candidate_dynamic, attrs["detour_cell_indices"], n_children)
        candidate_dynamic_scaled = transform_candidate_dynamic_matrix(candidate_dynamic, self.m.candidate_dynamic_scaler)[None, :, :]
        candidate_static_scaled  = attrs["scaled_static_features_torch"]
        idx = self.m.predict_from_inputs(person_matrix, candidate_static_scaled, candidate_dynamic_scaled, rng=rng, return_probabilities=False, internal_mask=True, purpose=purpose, level0_h3=level0_h3, candidate_weights=self._pt_weights("medium", purpose, level0_h3))
        safe_idx = min(int(idx[0]), n_children - 1)
        return children[safe_idx]

    def _predict_level2_from_person(self, person_matrix, level0_h3, level1_h3, home_x, home_y, work_x, work_y, origin_x, origin_y, has_work, purpose, rng):
        key = (level0_h3, level1_h3)
        attrs = self.d.level2_candidate_attributes_by_level1.get(key)
        if attrs is None:
            raise KeyError(f"Unknown key {key} in detailed model candidates")
        children = attrs["children"]
        n_children = attrs["n_children"]
        if n_children == 0:
            raise RuntimeError(f"No level2 candidates available for key {key}")
        candidate_dynamic = self.d._build_candidate_dynamic(attrs, home_x, home_y, work_x, work_y, origin_x, origin_y, has_work)
        candidate_dynamic = self._add_cached_detour_feature(candidate_dynamic, attrs["detour_cell_indices"], n_children)
        candidate_dynamic_scaled = transform_candidate_dynamic_matrix(candidate_dynamic, self.d.candidate_dynamic_scaler)[None, :, :]
        candidate_static_scaled  = attrs["scaled_static_features_torch"]
        idx = self.d.predict_from_inputs(person_matrix, candidate_static_scaled, candidate_dynamic_scaled, rng=rng, return_probabilities=False, internal_mask=True, purpose=purpose, level0_h3=level0_h3, level1_h3=level1_h3, candidate_weights=self._pt_weights("detailed", purpose, key))
        safe_idx = min(int(idx[0]), n_children - 1)
        return children[safe_idx]

    def _predict_short_level2_from_person(self, person_matrix, home_x, home_y, work_x, work_y, origin_x, origin_y, has_work, purpose, target_distance, rng):
        if self.s is None:
            raise RuntimeError("Short-range wrapper is not available")
        start_radius = float(self.short_trip_threshold_m) + float(self.short_query_radius_m)*1.5
        purpose_key = str(purpose)
        support_mask = None
        if self.short_destination_support_masks is not None:
            support_mask = self.short_destination_support_masks.get(purpose_key)
        return self.s.predict_level2_short(
            person_matrix=person_matrix,
            home_x=home_x,
            home_y=home_y,
            work_x=work_x,
            work_y=work_y,
            origin_x=origin_x,
            origin_y=origin_y,
            has_work=has_work,
            purpose=purpose,
            target_distance=target_distance,
            radius_m=start_radius,
            expand_step_m=self.short_query_radius_m,
            min_candidates=self.short_min_candidates,
            rng=rng,
            purpose_supported_mask=support_mask,
            candidate_weights=self._pt_weights("short", purpose),
        )

    def _select_short_model(self, *, target_distance, rng=None, **features):
        if self.use_target_distance:
            selected = self.s is not None and target_distance <= float(self.short_trip_threshold_m)
            self.last_short_probability = float(selected)
            return selected
        if self.short_trip_classifier is None or self.s is None:
            raise RuntimeError("Distance-free model selection requires the short-trip classifier and short-range model")
        if rng is None:
            raise ValueError("Probabilistic expert selection requires the configured random generator")
        probability = self.short_trip_classifier.predict_probability(**features)
        self.last_short_probability = probability
        return bool(rng.random() < probability)

    def sample_short_by_distance(self, purpose, origin_x, origin_y, target_distance, rng):
        """Match supplied distance before selecting a leaf, using actual eligible facilities."""
        base = base_activity_purpose(purpose)
        cells = self.s._query_candidate_indices(
            origin_x, origin_y, self.short_trip_threshold_m + self.short_query_radius_m * 1.5,
            self.short_min_candidates, expand_step_m=self.short_query_radius_m,
            support_mask=require_purpose_mask(self.short_destination_support_masks, purpose))
        if base not in self._short_distance_samplers:
            self._short_distance_samplers[base] = DistanceDestinationSampler(
                self.s.all_h3, self.destination_index[base], self.destination_index_xy[base])
        sampler = self._short_distance_samplers[base]
        facility_weights = None
        if getattr(self, "_apply_pt_weights", False):
            weight_key = (base, getattr(self, "_pt_strength", 1.))
            if weight_key not in self._short_distance_pt_weights:
                self._short_distance_pt_weights[weight_key] = np.asarray([
                    self._pt_facility_weights[facility[0]]**getattr(self, "_pt_strength", 1.)
                    for facility in sampler.facilities], dtype=np.float32)
            facility_weights = self._short_distance_pt_weights[weight_key]
        return self._short_distance_samplers[base].sample(
            cells, origin_x, origin_y, target_distance, rng,
            facility_weights=facility_weights,
            sigma_fraction=self.short_distance_sigma_fraction, sigma_min_m=min(self.short_distance_sigma_min_m, max(1., .1*target_distance)))

    ##################### Main prediction method that runs the full three-level prediction process #####################

    def predict(self, person_id, home_x, home_y, work_x, work_y, origin_x, origin_y, age, daily_longest_distance_from_home, daily_crowfly_total, daily_longest_distance_from_work,
            crowfly_consumed_before_trip, trip_position_class, departure_time_normalized, activity_duration_h, target_distance, activity_chain_vector, sex, employed, car_availability, income_class, purpose, origin_purpose,
                has_work, has_education, rng, mobility_vector=None, force_expert=None, chain_state_vector=None, activity_start_time=None):
        chain_state_vector = self._with_origin_accessibility(chain_state_vector, origin_x, origin_y)
        self._current_origin_context = (self.c.person_dynamic_scaler.origin_supply.at(origin_x, origin_y)
            if getattr(self.c.person_dynamic_scaler, 'origin_context_features', False) else None)
        self._set_accessibility_person(car_availability, mobility_vector)
        person_static  = self._get_cached_person_static(person_id, age, income_class, daily_longest_distance_from_home, daily_crowfly_total, daily_longest_distance_from_work, activity_chain_vector, sex, employed, car_availability, mobility_vector)
        person_dynamic = self._build_person_dynamic(crowfly_consumed_before_trip, trip_position_class, departure_time_normalized, activity_duration_h, target_distance, purpose, origin_purpose, chain_state_vector=chain_state_vector)
        person_matrix  = np.concatenate([person_static, person_dynamic], axis=1)
        self._activity_start_time = activity_start_time
        self._activity_duration_seconds = float(activity_duration_h)*3600.
        if getattr(self, 'joint_training', False):
            self._joint_chain_state = chain_state_vector
            self._joint_locations = (home_x,home_y,work_x,work_y,origin_x,origin_y)
            self._joint_target_distance = target_distance
            with torch.no_grad():
                embedding = self.c.model.person_tower(torch.as_tensor(person_matrix,dtype=torch.float32,device=self.c.model._device))
                self._joint_radial_coefficients = self.c.model.radial_head(embedding).detach().cpu().numpy()[0]

        self._current_origin_detour_index = int(
            self.detour_factor.get_cell_indices(origin_x, origin_y)[0]
        )
        if self.s is not None:
            self.s._current_origin_detour_index = self._current_origin_detour_index

        if getattr(self, 'joint_training', False) and force_expert is None:
            return self._predict_joint(person_matrix, home_x, home_y, work_x, work_y,
                origin_x, origin_y, has_work, purpose, rng, target_distance)

        if not self.use_target_distance and self.no_distance_routing == "hierarchy" and force_expert is None:
            return self._predict_hierarchy_with_short_refinement(person_matrix, home_x, home_y, work_x, work_y,
                origin_x, origin_y, has_work, purpose, rng)

        safe_target_distance = float(target_distance) if np.isfinite(target_distance) and float(target_distance) >= 0.0 else np.inf
        if force_expert not in (None, "short", "hierarchy"):
            raise ValueError("force_expert must be short or hierarchy")
        use_short = force_expert == "short" if force_expert is not None else self._select_short_model(
            target_distance=safe_target_distance, rng=rng, age=age, income_class=income_class,
            daily_longest=daily_longest_distance_from_home, daily_total=daily_crowfly_total,
            daily_longest_work=daily_longest_distance_from_work, activity_chain_vector=activity_chain_vector,
            sex=sex, employed=employed, car_availability=car_availability,
            consumed_before=crowfly_consumed_before_trip, trip_position=trip_position_class,
            departure_time=departure_time_normalized, activity_duration_h=activity_duration_h,
            purpose=purpose, origin_purpose=origin_purpose,
            mobility_vector=mobility_vector, origin_x=origin_x, origin_y=origin_y,
            home_x=home_x, home_y=home_y, work_x=work_x, work_y=work_y, has_work=has_work,
            chain_state_vector=chain_state_vector,
        )
        self.last_selected_expert = "short" if use_short else "hierarchy"
        if force_expert is not None:
            self.last_short_probability = float(use_short)

        # A supplied short-trip radius selects facilities directly, without a neural leaf bottleneck.

        if use_short and self.use_target_distance and self.short_sampling == "distance":
            return self.sample_short_by_distance(purpose, origin_x, origin_y, safe_target_distance, rng)

        if use_short:
            level2_h3 = self._predict_short_level2_from_person(
                person_matrix,
                home_x=home_x,
                home_y=home_y,
                work_x=work_x,
                work_y=work_y,
                origin_x=origin_x,
                origin_y=origin_y,
                has_work=has_work,
                purpose=purpose,
                target_distance=safe_target_distance,
                rng=rng,
            )
            level1_h3 = self.level2_to_level1[level2_h3]
        else:
            level0_h3 = self._predict_level0_from_person(person_matrix, home_x=home_x, home_y=home_y, work_x=work_x, work_y=work_y, origin_x=origin_x, origin_y=origin_y,
                                                         has_work=has_work, rng=rng, purpose=purpose)
            level1_h3 = self._predict_level1_from_person(person_matrix, level0_h3=level0_h3, home_x=home_x, home_y=home_y, work_x=work_x, work_y=work_y,
                                                         origin_x=origin_x, origin_y=origin_y, has_work=has_work, purpose=purpose, rng=rng)
            level2_h3 = self._predict_level2_from_person(person_matrix, level0_h3=level0_h3, level1_h3=level1_h3, home_x=home_x, home_y=home_y, work_x=work_x,
                                                         work_y=work_y, origin_x=origin_x, origin_y=origin_y, has_work=has_work, purpose=purpose, rng=rng)

        destination_id, geom = self.sample_company_in_l2(
            purpose, level1_h3, level2_h3, rng, self._current_can_drive, home_x, home_y,
            origin_x=origin_x, origin_y=origin_y, target_distance=target_distance if self.use_target_distance else None)
        return destination_id, geom

    def _predict_joint(self, person_matrix, home_x, home_y, work_x, work_y, origin_x, origin_y, has_work, purpose, rng, target_distance):
        from .joint_sampling import predict_joint
        geometry = dict(home_x=home_x,home_y=home_y,work_x=work_x,work_y=work_y,
                        origin_x=origin_x,origin_y=origin_y,has_work=has_work,purpose=purpose,rng=rng)
        return predict_joint(self,person_matrix,geometry,target_distance)

    def apply_hard_masks(self, masks):
        """AND external masks with catalogue support; never re-enable ineligible cells."""
        for level,restrictions in masks.items():
            if level not in self.wrappers:
                raise ValueError('Unknown destination head: '+str(level))
            wrapper = self.wrappers[level]
            def restrict(current, supplied):
                for purpose,mask in supplied.items():
                    base = base_activity_purpose(purpose)
                    if base not in current:
                        raise ValueError('Unknown hard-mask purpose: '+str(purpose))
                    value = torch.as_tensor(mask,dtype=torch.bool)
                    existing = torch.as_tensor(current[base],dtype=torch.bool)
                    if value.shape != existing.shape:
                        raise ValueError('Hard mask must align with this head choice set')
                    combined = existing & value
                    current[base] = combined
                    current[str(purpose)] = combined
            if level in ('coarse','short'):
                restrict(wrapper.mask,restrictions)
            else:
                for parent,supplied in restrictions.items():
                    restrict(wrapper.mask[parent],supplied)
        if self.s is not None:
            self.short_destination_support_masks = self.s.mask
        if getattr(self, 'joint_training', False):
            from .joint_policy import synchronize_hard_masks
            synchronize_hard_masks(self)

    def _cell_within_short_radius(self, cell, origin_x, origin_y):
        xmin, ymin, xmax, ymax = self._routing_bounds[cell]
        far_x = max(abs(xmin-origin_x), abs(xmax-origin_x))
        far_y = max(abs(ymin-origin_y), abs(ymax-origin_y))
        return np.hypot(far_x, far_y) <= self.hierarchy_short_threshold_m

    def _predict_hierarchy_with_short_refinement(self, person_matrix, home_x, home_y, work_x, work_y,
                                                 origin_x, origin_y, has_work, purpose, rng):
        # A coarse cell must fit entirely in the short catchment; boundary cells are refined.
        geometry = dict(home_x=home_x,home_y=home_y,work_x=work_x,work_y=work_y,
                        origin_x=origin_x,origin_y=origin_y,has_work=has_work,purpose=purpose,rng=rng)
        self.last_selected_expert, self.last_short_probability = "hierarchy", 0.
        self.last_routing_level = "hierarchy"
        root = self._predict_level0_from_person(person_matrix, **geometry)
        middle = leaf = None
        switch = self._cell_within_short_radius(root,origin_x,origin_y)
        level = "regional"
        if not switch:
            middle = self._predict_level1_from_person(person_matrix,level0_h3=root,**geometry)
            switch = self._cell_within_short_radius(middle,origin_x,origin_y)
            level = "subregional"
        if not switch:
            leaf = self._predict_level2_from_person(person_matrix,level0_h3=root,level1_h3=middle,**geometry)
            switch = self._cell_within_short_radius(leaf,origin_x,origin_y)
            level = "local"
        if not switch:
            candidate = self.sample_company_in_l2(purpose,middle,leaf,rng,self._current_can_drive,home_x,home_y,
                origin_x=origin_x,origin_y=origin_y,target_distance=None)
            switch = np.hypot(candidate[1].x-origin_x,candidate[1].y-origin_y) <= self.hierarchy_short_threshold_m
            level = "facility"
            if not switch:
                return candidate

        # Refine once around the original origin, keeping the overlapping short choice set.
        self.last_selected_expert, self.last_short_probability = "short", 1.
        self.last_routing_level = level
        leaf = self._predict_short_level2_from_person(person_matrix,target_distance=0.,**geometry)
        return self.sample_company_in_l2(purpose,self.level2_to_level1[leaf],leaf,rng,self._current_can_drive,
            home_x,home_y,origin_x=origin_x,origin_y=origin_y,target_distance=None)

    def expert_leaf_probabilities(self, observed_leaf, **inputs):
        """Exact probability mass at the observed coordinate leaf for both experts.

        Survey coordinates need not equal any company coordinate. Scoring their
        common finest H3 cell gives both experts the same observation space.
        """
        inputs = dict(inputs)
        inputs['chain_state_vector'] = self._with_origin_accessibility(
            inputs['chain_state_vector'], inputs['origin_x'], inputs['origin_y'])
        self._current_origin_context = (self.c.person_dynamic_scaler.origin_supply.at(inputs['origin_x'], inputs['origin_y'])
            if getattr(self.c.person_dynamic_scaler, 'origin_context_features', False) else None)
        self._set_accessibility_person(inputs['car_availability'], inputs['mobility_vector'])
        static = self._get_cached_person_static(
            inputs['person_id'], inputs['age'], inputs['income_class'],
            inputs['daily_longest_distance_from_home'], inputs['daily_crowfly_total'],
            inputs['daily_longest_distance_from_work'], inputs['activity_chain_vector'],
            inputs['sex'], inputs['employed'], inputs['car_availability'], inputs['mobility_vector'])
        dynamic = self._build_person_dynamic(
            inputs['crowfly_consumed_before_trip'], inputs['trip_position_class'],
            inputs['departure_time_normalized'], inputs['activity_duration_h'], 0.,
            inputs['purpose'], inputs['origin_purpose'], chain_state_vector=inputs['chain_state_vector'])
        person = np.concatenate([static, dynamic], axis=1)
        self._current_origin_detour_index = int(self.detour_factor.get_cell_indices(inputs['origin_x'], inputs['origin_y'])[0])
        self.s._current_origin_detour_index = self._current_origin_detour_index
        geometry = {key: inputs[key] for key in ('home_x', 'home_y', 'work_x', 'work_y', 'origin_x', 'origin_y', 'has_work')}
        purpose = inputs['purpose']
        leaves, masses = self.s.predict_level2_short(
            person, **geometry, purpose=purpose,
            radius_m=self.short_trip_threshold_m + self.short_query_radius_m * 1.5,
            expand_step_m=self.short_query_radius_m, min_candidates=self.short_min_candidates,
            purpose_supported_mask=self.short_destination_support_masks[purpose], return_distribution=True,
            candidate_weights=self._pt_weights("short", purpose))
        short = float(masses[leaves.index(observed_leaf)]) if observed_leaf in leaves else 0.
        parts = observed_leaf.split('/')
        root, middle = parts[0], '/'.join(parts[:2])
        probability = 1.
        for wrapper, key, chosen in [(self.c, None, root), (self.m, root, middle), (self.d, (root, middle), observed_leaf)]:
            if key is None:
                children = wrapper.all_h3
                attributes = None
                candidate_static = wrapper.scaled_static_features_torch
                distances = wrapper._build_candidate_dynamic(**geometry)
                detour_indices = self._coarse_detour_indices
                mask = require_purpose_mask(wrapper.mask, purpose)
            else:
                attribute_map = (wrapper.level1_candidate_attributes_by_level0 if wrapper is self.m
                                 else wrapper.level2_candidate_attributes_by_level1)
                attributes = attribute_map.get(key)
                if attributes is None or chosen not in attributes['children']:
                    return short, 0.
                children = attributes['children']
                candidate_static = attributes['scaled_static_features_torch']
                distances = wrapper._build_candidate_dynamic(attributes, **geometry)
                detour_indices = attributes['detour_cell_indices']
                mask = require_purpose_mask(wrapper.mask[key], purpose)
            if chosen not in children:
                return short, 0.
            distances = self._add_cached_detour_feature(distances, detour_indices,
                                                       None if attributes is None else attributes['n_children'])
            distances = transform_candidate_dynamic_matrix(distances, wrapper.candidate_dynamic_scaler)[None, :, :]
            masses = predict_choice_proba(wrapper.model, person[:, :N_PERSON_STATIC], person[:, N_PERSON_STATIC:],
                                         candidate_static, distances, mask,
                                         candidate_weights=self._pt_weights(
                                             "coarse" if key is None else "medium" if wrapper is self.m else "detailed",
                                             purpose, key)).cpu().numpy()[0]
            factor = float(masses[children.index(chosen)])
            if factor == 0:
                return short, 0.
            probability *= factor
        return short, probability

    @staticmethod
    def _reweight_by_distance(base_prob, xy, origin_x, origin_y, target_distance,
                              sigma_fraction=0.25, sigma_min=50.0):
        """Return a probability vector re-weighted by a Gaussian centred on target_distance.

        For each candidate company at (xy[:,0], xy[:,1]), the Euclidean distance from
        (origin_x, origin_y) is computed. A Gaussian weight peaks at target_distance with
        standard deviation sigma = max(sigma_min, sigma_fraction * target_distance).
        This gives more tolerance for longer trips (relative error) while setting a floor
        of sigma_min metres for very short trips.

        Log-space normalization preserves radial preferences in sparse pools.
        """
        dx = xy[:, 0] - origin_x
        dy = xy[:, 1] - origin_y
        distances = np.sqrt(dx * dx + dy * dy)
        fraction = .1 if float(target_distance) <= 1500. else sigma_fraction
        sigma = max(1., min(sigma_min, .1*float(target_distance)), fraction*float(target_distance))
        log_weights = np.log(np.maximum(base_prob, np.finfo(float).tiny))-.5*((distances-target_distance)/sigma)**2
        combined = np.exp(log_weights-log_weights.max())
        combined[np.asarray(base_prob) <= 0] = 0.
        total = combined.sum()
        return combined/total if total > 0 else base_prob

    def sample_company_in_l2(self, purpose, level1_h3, level2_h3, rng,
                              car_availability=None, home_x=None, home_y=None,
                              origin_x=None, origin_y=None, target_distance=None):
        """Sample a destination company from the finest level-2 H3 pool for the given purpose.

        When origin_x/origin_y and a finite target_distance are supplied, candidate
        probabilities are re-weighted by a Gaussian kernel centred on that distance
        that chosen companies are spatially closer to the intended trip length.
        """
        probabilities = self.car_available_probabilities

        use_distance = (
            origin_x is not None and origin_y is not None
            and target_distance is not None
            and np.isfinite(target_distance) and float(target_distance) >= 0.0
        )

        def _pick(pool, prob, xy_lookup, key):
            if getattr(self, 'joint_training', False):
                from .joint_sampling import radial_weights
                xy = xy_lookup[key]
                radius = np.hypot(xy[:,0]-origin_x,xy[:,1]-origin_y)
                prob = prob*radial_weights(self,radius)
                prob *= self.opening_policy.facility_mask(purpose,[item[0] for item in pool],self._activity_start_time,self._activity_duration_seconds)
                if prob.sum() <= 0:
                    raise RuntimeError('Selected leaf has no eligible open facilities')
                prob /= prob.sum()
            if getattr(self, '_apply_pt_weights', False):
                prob = prob*np.asarray([self._pt_facility_weights[item[0]]**self._pt_strength for item in pool])
                prob /= prob.sum()
            if use_distance and xy_lookup is not None:
                xy = xy_lookup.get(key)
                if xy is not None:
                    prob = self._reweight_by_distance(prob, xy, origin_x, origin_y, target_distance)
            return pool[int(rng.choice(len(pool), p=prob))]

        purpose = base_activity_purpose(purpose)
        pool = self.destination_index.get(purpose, {}).get(level2_h3)
        if not pool:
            raise RuntimeError(
                f"Destination mask/pool mismatch for purpose {purpose!r}, leaf {level2_h3!r}: "
                "no eligible facility in the selected cell"
            )
        prob = probabilities[purpose][level2_h3]
        xy_lookup = self.destination_index_xy[purpose]
        return _pick(pool, prob, xy_lookup, level2_h3)
