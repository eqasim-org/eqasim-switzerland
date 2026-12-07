"""One optimizer and checkpoint for the hierarchical and overlapping local heads."""

import json
import logging
from pathlib import Path
import numpy as np
import torch
from torch import nn
from . import joint_candidates, joint_network
from .joint_learning_rates import (
    parameter_groups,
    HeadRateController,
    update_scheduled_rates,
)
from .feature_encoding import (
    CANDIDATE_FEATURES,
)
from .hierarchical_utils import SECONDARY_ACTIVITIES
from .model_wrappers import (
    RegionalChoiceWrapper,
    DistrictChoiceWrapper,
    LocalChoiceWrapper,
    ShortRangeChoiceWrapper,
)

PREFIX = "synthesis.population.spatial.secondary_nn."
HEADS = ["regional", "subregional", "local", "short"]
LOGGER = logging.getLogger("synpp: secondary_nn.joint")


def configure(context):
    context.config("random_seed")
    context.config("secondary_nn_use_target_distance", True)
    context.config("threads", volatile=True)
    context.config("secondary_nn_joint_epochs", 120)
    context.config("secondary_nn_model_min_epochs", 30)
    context.config("secondary_nn_joint_batch_size", 64)
    context.config("secondary_nn_joint_candidate_budget", 16384)
    context.config("secondary_nn_joint_torch_threads", 4)
    context.config("secondary_nn_joint_learning_rate", 0.001)
    context.config("secondary_nn_joint_patience", 8)
    for group in ["shared"] + HEADS:
        context.config("secondary_nn_joint_" + group + "_learning_rate", None)
    context.config("secondary_nn_joint_head_lr_control", True)
    context.config("secondary_nn_joint_head_lr_patience", 8)
    context.config("secondary_nn_joint_head_lr_hold_epochs", 5)
    context.config("secondary_nn_joint_head_lr_window", 3)
    context.config("secondary_nn_joint_head_lr_reduction", 0.1)
    context.config("secondary_nn_joint_head_lr_recovery", 2.0)
    context.config("secondary_nn_joint_head_lr_minimum_scale", 0.01)
    context.config("secondary_nn_joint_head_lr_relative_delta", 0.005)
    context.config("secondary_nn_joint_head_lr_monitor_rows", 4096)
    context.config("secondary_nn_near_mass_weight", 0.5)
    context.config("secondary_nn_near_mass_every", 8)
    context.config("secondary_nn_joint_hierarchy_distance_loss_weight", 0.5)
    context.stage("synthesis.population.spatial.secondary.detour_factors.factors")
    context.config("secondary_nn_local_inner_m", 1200.0)
    context.config("secondary_nn_local_outer_m", 1800.0)
    context.stage(PREFIX + "joint_inputs")
    context.stage(PREFIX + "h3")
    for head in HEADS:
        context.stage(PREFIX + "prepare_" + head)


def execute(context):

    # Load prepared data; all tasks refer to one person/trip feature matrix.

    seed = int(context.config("random_seed"))
    torch.manual_seed(seed)
    torch.set_num_threads(
        min(
            int(context.config("threads")),
            int(context.config("secondary_nn_joint_torch_threads")),
        )
    )
    base = context.stage(PREFIX + "joint_inputs")
    distance_weight = float(
        context.config("secondary_nn_joint_hierarchy_distance_loss_weight")
    )
    if not np.isfinite(distance_weight) or distance_weight < 0:
        raise ValueError(
            "Hierarchy distance loss weight must be finite and nonnegative"
        )
    packs = {
        head: load_pack(context.stage(PREFIX + "prepare_" + head)) for head in HEADS
    }
    frame = base["frame"]
    static = torch.as_tensor(base["person_static"], dtype=torch.float32)
    dynamic = torch.as_tensor(base["person_dynamic"], dtype=torch.float32)
    encoder = joint_network.SharedContext(static.shape[1] + dynamic.shape[1])
    radial = nn.Linear(32, 9)
    nn.init.zeros_(radial.weight)
    nn.init.zeros_(radial.bias)
    models = nn.ModuleDict(
        {
            head: joint_network.JointChoiceHead(
                static.shape[1] + dynamic.shape[1],
                len(CANDIDATE_FEATURES),
                encoder,
                radial,
            )
            for head in HEADS
        }
    )
    optimizer = torch.optim.AdamW(
        parameter_groups(models, context),
        lr=float(context.config("secondary_nn_joint_learning_rate")),
        weight_decay=0.002,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=3, factor=0.5, min_lr=1e-5
    )
    rng = np.random.default_rng(seed)
    development = np.flatnonzero(~base["holdout"])
    reserved = np.flatnonzero(base["holdout"])
    controller = None
    monitor_rows = np.empty(0, dtype=np.int64)
    if context.config("secondary_nn_joint_head_lr_control"):
        options = {
            name: context.config("secondary_nn_joint_head_lr_" + name)
            for name in [
                "patience",
                "hold_epochs",
                "window",
                "reduction",
                "recovery",
                "minimum_scale",
                "relative_delta",
            ]
        }
        controller = HeadRateController(HEADS, **options)
        maximum_monitor = int(context.config("secondary_nn_joint_head_lr_monitor_rows"))
        if maximum_monitor < 1:
            raise ValueError(
                "Head learning-rate monitor requires at least one development row"
            )
        monitor_rng = np.random.default_rng(seed + 15485863)
        monitor_rows = np.sort(
            monitor_rng.choice(
                development, min(len(development), maximum_monitor), replace=False
            )
        )
    people = np.unique(frame.person_id.to_numpy()[development])
    rng.shuffle(people)
    folds = np.array_split(people, 5)
    min_epochs = int(context.config("secondary_nn_model_min_epochs"))
    max_epochs = int(context.config("secondary_nn_joint_epochs"))
    if max_epochs <= min_epochs:
        raise ValueError("Joint epochs must exceed the rotating-validation warmup")
    weights = torch.as_tensor(frame.person_weight.to_numpy(np.float32))
    target = torch.as_tensor(frame.target_distance.to_numpy(np.float32))
    best, best_state, best_epoch, stale, previous_fold = float("inf"), None, 0, 0, -1
    history = []
    from .joint_calibration import HierarchyCalibration

    calibration = HierarchyCalibration(
        packs,
        base,
        context.stage(PREFIX + "h3")[2],
        context.stage("synthesis.population.spatial.secondary.detour_factors.factors"),
    )

    # Train all heads together; rotating folds never include the reserved stopping people.

    for epoch in range(1, max_epochs + 1):
        stop = False
        if epoch <= min_epochs:
            if (epoch - 1) % 3 == 0:
                previous_fold = int(
                    rng.choice([i for i in range(5) if i != previous_fold])
                )
            validation = development[
                np.isin(frame.person_id.to_numpy()[development], folds[previous_fold])
            ]
            training = development[
                ~np.isin(frame.person_id.to_numpy()[development], folds[previous_fold])
            ]
        else:
            validation, training = reserved, development
        epoch_rates = {
            group["name"]: float(group["lr"]) for group in optimizer.param_groups
        }
        train_heads, validation_heads, monitor_heads = {}, {}, {}
        train_loss = run_epoch(
            models,
            packs,
            static,
            dynamic,
            weights,
            target,
            training,
            context,
            rng,
            optimizer,
            calibration,
            metrics=train_heads,
        )
        valid_loss = run_epoch(
            models,
            packs,
            static,
            dynamic,
            weights,
            target,
            validation,
            context,
            rng,
            calibration=calibration,
            metrics=validation_heads,
        )
        if controller is not None and epoch > min_epochs:
            # Measure the same development subset without dropout or optimizer updates.

            run_epoch(
                models,
                packs,
                static,
                dynamic,
                weights,
                target,
                monitor_rows,
                context,
                rng,
                metrics=monitor_heads,
            )
        events = []
        if epoch > min_epochs:
            if controller is not None:
                events = controller.update(epoch, monitor_heads, validation_heads)
            update_scheduled_rates(optimizer, scheduler, valid_loss, controller)
        history.append(
            dict(
                epoch=epoch,
                train=train_loss,
                validation=valid_loss,
                validation_fold=previous_fold if epoch <= min_epochs else -1,
                learning_rate=epoch_rates["shared"],
                learning_rates=epoch_rates,
                next_learning_rates={
                    group["name"]: float(group["lr"])
                    for group in optimizer.param_groups
                },
                train_heads=train_heads,
                validation_heads=validation_heads,
                training_eval_heads=monitor_heads,
                head_lr_events=events,
                head_lr_state=controller.snapshot() if controller is not None else None,
            )
        )
        LOGGER.info(
            "Joint epoch %d/%d | train %.5f | validation %.5f",
            epoch,
            max_epochs,
            train_loss,
            valid_loss,
        )
        if epoch > min_epochs:
            if valid_loss < best - 0.0001:
                best, best_epoch, stale = valid_loss, epoch, 0
                best_state = {
                    name: value.detach().clone()
                    for name, value in models.state_dict().items()
                }
            else:
                stale += 1
            for event in events:
                LOGGER.info("Head learning-rate adjustment: %s", event)
            if events:
                stale = 0
            if (
                stale >= int(context.config("secondary_nn_joint_patience"))
                and not (controller is not None and controller.settling(epoch))
                and (
                    controller is None
                    or epoch - min_epochs >= controller.window + controller.patience
                )
            ):
                stop = True

        # Save per-head diagnostics during training, before the stage completes.

        progress_path = Path(context.path()) / "training_progress.json"
        temporary_path = progress_path.with_suffix(".tmp")
        temporary_path.write_text(
            json.dumps(dict(epochs=history, best_epoch=best_epoch), indent=2)
        )
        temporary_path.replace(progress_path)
        LOGGER.info(
            "Joint head losses | train_eval %s | validation %s | rates %s",
            monitor_heads,
            validation_heads,
            epoch_rates,
        )
        if stop:
            break
    if best_state is None:
        raise RuntimeError("No reserved-validation checkpoint was evaluated")
    models.load_state_dict(best_state)
    models.eval()

    # Serialize one object graph so shared encoders stay shared after loading.

    wrappers = make_wrappers(models, packs, base, context.stage(PREFIX + "h3")[2])
    path = Path(context.path()) / "joint_model.pt"
    torch.save(
        dict(
            format="secondary_joint_v1",
            wrappers=wrappers,
            local_inner_m=float(context.config("secondary_nn_local_inner_m")),
            local_outer_m=float(context.config("secondary_nn_local_outer_m")),
            opening_policy=base["opening_policy"],
            query_radius_m=packs["short"]["query_radius_m"],
            seed=seed,
            best_epoch=best_epoch,
        ),
        path,
    )
    path.chmod(0o600)
    (Path(context.path()) / "training_history.json").write_text(
        json.dumps(
            dict(
                epochs=history,
                best_epoch=best_epoch,
                best_validation=best,
                reserved_people=np.unique(
                    frame.person_id.to_numpy()[reserved]
                ).tolist(),
                test_partition="blake2b person seed; excluded before preparation",
                shared_person_encoder=True,
                shared_trip_encoder=True,
                shared_radial_head=True,
                head_lr_control=controller is not None,
                head_lr_monitor_rows=monitor_rows.tolist(),
                matching_audit=base["matching_audit"],
                schema_fingerprint=validate(context),
                hierarchy_distance_loss=dict(
                    weight=distance_weight,
                    enabled=bool(context.config("secondary_nn_use_target_distance"))
                    and distance_weight > 0,
                    kind="relative_cell_range_huber",
                    underestimation_factor=1.0,
                ),
                observations={head: len(pack["rows"]) for head, pack in packs.items()},
            ),
            indent=2,
        )
    )
    return str(path)


def load_pack(description):
    root = Path(description["directory"])
    pack = dict(description)
    for name in [
        "choices",
        "dynamic",
        "radius",
        "log_bias",
        "offsets",
        "labels",
        "rows",
        "static",
        "xy",
        "cell_radii",
    ]:
        pack[name] = np.load(root / (name + ".npy"), mmap_mode="r")
    pack["lookup"] = {int(row): i for i, row in enumerate(pack["rows"])}
    bounds_path = root / "radius_bounds.npy"
    pack["radius_bounds"] = (
        np.load(bounds_path, mmap_mode="r") if bounds_path.is_file() else None
    )
    from .feature_encoding import transform_candidate_static_matrix

    pack["static_tensor"] = torch.as_tensor(
        transform_candidate_static_matrix(
            pack["static"], joint_candidates.LogStaticScaler()
        )
    )
    return pack


def minibatch(pack, rows):
    selected = [
        (i, pack["lookup"][int(row)])
        for i, row in enumerate(rows)
        if int(row) in pack["lookup"]
    ]
    if not selected:
        return None
    lengths = [pack["offsets"][j + 1] - pack["offsets"][j] for _, j in selected]
    width = int(max(lengths))
    count = len(selected)
    candidates = np.zeros((count, width), np.int64)
    geometry = np.zeros((count, width, 4), np.float32)
    mask = np.zeros((count, width), bool)
    radius = np.zeros((count, width), np.float32)
    bias = np.zeros((count, width), np.float32)
    radius_bounds = (
        np.zeros((count, width, 2), np.float32)
        if pack["radius_bounds"] is not None
        else None
    )
    for i, (_, j) in enumerate(selected):
        a, b = pack["offsets"][j : j + 2]
        length = b - a
        candidates[i, :length] = pack["choices"][a:b]
        geometry[i, :length] = pack["dynamic"][a:b]
        radius[i, :length] = pack["radius"][a:b]
        bias[i, :length] = pack["log_bias"][a:b]
        if radius_bounds is not None:
            radius_bounds[i, :length] = pack["radius_bounds"][a:b]
        mask[i, :length] = True
    positions = torch.as_tensor([rows[i] for i, _ in selected], dtype=torch.long)
    labels = torch.as_tensor([pack["labels"][j] for _, j in selected], dtype=torch.long)
    return (
        positions,
        labels,
        pack["static_tensor"][torch.as_tensor(candidates)],
        torch.as_tensor(geometry),
        torch.as_tensor(mask),
        torch.as_tensor(radius),
        torch.as_tensor(bias),
        torch.as_tensor(radius_bounds) if radius_bounds is not None else None,
    )


def run_epoch(
    models,
    packs,
    static,
    dynamic,
    weights,
    target,
    rows,
    context,
    rng,
    optimizer=None,
    calibration=None,
    metrics=None,
):
    from .distribution_scores import discrete_crps
    from .joint_distance import relative_range_penalty

    use_distance = bool(context.config("secondary_nn_use_target_distance"))
    hierarchy_distance_weight = float(
        context.config("secondary_nn_joint_hierarchy_distance_loss_weight")
    )

    models.train(optimizer is not None)
    rows = np.asarray(rows).copy()
    if optimizer is not None:
        rng.shuffle(rows)
    budget = int(context.config("secondary_nn_joint_candidate_budget"))
    maximum = int(context.config("secondary_nn_joint_batch_size"))
    lengths = packs["local"]["offsets"][1:] - packs["local"]["offsets"][:-1]
    lengths_by_row = np.ones(len(static), np.int64)
    lengths_by_row[packs["local"]["rows"]] = lengths
    # Nearby sequence lengths share batches, limiting padding without dropping observations.
    blocks = [
        block[np.argsort(lengths_by_row[block], kind="stable")]
        for block in np.array_split(rows, max(1, int(np.ceil(len(rows) / 512))))
    ]
    rows = np.concatenate(blocks)
    total, count, offset, step = 0.0, 0, 0, 0
    head_totals = {head: [0.0, 0.0] for head in models}
    with torch.set_grad_enabled(optimizer is not None):
        while offset < len(rows):
            size = min(maximum, len(rows) - offset)
            while (
                size > 1
                and int(lengths_by_row[rows[offset : offset + size]].max()) * size
                > budget
            ):
                size = max(1, size // 2)
            selected = rows[offset : offset + size]
            offset += size
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            objective = static.new_zeros(())
            for head, model in models.items():
                batch = minibatch(packs[head], selected)
                if batch is None:
                    continue
                (
                    indices,
                    labels,
                    candidates,
                    geometry,
                    mask,
                    radius,
                    bias,
                    radius_bounds,
                ) = batch
                logits = (
                    model(static[indices], dynamic[indices], candidates, geometry)
                    + bias
                )
                logits = logits.masked_fill(~mask, -1e9)
                log_p = torch.log_softmax(logits, -1)
                probability = log_p.exp()
                values = -log_p.gather(1, labels[:, None]).squeeze(1)

                # Supervise regional choices before the fine head commits to a small cell.

                if (
                    use_distance
                    and hierarchy_distance_weight > 0
                    and head in ("regional", "subregional")
                ):
                    if radius_bounds is None:
                        raise ValueError(
                            "Rebuild prepare_"
                            + head
                            + " for hierarchy distance supervision"
                        )
                    values = values + hierarchy_distance_weight * (
                        probability
                        * relative_range_penalty(radius_bounds, target[indices])
                    ).sum(-1)
                if head in ("local", "short"):
                    observed = target[indices]
                    values = values + 0.1 * discrete_crps(
                        probability, torch.log1p(radius), torch.log1p(observed)
                    )
                    thresholds = radius.new_tensor([500.0, 1500.0, 5000.0])
                    predicted_cdf = (
                        probability[..., None] * (radius[..., None] <= thresholds)
                    ).sum(1)
                    values = values + 0.1 * (
                        (predicted_cdf - (observed[:, None] <= thresholds).float()) ** 2
                    ).mean(-1)
                    if context.config("secondary_nn_use_target_distance"):
                        error = torch.relu(
                            abs(radius - observed[:, None])
                            - torch.minimum(
                                observed[:, None] * 0.1 + 1.0, radius.new_tensor(25.0)
                            )
                        ) / (observed[:, None] + 100.0)
                        penalty = torch.nn.functional.smooth_l1_loss(
                            error, torch.zeros_like(error), reduction="none"
                        ) * torch.where(radius < observed[:, None], 2.0, 1.0)
                        values = values + 0.5 * (probability * penalty).sum(-1)
                if head == "short":
                    # Overlapping labels fade out smoothly; the hierarchy still sees all trips.
                    taper = torch.as_tensor(
                        joint_network.local_taper(
                            target[indices].numpy(),
                            float(context.config("secondary_nn_local_inner_m")),
                            float(context.config("secondary_nn_local_outer_m")),
                        )
                    )
                    sample_weights = weights[indices] * taper
                else:
                    sample_weights = weights[indices]
                numerator = (values * sample_weights).sum()
                denominator = weights[indices].sum().clamp_min(1e-6)
                objective = objective + numerator / denominator
                head_totals[head][0] += float(numerator.detach())
                head_totals[head][1] += float(denominator)
            if (
                calibration is not None
                and step % int(context.config("secondary_nn_near_mass_every")) == 0
            ):
                calibration_row = (
                    int(rng.choice(selected))
                    if optimizer is not None
                    else int(selected[0])
                )
                objective = objective + float(
                    context.config("secondary_nn_near_mass_weight")
                ) * calibration.loss(models, calibration_row, static, dynamic)
            step += 1
            if not torch.isfinite(objective):
                raise ValueError("Nonfinite joint training objective")
            if optimizer is not None:
                objective.backward()
                torch.nn.utils.clip_grad_norm_(models.parameters(), 5.0)
                optimizer.step()
            total += float(objective.detach()) * size
            count += size
    if metrics is not None:
        metrics.update(
            {
                head: numerator / denominator if denominator > 0 else None
                for head, (numerator, denominator) in head_totals.items()
            }
        )
    return total / max(count, 1)


def make_wrappers(models, packs, base, tree):
    common = dict(
        person_static_scaler=base["static_scaler"],
        person_dynamic_scaler=base["dynamic_scaler"],
        candidate_static_scaler=joint_candidates.LogStaticScaler(),
        candidate_dynamic_scaler=joint_network.LogGeometryScaler(),
        person_trip_cols=base["person_cols"],
        candidate_cols=CANDIDATE_FEATURES,
        purpose_categories=SECONDARY_ACTIVITIES,
    )
    wrappers = {}
    for head in ["regional", "short"]:
        pack = packs[head]
        cls = RegionalChoiceWrapper if head == "regional" else ShortRangeChoiceWrapper
        wrappers[head] = cls(
            model=models[head],
            all_h3=pack["ids"],
            centroid_x=pack["xy"][:, 0],
            centroid_y=pack["xy"][:, 1],
            static_candidate_features=pack["static"],
            **common,
        )
        wrappers[head].policy_cell_radii = pack["cell_radii"].copy()
    for head in ["subregional", "local"]:
        pack = packs[head]
        positions = {cell: i for i, cell in enumerate(pack["ids"])}
        groups = (
            tree
            if head == "subregional"
            else {
                (root, middle): leaves
                for root, branches in tree.items()
                for middle, leaves in branches.items()
            }
        )
        attributes = {}
        for parent, children in groups.items():
            children = list(children)
            indices = [positions[cell] for cell in children]
            attributes[parent] = dict(
                children=children,
                x=pack["xy"][indices, 0],
                y=pack["xy"][indices, 1],
                static_features=pack["static"][indices],
                policy_cell_radii=pack["cell_radii"][indices],
            )
        if head == "subregional":
            wrappers[head] = DistrictChoiceWrapper(
                model=models[head],
                children_by_level0={k: list(v) for k, v in groups.items()},
                level1_candidate_attributes_by_level0=attributes,
                ragged=True,
                **common,
            )
        else:
            wrappers[head] = LocalChoiceWrapper(
                model=models[head],
                children_by_level1=groups,
                level2_candidate_attributes_by_level1=attributes,
                ragged=True,
                **common,
            )
    return wrappers


def validate(context):
    from .joint_policy import schema_fingerprint

    return schema_fingerprint()
