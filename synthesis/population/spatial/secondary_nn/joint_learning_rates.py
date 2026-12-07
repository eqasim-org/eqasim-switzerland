"""Private-head learning-rate adaptation while shared representations keep learning."""

from collections import deque
import math


def parameter_groups(models, context):
    """Assign each parameter exactly once, including the tied radial head."""
    default = float(context.config("secondary_nn_joint_learning_rate"))
    first = next(iter(models.values()))
    shared = list(first.person_tower.parameters()) + list(
        first.radial_head.parameters()
    )
    shared_ids = {id(parameter) for parameter in shared}
    groups, assigned = [], set()
    for name, parameters in [("shared", shared)] + [
        (name, [p for p in model.parameters() if id(p) not in shared_ids])
        for name, model in models.items()
    ]:
        value = context.config("secondary_nn_joint_" + name + "_learning_rate")
        rate = default if value is None else float(value)
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("Learning rates must be finite and positive: " + name)
        ids = {id(p) for p in parameters}
        if assigned & ids or len(ids) != len(parameters):
            raise ValueError(
                "Shared parameters must belong to exactly one optimizer group"
            )
        assigned.update(ids)
        groups.append(dict(name=name, params=parameters, lr=rate, scheduled_lr=rate))
    if assigned != {id(p) for p in models.parameters()}:
        raise ValueError("Optimizer groups do not cover the joint model")
    return groups


class HeadRateController:
    def __init__(
        self,
        heads,
        *,
        patience=8,
        hold_epochs=5,
        window=3,
        reduction=0.1,
        recovery=2.0,
        minimum_scale=0.01,
        relative_delta=0.005,
    ):
        if patience < 1 or hold_epochs < 5 or window < 1:
            raise ValueError(
                "Head control needs positive patience/window and at least five hold epochs"
            )
        if not (0 < reduction < 1 and recovery > 1 and 0 < minimum_scale <= reduction):
            raise ValueError("Invalid head learning-rate factors")
        if (
            not all(
                math.isfinite(v)
                for v in [reduction, recovery, minimum_scale, relative_delta]
            )
            or relative_delta < 0
        ):
            raise ValueError("Head controller options must be finite and nonnegative")
        self.patience, self.hold_epochs, self.window = patience, hold_epochs, window
        self.reduction, self.recovery = reduction, recovery
        self.minimum_scale, self.relative_delta = minimum_scale, relative_delta
        self.states = {
            head: dict(
                scale=1.0,
                best=None,
                train_at_best=None,
                stale=0,
                last_change=None,
                baseline=None,
                train=deque(maxlen=window),
                validation=deque(maxlen=window),
            )
            for head in heads
        }

    def delta(self, value):
        return max(1e-4, abs(value) * self.relative_delta)

    def update(self, epoch, training, validation):
        events = []
        for head, state in self.states.items():
            train, valid = training.get(head), validation.get(head)
            if train is None or valid is None:
                continue
            if not math.isfinite(train) or not math.isfinite(valid):
                raise ValueError("Nonfinite monitored loss for " + head)
            state["train"].append(train)
            state["validation"].append(valid)
            if len(state["train"]) < self.window:
                continue
            train = sum(state["train"]) / self.window
            valid = sum(state["validation"]) / self.window
            if state["best"] is None or valid < state["best"] - self.delta(
                state["best"]
            ):
                state.update(best=valid, train_at_best=train, stale=0)
            else:
                state["stale"] += 1
            if (
                state["last_change"] is not None
                and epoch - state["last_change"] < self.hold_epochs
            ):
                continue
            old = state["scale"]
            baseline = state["baseline"]
            reference_train, reference_valid = baseline or (
                state["train_at_best"],
                state["best"],
            )
            # Both losses worsening after throttling can indicate representation drift.
            if (
                old < 1
                and baseline is not None
                and train > baseline[0] + self.delta(baseline[0])
                and valid > baseline[1] + self.delta(baseline[1])
            ):
                scale, reason = min(1.0, old * self.recovery), "recover_shared_drift"
            elif (
                state["stale"] >= self.patience
                and valid > reference_valid + self.delta(reference_valid)
                and train < reference_train - self.delta(reference_train)
            ):
                scale, reason = (
                    max(self.minimum_scale, old * self.reduction),
                    "slow_overfitting",
                )
            else:
                continue
            if math.isclose(old, scale):
                continue
            state.update(
                scale=scale, last_change=epoch, baseline=(train, valid), stale=0
            )
            events.append(
                dict(
                    head=head,
                    epoch=epoch,
                    reason=reason,
                    old_scale=old,
                    scale=scale,
                    training_loss=train,
                    validation_loss=valid,
                )
            )
        return events

    def settling(self, epoch):
        return any(
            s["last_change"] is not None and epoch - s["last_change"] < self.hold_epochs
            for s in self.states.values()
        )

    def snapshot(self):
        return {
            head: {
                key: value
                for key, value in state.items()
                if key not in ("train", "validation")
            }
            for head, state in self.states.items()
        }


def update_scheduled_rates(optimizer, scheduler, validation_loss, controller=None):
    # The global scheduler adjusts normal rates, independently of temporary head multipliers.
    for group in optimizer.param_groups:
        group["lr"] = group["scheduled_lr"]
    scheduler.step(validation_loss)
    for group in optimizer.param_groups:
        group["scheduled_lr"] = group["lr"]
    apply_head_rates(optimizer, controller)


def apply_head_rates(optimizer, controller):
    for group in optimizer.param_groups:
        scale = (
            controller.states[group["name"]]["scale"]
            if controller is not None and group["name"] in controller.states
            else 1.0
        )
        group["lr"] = group["scheduled_lr"] * scale
