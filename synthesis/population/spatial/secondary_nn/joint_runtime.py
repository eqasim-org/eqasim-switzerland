"""Device selection and persistent, atomic state for joint destination training."""

from pathlib import Path
import hashlib
import json
import logging
import numpy as np
import pandas as pd
import torch

LOGGER = logging.getLogger("synpp: secondary_nn.runtime")


def select_device(requested="auto"):
    if requested not in ("auto", "cpu", "cuda"):
        raise ValueError("Secondary NN device must be auto, cpu or cuda")
    if requested == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        try:
            torch.ones(1, device="cuda").sum().item()
            return torch.device("cuda")
        except RuntimeError:
            if requested == "cuda":
                raise
            LOGGER.warning("CUDA initialization failed; using CPU", exc_info=True)
    elif requested == "cuda":
        raise RuntimeError(
            "CUDA requested but unavailable; use the project cuda extra on an allocated GPU node"
        )
    return torch.device("cpu")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def training_signature(context, base, packs, code_hash):
    # Hardware and maximum epoch count may change when resuming the same objective.
    from .joint_model import configure

    config = {}

    class Configuration:
        def config(self, name, default=None, **kwargs):
            value = context.config(name)
            config[name] = value
            return value

        def stage(self, *args, **kwargs):
            pass

    configure(Configuration())
    for key in [
        "threads",
        "secondary_nn_joint_device",
        "secondary_nn_joint_torch_threads",
        "secondary_nn_joint_preload_arrays",
        "secondary_nn_joint_epochs",
        "secondary_nn_joint_resume",
        "secondary_nn_joint_checkpoint_every",
        "secondary_nn_joint_checkpoint_directory",
    ]:
        config.pop(key, None)
    digest = hashlib.sha256(
        code_hash.encode() + json.dumps(config, sort_keys=True).encode()
    )
    for values in [
        base["person_static"],
        base["person_dynamic"],
        base["holdout"],
        pd.util.hash_pandas_object(
            base["frame"][["person_id", "trip_id", "target_distance", "person_weight"]],
            index=False,
        ).to_numpy(),
    ]:
        digest.update(np.ascontiguousarray(values).tobytes())
    for head, pack in packs.items():
        digest.update(head.encode())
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
            path = Path(pack["directory"]) / (name + ".npy")
            stat = path.stat()
            digest.update(
                str((path.resolve(), stat.st_size, stat.st_mtime_ns)).encode()
            )
    return digest.hexdigest()


def checkpoint_file(context, signature):
    directory = context.config("secondary_nn_joint_checkpoint_directory")
    root = (
        Path(directory)
        if directory
        else Path(context.path()).parent / "secondary_nn_checkpoints"
    )
    root.mkdir(parents=True, exist_ok=True)
    return root / ("joint_" + signature[:20] + ".pt")


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.chmod(0o600)
    temporary.replace(path)


def cpu_state(models):
    return {
        name: value.detach().cpu().clone()
        for name, value in models.state_dict().items()
    }


def save_training_state(
    path, signature, models, optimizer, scheduler, controller, rng, **state
):
    atomic_save(
        dict(
            format="secondary_joint_training_v1",
            signature=signature,
            model=cpu_state(models),
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            controller=controller.__dict__ if controller is not None else None,
            numpy_rng=rng.bit_generator.state,
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None,
            **state,
        ),
        path,
    )


def restore_training_state(
    path, signature, models, optimizer, scheduler, controller, rng
):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if (
        payload.get("format") != "secondary_joint_training_v1"
        or payload.get("signature") != signature
    ):
        raise ValueError(
            "Training checkpoint belongs to different data, code or settings"
        )
    models.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    if (controller is None) != (payload["controller"] is None):
        raise ValueError("Checkpoint controller configuration differs")
    if controller is not None:
        controller.__dict__.update(payload["controller"])
    rng.bit_generator.state = payload["numpy_rng"]
    torch.set_rng_state(payload["torch_rng"])
    if payload["cuda_rng"] is not None and torch.cuda.is_available():
        if len(payload["cuda_rng"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(payload["cuda_rng"])
    return payload


def prepare_runtime_bias(pack, directory):
    """Compute fixed geometry priors once, instead of rebuilding them every epoch."""
    from .joint_distance import cell_log_distance_prior

    if pack.get("distance_prior") is None:
        return
    path = Path(directory) / ("runtime_bias_" + pack["head"] + ".npy")
    values = (
        np.empty(pack["log_bias"].shape, dtype=np.float32)
        if pack.get("preloaded")
        else np.lib.format.open_memmap(
            path, mode="w+", dtype=np.float32, shape=pack["log_bias"].shape
        )
    )
    for start in range(0, len(pack["rows"]), 128):
        stop = min(len(pack["rows"]), start + 128)
        left, right = pack["offsets"][[start, stop]]
        rows = np.repeat(
            pack["rows"][start:stop], np.diff(pack["offsets"][start : stop + 1])
        )
        xy = pack["origin_xy"][rows]
        values[left:right] = pack["log_bias"][left:right] + cell_log_distance_prior(
            pack["bounds"][pack["choices"][left:right]],
            xy[:, 0],
            xy[:, 1],
            pack["targets"][rows],
            pack["distance_prior"],
        )
    if pack.get("preloaded"):
        pack["runtime_log_bias"] = values
    else:
        values.flush()
        pack["runtime_log_bias"] = np.load(path, mmap_mode="r")
