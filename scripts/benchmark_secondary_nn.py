"""Benchmark real cached NN batches and survey inference without running the pipeline."""

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import pickle
import sys
import time
import numpy as np
import torch
from torch import nn
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from synthesis.population.spatial.secondary_nn import joint_model as joint
from synthesis.population.spatial.secondary_nn import joint_network
from synthesis.population.spatial.secondary_nn.joint_calibration import (
    HierarchyCalibration,
)
from synthesis.population.spatial.secondary_nn.joint_distance import (
    distance_prior_settings,
)
from synthesis.population.spatial.secondary_nn.joint_runtime import (
    select_device,
    synchronize,
    prepare_runtime_bias,
)
from synthesis.population.spatial.secondary_nn.feature_encoding import (
    CANDIDATE_FEATURES,
)


class CachedContext:
    def __init__(self, config, output):
        self.settings = yaml.safe_load(Path(config).read_text())
        self.directory = Path(self.settings["working_directory"])
        self.values = dict(self.settings["config"])
        self.output = output
        self.keep = {}
        self.overrides = {}
        self.configuring = False

    def config(self, name, default=None, **kwargs):
        if name not in self.values:
            self.values[name] = default
        return self.values[name]

    def stage(self, name):
        if self.configuring:
            return None
        if name in self.overrides:
            return self.overrides[name]
        if name not in self.keep:
            files = list(self.directory.glob(name + "__*.p"))
            if not files:
                raise FileNotFoundError("No cached input for " + name)
            if len(files) > 1:
                raise ValueError("Ambiguous cached input for " + name)
            with files[0].open("rb") as stream:
                self.keep[name] = pickle.load(stream)
        return self.keep[name]

    def path(self):
        self.output.mkdir(exist_ok=True, parents=True)
        return str(self.output)


def build_training(context, device, base, packs):
    torch.manual_seed(int(context.config("random_seed")))
    static = torch.as_tensor(base["person_static"], dtype=torch.float32, device=device)
    dynamic = torch.as_tensor(
        base["person_dynamic"], dtype=torch.float32, device=device
    )
    encoder = joint_network.SharedContext(static.shape[1] + dynamic.shape[1])
    radial = nn.Linear(32, 9)
    nn.init.zeros_(radial.weight)
    nn.init.zeros_(radial.bias)
    models = nn.ModuleDict(
        {
            name: joint_network.JointChoiceHead(
                static.shape[1] + dynamic.shape[1],
                len(CANDIDATE_FEATURES),
                encoder,
                radial,
            )
            for name in joint.HEADS
        }
    ).to(device)
    for model in models.values():
        model._device = device
    for pack in packs.values():
        pack["static_tensor"] = pack["static_tensor"].to(device)
    optimizer = torch.optim.AdamW(models.parameters(), lr=0.001, weight_decay=0.002)
    weights = torch.as_tensor(
        base["frame"].person_weight.to_numpy(np.float32), device=device
    )
    target = torch.as_tensor(
        base["frame"].target_distance.to_numpy(np.float32), device=device
    )
    return models, static, dynamic, weights, target, optimizer


def inference_kwargs(row, mobility, seed):
    work = np.isfinite([row.work_x, row.work_y]).all()
    return dict(
        person_id=int(row.person_id),
        home_x=row.home_x,
        home_y=row.home_y,
        work_x=row.work_x if work else 0.0,
        work_y=row.work_y if work else 0.0,
        origin_x=row.origin_x,
        origin_y=row.origin_y,
        age=row.age,
        daily_longest_distance_from_home=row.daily_longest_distance_from_home,
        daily_crowfly_total=row.daily_crowfly_total,
        daily_longest_distance_from_work=row.daily_longest_distance_from_work,
        crowfly_consumed_before_trip=row.crowfly_consumed_before_trip,
        trip_position_class=row.trip_position_class,
        departure_time_normalized=row.departure_time_normalized,
        activity_duration_h=row.activity_duration_h,
        target_distance=row.target_distance,
        activity_chain_vector=row.activity_chain,
        sex=row.sex,
        employed=row.employed,
        car_availability=row.car_availability,
        income_class=row.income_class,
        purpose=row.purpose,
        origin_purpose=row.origin_purpose,
        has_work=work,
        has_education=False,
        rng=np.random.RandomState(seed),
        mobility_vector=mobility,
        chain_state_vector=row.chain_state,
        activity_start_time=row.arrival_time,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--batches", type=int, default=24)
    parser.add_argument("--cpu-threads", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--inference-trips", type=int, default=64)
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text())
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = Path(settings["working_directory"]) / "secondary_nn_benchmarks" / stamp
    output.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO)
    context = CachedContext(args.config, output)
    context.configuring = True
    joint.configure(context)
    context.configuring = False
    base = context.stage(joint.PREFIX + "joint_inputs")
    h3 = context.stage(joint.PREFIX + "h3")
    packs = {
        name: joint.load_pack(context.stage(joint.PREFIX + "prepare_" + name))
        for name in joint.HEADS
    }
    prior = distance_prior_settings(context)
    for name, pack in packs.items():
        level = dict(regional=0, subregional=1, local=2, short=2)[name]
        pack.update(
            bounds=h3[1][f"level_{level}"]
            .set_index("h3_index")
            .loc[pack["ids"]]
            .geometry.bounds.to_numpy(),
            origin_xy=base["frame"][["origin_x", "origin_y"]].to_numpy(),
            targets=base["frame"].target_distance.to_numpy(),
            distance_prior=prior if name != "short" else None,
        )
        prepare_runtime_bias(pack, output)
    detour = context.stage(
        "synthesis.population.spatial.secondary.detour_factors.factors"
    )
    # Use the same development observations and fresh model initialization for each comparison.
    rows = np.flatnonzero(~base["holdout"])
    np.random.default_rng(371).shuffle(rows)
    rows = rows[:8192]
    devices = [("cpu", threads) for threads in args.cpu_threads]
    if torch.cuda.is_available():
        devices.append(("cuda", min(args.cpu_threads)))
    results = dict(
        torch=torch.__version__,
        cuda=torch.version.cuda,
        config=str(args.config.resolve()),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        training=[],
        inference=[],
    )
    for requested, threads in devices:
        device = select_device(requested)
        torch.set_num_threads(threads)
        for calibrated in [False, True]:
            models, static, dynamic, weights, target, optimizer = build_training(
                context, device, base, packs
            )
            calibration = (
                HierarchyCalibration(packs, base, h3[2], detour) if calibrated else None
            )
            # Warm the identical rows and kernels before comparing steady-state throughput.
            joint.run_epoch(
                models,
                packs,
                static,
                dynamic,
                weights,
                target,
                rows,
                context,
                np.random.default_rng(41),
                optimizer,
                calibration=calibration,
                max_batches=args.batches,
            )
            models, static, dynamic, weights, target, optimizer = build_training(
                context, device, base, packs
            )
            synchronize(device)
            start = time.perf_counter()
            timing = {}
            loss = joint.run_epoch(
                models,
                packs,
                static,
                dynamic,
                weights,
                target,
                rows,
                context,
                np.random.default_rng(41),
                optimizer,
                calibration=calibration,
                max_batches=args.batches,
                timing=timing,
            )
            synchronize(device)
            seconds = time.perf_counter() - start
            row = dict(
                device=str(device),
                threads=threads,
                calibration=calibrated,
                seconds=seconds,
                loss=loss,
                peak_cuda_bytes=torch.cuda.max_memory_allocated()
                if device.type == "cuda"
                else 0,
                **timing,
            )
            results["training"].append(row)
            print(json.dumps(row), flush=True)
            (output / "benchmark.json").write_text(json.dumps(results, indent=2))
    # Compare sequential inference with the same fitted weights on both devices.
    models.cpu()
    for model in models.values():
        model._device = torch.device("cpu")
    bundle = output / "inference_model.pt"
    torch.save(
        dict(
            format="secondary_joint_v1",
            wrappers=joint.make_wrappers(models, packs, base, h3[2]),
            local_inner_m=context.config("secondary_nn_local_inner_m"),
            local_outer_m=context.config("secondary_nn_local_outer_m"),
            opening_policy=base["opening_policy"],
            query_radius_m=packs["short"]["query_radius_m"],
            distance_prior=prior,
        ),
        bundle,
    )
    context.overrides[joint.PREFIX + "joint_model"] = str(bundle)
    from synthesis.population.spatial.secondary_nn.model_wrappers import (
        HierarchicalLocationChoiceModel,
    )

    context.values["secondary_nn_inference_device"] = "cpu"
    wrapper = HierarchicalLocationChoiceModel.build(
        context, optimize=False, accessibility_weight=0.02
    )
    selected = rows[: args.inference_trips]
    for requested in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        wrapper.to_device(requested)
        torch.set_num_threads(min(args.cpu_threads))
        # Warm purpose pools and the same person inputs for both backends.
        for i, index in enumerate(selected):
            wrapper.predict(
                **inference_kwargs(
                    base["frame"].iloc[index], base["mobility"][index], 31 + i
                )
            )
        synchronize(wrapper.c.model._device)
        start = time.perf_counter()
        for i, index in enumerate(selected):
            wrapper.predict(
                **inference_kwargs(
                    base["frame"].iloc[index], base["mobility"][index], 31 + i
                )
            )
        synchronize(wrapper.c.model._device)
        row = dict(
            device=requested, trips=len(selected), seconds=time.perf_counter() - start
        )
        results["inference"].append(row)
        print(json.dumps(row), flush=True)
        (output / "benchmark.json").write_text(json.dumps(results, indent=2))
    print("Benchmark results:", output / "benchmark.json", flush=True)


if __name__ == "__main__":
    main()
