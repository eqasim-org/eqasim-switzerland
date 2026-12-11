"""Read original survey identifiers, before diary cleaning splits/renumbers trips."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

from calibration.pt_routing_dib.settings import PREFIX, Settings

MODES = {1: "walk", 9: "rail", 10: "bus", 11: "bus", 12: "tram", 16: "other", 18: "other"}


def configure(context):
    context.config("data_path")
    context.config("random_seed")
    for name, default in asdict(Settings()).items():
        context.config(PREFIX + name, default)


def execute(context):

    # Read only required raw columns; keep stage and trip IDs aligned.

    settings = Settings.from_context(context)
    folder = Path(context.config("data_path")) / "microcensus"
    trips = pd.read_csv(folder / "wege.csv", encoding="latin1", usecols=[
        "HHNR", "WEGNR", "f51100", "f51400",
        "S_X_CH1903", "S_Y_CH1903", "Z_X_CH1903", "Z_Y_CH1903", "S_LND", "Z_LND"])
    stages = pd.read_csv(folder / "etappen.csv", encoding="latin1", usecols=[
        "HHNR", "WEGNR", "ETNR", "f51300", "rdist", "f51100", "f51400"])
    persons = pd.read_csv(folder / "zielpersonen.csv", encoding="latin1", usecols=["HHNR", "WP", "tag"])

    # Build pure walking-access PT observations and their distance diagnostics.

    reference, audit = prepare(trips, stages, persons, settings, context.config("random_seed"))
    root = Path(context.path())
    reference.to_parquet(root / "reference.parquet", index=False)
    (root / "data_audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False))

    # Return immutable file identities for downstream calibration and diagnostics.

    return {"reference": str(root / "reference.parquet"), "audit": str(root / "data_audit.json")}


def prepare(trips, stages, persons, settings, seed):
    trips = trips.merge(persons, on="HHNR", validate="many_to_one")
    coordinate_columns = ["S_X_CH1903", "S_Y_CH1903", "Z_X_CH1903", "Z_Y_CH1903"]
    valid = (trips[coordinate_columns].gt(0).all(axis=1) & trips.WP.gt(0) & np.isfinite(trips.WP)
             & trips.tag.isin(settings.weekdays) & trips.S_LND.eq(8100) & trips.Z_LND.eq(8100)
             & trips.f51100.between(0, 2879))
    audit = {"raw_trips": len(trips), "eligible_domestic_day_coordinates_weight": int(valid.sum()),
             "survey_year": 2015, "crs": "EPSG:2056", "seed": seed}
    trips = trips.loc[valid].copy()
    transform = Transformer.from_crs(21781, 2056, always_xy=True)
    for prefix, raw in (("origin", "S"), ("destination", "Z")):
        trips[prefix + "_x"], trips[prefix + "_y"] = transform.transform(trips[raw + "_X_CH1903"], trips[raw + "_Y_CH1903"])
    trips["od_distance_m"] = np.hypot(trips.origin_x - trips.destination_x, trips.origin_y - trips.destination_y)
    trips["distance_bin"] = np.searchsorted(np.asarray(settings.distance_bins_km)[1:] * 1000, trips.od_distance_m, side="right")
    pt_keys = stages.loc[stages.f51300.isin([9, 10, 11, 12, 16, 18]), ["HHNR", "WEGNR"]].drop_duplicates()
    pt_keys = pt_keys.merge(trips[["HHNR", "WEGNR"]], on=["HHNR", "WEGNR"], validate="one_to_one")
    stages = stages.merge(pt_keys, on=["HHNR", "WEGNR"], validate="many_to_one")
    grouped = stages.sort_values(["HHNR", "WEGNR", "ETNR"]).groupby(["HHNR", "WEGNR"], sort=False)
    summaries = []
    for (person, trip), group in grouped:
        modes = group.f51300.map(MODES)
        if modes.isna().any() or not modes.ne("walk").any():
            continue
        summary = summarize_stages(group, modes.to_list())
        summaries.append(dict(HHNR=person, WEGNR=trip, **summary))
    if not summaries:
        raise ValueError("No pure PT survey stage chains found")
    reference = trips.merge(pd.DataFrame(summaries), on=["HHNR", "WEGNR"], validate="one_to_one")
    # A least-cost OD router cannot reconstruct an intended circular sightseeing
    # journey from identical endpoints; record their exclusion in the audit.
    audit["excluded_zero_od_pt_loops"] = int(reference.od_distance_m.eq(0).sum())
    reference = reference.loc[reference.od_distance_m.gt(0)].copy()
    reference = reference.rename(columns={"HHNR": "person_id", "WEGNR": "trip_index", "WP": "weight"})
    reference["departure_time"] = reference.f51100 * 60.
    reference["request_index"] = np.arange(len(reference))
    reference["success"] = True
    audit["pure_pt_trips_before_sampling"] = len(reference)
    if reference.person_id.nunique() < 5:
        raise ValueError("At least five PT respondents are required for a held-out split")
    rng = np.random.default_rng(seed)
    people = np.sort(reference.person_id.unique())
    rng.shuffle(people)
    validation = set(people[:max(1, int(len(people) * settings.validation_fraction))])
    reference["split"] = np.where(reference.person_id.isin(validation), "validation", "train")
    if settings.max_trips and len(reference) > settings.max_trips:
        # Simple random sampling without replacement within split/distance strata;
        # inverse inclusion probabilities retain the survey distance distribution.
        groups = list(reference.groupby(["split", "distance_bin"], sort=True))
        if settings.max_trips < len(groups):
            raise ValueError("max_trips is smaller than the number of populated split/distance strata")
        counts = np.ones(len(groups), dtype=int)
        capacities = np.array([len(frame) for _, frame in groups])
        for _ in range(settings.max_trips - len(groups)):
            available = capacities - counts
            counts[rng.choice(len(groups), p=available / available.sum())] += 1
        sampled = []
        for (_, frame), count in zip(groups, counts):
            selected = frame.iloc[rng.choice(len(frame), count, replace=False)].copy()
            selected["weight"] *= len(frame) / count
            sampled.append(selected)
        reference = pd.concat(sampled).sort_values("request_index")
    reference = reference.reset_index(drop=True)
    reference["request_index"] = np.arange(len(reference))
    reference["total_time_s"] = reference.f51400.sub(reference.f51100).where(lambda x: x.between(0, 1440)) * 60.
    keep = ["request_index", "person_id", "trip_index", "weight", "split", "distance_bin", "od_distance_m",
            "origin_x", "origin_y", "destination_x", "destination_y", "departure_time", "success", "total_time_s",
            "route_distance_m", "access_distance_m", "egress_distance_m", "walk_time_s", "wait_time_s",
            "transfers", "rail_transfers", "intermodal_transfers", "other_transfers",
            "used_rail", "used_bus", "used_tram", "used_other"]
    if settings.objective_profile == 'pt_priorities':
        keep += ['in_vehicle_time_s', 'in_vehicle_rail_s', 'in_vehicle_bus_s', 'in_vehicle_tram_s', 'in_vehicle_other_s']
    reference = reference[keep]
    audit.update(sampled_trips=len(reference), respondents=int(reference.person_id.nunique()),
                 sampling="all eligible PT trips" if not settings.max_trips else "distance/split stratified SRS with inverse inclusion weights",
                 split_counts=reference.split.value_counts().to_dict(),
                 effective_sample_size_by_split={split: float(frame.weight.sum()**2 / np.square(frame.weight).sum())
                     for split, frame in reference.groupby("split")},
                 valid_observations={name: int(reference[name].notna().sum()) for name in keep if name.endswith(("_m", "_s"))},
                 nonzero_observations={name: int(reference[name].gt(0).sum()) for name in ("walk_time_s", "wait_time_s", "access_distance_m", "egress_distance_m")},
                 limitations=["2015 observations compared with the configured service-day schedule.",
                              "Stage clock gaps are rounded survey waiting proxies; negative/inconsistent gaps are missing.",
                              "Only domestic PT chains with walking access are fitted."])
    return reference, audit


def summarize_stages(group, modes):
    vehicle = np.array([mode != "walk" for mode in modes])
    positions = np.flatnonzero(vehicle)
    distance = group.rdist.to_numpy(dtype=float) * 1000
    distance[~np.isfinite(distance) | (distance < 0)] = np.nan
    start = group.f51100.to_numpy(dtype=float) * 60
    end = group.f51400.to_numpy(dtype=float) * 60
    duration = end - start
    good_time = np.isfinite(start).all() and np.isfinite(end).all() and (start >= 0).all() and (duration >= 0).all()
    gaps = start[1:] - end[:-1]
    wait = float(gaps.sum()) if good_time and (gaps >= 0).all() else np.nan
    total = lambda values: float(np.sum(values))  # A missing stage must not become a zero sum.
    rides = [modes[i] for i in positions]
    pairs = list(zip(rides, rides[1:]))
    return dict(route_distance_m=total(distance), access_distance_m=total(distance[:positions[0]]),
                in_vehicle_time_s=total(duration[vehicle]) if good_time else np.nan,
                **{'in_vehicle_'+mode+'_s': total(duration[np.array(modes) == mode]) if good_time else np.nan
                   for mode in ('rail','bus','tram','other')},
                egress_distance_m=total(distance[positions[-1] + 1:]),
                walk_time_s=total(duration[~vehicle]) if good_time else np.nan, wait_time_s=wait,
                transfers=len(rides)-1, rail_transfers=sum(a == b == "rail" for a, b in pairs),
                intermodal_transfers=sum((a == "rail") != (b == "rail") for a, b in pairs),
                other_transfers=sum(a != "rail" and b != "rail" for a, b in pairs),
                **{"used_" + mode: int(mode in rides) for mode in ("rail", "bus", "tram", "other")})


def validate(context):
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(Path(__file__).with_name("settings.py").read_bytes())
    folder = Path(context.config("data_path")) / "microcensus"
    for name in ("wege.csv", "etappen.csv", "zielpersonen.csv"):
        path = folder / name
        stat = path.stat()
        digest.update(f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()
