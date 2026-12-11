import numpy as np
import pandas as pd

CONFIDENCE_Z = 1.96  # ~95% CI assuming a normal distribution


def _with_totals(tpg_mofr):
    df = tpg_mofr.copy()
    df["tpg_total_mean"] = df["boardings_raw_mean"] + df["alightings_raw_mean"]
    df["tpg_total_var"]  = df["boardings_raw_std"] ** 2 + df["alightings_raw_std"] ** 2
    df["matsim_total"]   = df["boardings_matsim"] + df["alightings_matsim"]
    for event in ("boardings", "alightings"):
        df[f"{event}_ref_mean"] = df[f"{event}_raw_mean"]
        df[f"{event}_ref_var"]  = df[f"{event}_raw_std"] ** 2
    return df


# Boardings and alightings kept apart in the stop tables, next to their sum (tpg_mean, tpg_var, matsim_total)
SPLIT_COLUMNS = ["boardings_ref_mean", "boardings_ref_var", "boardings_matsim",
                 "alightings_ref_mean", "alightings_ref_var", "alightings_matsim"]


def _add_confidence_interval(df, mean_col = "tpg_mean", var_col = "tpg_var"):
    df["tpg_std"] = np.sqrt(df[var_col].clip(lower = 0))
    df["tpg_lo"]  = (df[mean_col] - CONFIDENCE_Z * df["tpg_std"]).clip(lower = 0)
    df["tpg_hi"]  = df[mean_col] + CONFIDENCE_Z * df["tpg_std"]
    return df


def compute_matsim_pct_of_mean(matsim, mean):
    matsim = np.asarray(matsim, dtype = float)
    mean   = np.asarray(mean, dtype = float)
    denom  = np.maximum(mean, 1.0)

    return 100 * matsim / denom


def filter_active_stops(tpg_mofr, min_avg_events = 10, min_active_hours = 6):
    df = _with_totals(tpg_mofr)

    stop_hour_mean = df.groupby(["gtfs_code", "hour"])["tpg_total_mean"].sum()
    active_hours   = (stop_hour_mean > min_avg_events).groupby("gtfs_code").sum()
    active_stops   = active_hours[active_hours >= min_active_hours].index

    return tpg_mofr[tpg_mofr["gtfs_code"].isin(active_stops)]


def build_stop_hour_table(tpg_mofr, gtfs_stops, stops_in_perimeter):
    """One row per stop and hour; per stop, submode and hour when tpg_mofr has a submode column."""
    df = _with_totals(tpg_mofr)
    df = df[df["gtfs_code"].isin(stops_in_perimeter)]

    keys = ["gtfs_code"] + (["submode"] if "submode" in df.columns else [])

    grouped = df.groupby(keys + ["stop_name", "hour"], as_index = False).agg(
        tpg_mean     = ("tpg_total_mean", "sum"),
        tpg_var      = ("tpg_total_var", "sum"),
        matsim_total = ("matsim_total", "sum"),
        **{c: (c, "sum") for c in SPLIT_COLUMNS},
    )

    coords           = gtfs_stops[["stop_id", "stop_lat", "stop_lon"]].drop_duplicates("stop_id").copy()
    coords["stop_x"] = gtfs_stops.geometry.x  
    coords["stop_y"] = gtfs_stops.geometry.y

    stop_info = grouped[keys + ["stop_name"]].drop_duplicates(keys).merge(
        coords, left_on = "gtfs_code", right_on = "stop_id", how = "left"
    )

    full_index = pd.MultiIndex.from_frame(
        stop_info[keys].merge(pd.DataFrame({"hour": range(24)}), how = "cross")
    )

    grouped = grouped.set_index(keys + ["hour"]).reindex(full_index).drop(columns = "stop_name").reset_index()
    grouped = grouped.fillna({c: 0 for c in ["tpg_mean", "tpg_var", "matsim_total"] + SPLIT_COLUMNS})
    grouped = grouped.merge(stop_info, on = keys, how = "left")

    grouped = _add_confidence_interval(grouped)
    grouped["pct_of_mean"] = compute_matsim_pct_of_mean(grouped["matsim_total"], grouped["tpg_mean"])

    return grouped


def build_full_day_table(stop_hour_df):
    keys    = ["gtfs_code"] + (["submode"] if "submode" in stop_hour_df.columns else [])
    grouped = stop_hour_df.groupby(keys + ["stop_name", "stop_lat", "stop_lon", "stop_x", "stop_y"], as_index = False).agg(
        tpg_mean     = ("tpg_mean", "sum"),
        tpg_var      = ("tpg_var", "sum"),
        matsim_total = ("matsim_total", "sum"),
        **{c: (c, "sum") for c in SPLIT_COLUMNS},
    )

    grouped = _add_confidence_interval(grouped)
    grouped["pct_of_mean"] = compute_matsim_pct_of_mean(grouped["matsim_total"], grouped["tpg_mean"])

    return grouped


def build_global_hourly_split_table(tpg_mofr, stops_in_perimeter):
    """Perimeter-wide hourly table with the boardings and the alightings kept apart: one row per hour and event."""
    df = tpg_mofr[tpg_mofr["gtfs_code"].isin(stops_in_perimeter)]

    tables = []
    for event in ["boardings", "alightings"]:
        grouped = df.assign(
            tpg_mean     = df[f"{event}_raw_mean"],
            tpg_var      = df[f"{event}_raw_std"] ** 2,
            matsim_total = df[f"{event}_matsim"],
        ).groupby("hour", as_index = False)[["tpg_mean", "tpg_var", "matsim_total"]].sum()

        grouped = grouped.set_index("hour").reindex(range(24), fill_value = 0).reset_index()
        grouped["event"] = event
        tables.append(_add_confidence_interval(grouped))

    return pd.concat(tables, ignore_index = True)
