import data.gtfs.utils as gtfs
import datetime
import os
import re
import zipfile
import pandas as pd
import logging
from matsim.config.tools import parse_boolean
from data.gtfs.sources import get_input_files, is_swiss_feed, selected_inputs, source_signatures

logger = logging.getLogger("synpp")

# Deflate level of merged-gtfs-<date>.zip (the default of zlib). On the stop times of the Swiss feed, level 1 is
# about 3.5 times faster but its ZIP is about 1.6 times larger: about half a minute for the whole feed at level 6.
ZIP_COMPRESSION_LEVEL = 6

"""
This file reads GTFS schedule.

The steps mirror the standalone merge script (merge_gtfs.py): every feed is cleaned, the trips that
a block_id splits between agencies are merged, the Swiss consolidated feed and the standalone SNCF
feed (if both are present) are made consistent with each other, then the feeds are merged: the trains
published twice, or in part by one feed and whole by the other, are removed, the stations listed by several
feeds take one name (of the Swiss feed in Switzerland, of the French feed in France), and they are bridged.
"""

def configure(context):
    context.config("data_path")
    context.config("gtfs_name", default = "")
    context.config("gtfs_folder", default = "gtfs")
    context.config("gtfs_collapse_connection_stops", default = True)

    # Optional: keep only the services that are active on this date (YYYY-MM-DD) in every feed, e.g. to
    # build a "typical day" feed. Empty: keep all the services (pt2matsim then selects the day with gtfs_date).
    context.config("gtfs_filter_date", default = "")

    # The day selected by pt2matsim (YYYYMMDD), or a rule such as dayWithMostServices.
    context.config("gtfs_date", "dayWithMostServices")

    # The feeds without any trip on the scenario day (gtfs_filter_date, else gtfs_date if it is a date) have their
    # calendar moved by whole weeks so that one of their regular days with the same weekday falls on it (see
    # gtfs.align_feed_to_date). Lets feeds published for another period be used without changing the files.
    context.config("gtfs_align_dates", default = True)

    # Optional: the TPG own feed (one typical working day), which replaces the TPG lines (agency 881) of the Swiss feed.
    # A file name in gtfs_folder, or an absolute path; it is not read as one more feed. Empty: the Swiss feed is kept.
    context.config("gtfs_tpg_file", default = "gtfs_tpg_theorique_jour_ouvre.zip")
    # TPG lines of the Swiss feed that the TPG feed does not have and that are removed rather than kept (the airport
    # lines, at the request of TPG). Only used with gtfs_tpg_file.
    context.config("gtfs_tpg_removed_lines", default = ["A1", "A2", "A3", "A4", "A5", "A6"])

    # Agencies of the merged feed replaced by another one: {removed: replacement}. Their routes, trips and the stops only
    # they serve are removed when the replacement is in the feed. By default the copies of the French bus networks in the
    # Swiss feed that the French feeds have entirely: EVA'D, STAR'T, TAC, SIBRA (priced as data.pt_pricing.french_networks)
    # and Mobi'Vals (RDTAin in the Swiss feed). The other rides published twice are removed one by one on the scenario day
    # (gtfs.drop_duplicate_trips).
    context.config("gtfs_replaced_agencies", default = {"87_EVA": "EVAD", "87_BUT": "THONON:Network:1:LOC", "87_TAC": "1",
                                                        "87_RDT": "MOBIVALS:Network:1:LOC", "87_SIB": "SIBRA"})

    # Transfer times added between the stops closer than this without a rule (see gtfs.add_nearby_transfers). MATSim
    # lets the passengers walk between stops up to its beeline walk distance (transitRouter.maxBeelineWalkConnectionDistance,
    # 300 m): both should be the same. 0: no times added.
    context.config("gtfs_transfer_max_distance", default = 300.0)
    context.config("gtfs_transfer_walk_speed", default = 1.0) # m/s, with the detour factor below
    context.config("gtfs_transfer_detour_factor", default = 1.3)


def execute(context):

    # Resolve exactly the sources used by the cache validation.

    input_files, tpg_file = selected_inputs(context)
    filter_date = context.config("gtfs_filter_date")
    align_date = scenario_date(context) if context.config("gtfs_align_dates") else None

    collapse = parse_boolean(context.config("gtfs_collapse_connection_stops"), "gtfs_collapse_connection_stops")

    # Load feeds
    feeds = []
    for path in input_files:
        logger.info(path)
        feed = gtfs.read_feed(path)
        if collapse:
            feed = collapse_connection_stops(feed)
        feed = gtfs.clean_feed(feed)
        feed = gtfs.repair_backward_stop_times(feed) # e.g. a missing time written 00:00:00, refused by MATSim

        # This was fixed in pt2matsim, so we can remove one a new release (> 20.7) is available.
        feed = gtfs.despace_stop_ids(feed) # Necessary as MATSim does not like stops/links with spaces

        if align_date is not None:
            feed, _ = gtfs.align_feed_to_date(feed, align_date)

        if filter_date:
            feed = gtfs.filter_feed_to_date(feed, filter_date)

        feed = gtfs.merge_cross_agency_blocks(feed)
        feeds.append((path, feed))

    swiss_idx = next((i for i, (p, _) in enumerate(feeds) if is_swiss_feed(p)), None)

    # The TPG lines of the Swiss feed are replaced by the ones of the TPG own feed
    if tpg_file:
        if swiss_idx is None:
            raise RuntimeError("gtfs_tpg_file is set but there is no Swiss feed (file name with 'fp') to replace the TPG lines in")
        logger.info(f"Reading the TPG feed {tpg_file}")
        tpg_feed = gtfs.despace_stop_ids(gtfs.repair_backward_stop_times(gtfs.clean_feed(gtfs.read_feed(tpg_file))))
        swiss_feed = gtfs.replace_agency_lines(feeds[swiss_idx][1], tpg_feed, agency_id = "881", service_prefix = "TPG_",
                                               removed_lines = context.config("gtfs_tpg_removed_lines"))
        if filter_date:
            swiss_feed = gtfs.filter_feed_to_date(swiss_feed, filter_date)
        feeds[swiss_idx] = (feeds[swiss_idx][0], swiss_feed)

    # The Swiss consolidated feed (filename hint "fp") and the standalone
    # SNCF feed (identified by agency name, to tell it apart from other
    # French regional/bus feeds) are the two sides of the cross-border
    # split that merge_cross_agency_blocks() can't see, since block_id is
    # only meaningful within a single feed — see extend_swiss_trips_with_sncf().
    sncf_idx = next(
        (i for i, (p, f) in enumerate(feeds)
         if i != swiss_idx and "agency" in f
         and f["agency"]["agency_name"].astype(str).str.contains("SNCF VOYAGEURS", case = False, na = False).any()),
        None,
    )

    if swiss_idx is not None and sncf_idx is not None:
        swiss_feed, sncf_feed = gtfs.drop_duplicate_sncf_trips(feeds[swiss_idx][1], feeds[sncf_idx][1])
        swiss_feed, sncf_feed = gtfs.extend_swiss_trips_with_sncf(swiss_feed, sncf_feed)
        feeds[swiss_idx] = (feeds[swiss_idx][0], swiss_feed)
        feeds[sncf_idx] = (feeds[sncf_idx][0], sncf_feed)
    else:
        logger.info("extend_swiss_trips_with_sncf: could not identify both a Swiss and a standalone SNCF feed, skipping.")

    sources = [os.path.basename(path) for path, _ in feeds]
    ids_by_feed = {slot: [set(f[slot][column].astype(str)) if slot in f else set() for _, f in feeds]
                   for slot, column in (("routes", "route_id"), ("stops", "stop_id"))}
    feeds = [f for _, f in feeds]

    # The stops of the Swiss feed, whose names the stations in Switzerland listed by several feeds take, the others
    # taking the name of the French feed (merge_feeds() appends _m<k> to the ids of the k-th feed that an earlier feed
    # already has). Without a Swiss feed, no station is renamed.

    swiss_stops = set()
    if swiss_idx is not None:
        swiss_stops = {s for i in ids_by_feed["stops"][swiss_idx] for s in (i, f"{i}_m{swiss_idx + 1}")}

    # Merge feeds
    merged_feed = gtfs.merge_feeds(feeds) if len(feeds) > 1 else feeds[0]
    merged_feed = gtfs.drop_replaced_agencies(merged_feed, context.config("gtfs_replaced_agencies"))
    merged_feed = gtfs.drop_duplicate_trips(merged_feed, scenario_date(context))
    merged_feed = gtfs.drop_contained_trips(merged_feed, scenario_date(context))
    merged_feed = gtfs.rename_swiss_leman_routes(merged_feed)
    merged_feed = gtfs.unify_station_names(merged_feed, swiss_stops)
    transfers_feeds = _transfer_pairs(merged_feed)
    merged_feed = gtfs.bridge_cross_source_stations(merged_feed)
    transfers_bridged = merged_feed["transfers"].copy() if "transfers" in merged_feed else None
    merged_feed = gtfs.filter_long_transfers(merged_feed)
    merged_feed, transfers_manual = add_manual_transfers(merged_feed)
    transfers_nearby = set()
    if context.config("gtfs_transfer_max_distance") > 0:
        merged_feed, transfers_nearby = gtfs.add_nearby_transfers(
            merged_feed, max_distance_m = context.config("gtfs_transfer_max_distance"),
            walk_speed_m_s = context.config("gtfs_transfer_walk_speed"),
            detour_factor = context.config("gtfs_transfer_detour_factor"),
        )
    merged_feed = gtfs.fill_calendar_from_dates(merged_feed)
    merged_feed = gtfs.drop_unused_shapes(merged_feed)

    # Not used by pt2matsim: diagnostics of the merge (the source feed of the routes and stops, and where each transfer
    # comes from, shown by analysis.pt.transit_schedule.transfers)
    _write_diagnostics(context.path(), merged_feed, sources, ids_by_feed, transfers_feeds, transfers_bridged, transfers_manual, transfers_nearby)

    # Fix for pt2matsim (will be fixed after PR #173)
    # Order of week days must be fixed

    days = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    columns = [c for c in merged_feed["calendar"].columns if c not in days] + days
    merged_feed["calendar"] = merged_feed["calendar"][columns]

    # Write feed: as files for pt2matsim and the other stages (output/), and as a compressed ZIP to share or reuse

    output_path = "%s/output" % context.path()
    gtfs.write_feed(merged_feed, output_path)
    zip_path = write_zip(output_path, context.path())

    # Return the merged feed (the other stages read the files of output/ with context.path)

    return zip_path


def collapse_connection_stops(feed):
    """Fold virtual Connexion calls into the physical call at the same place and time.

    Check this before merging feeds or unifying stop names. Never infer aliases from
    coordinates alone. Keep ambiguous aliases intact so their transfers still work.
    """
    stops, times = feed["stops"], feed["stop_times"]
    if "stop_name" not in stops:
        return feed
    candidates = stops.loc[stops["stop_name"].astype("string").str.startswith("Connexion ", na = False)]
    if candidates.empty:
        return feed

    coords = dict(zip(stops["stop_id"].astype(str), zip(stops["stop_lat"], stops["stop_lon"])))
    aliases = {}
    for stop in candidates.itertuples():
        key = str(stop.stop_id)
        match = re.fullmatch(r"(.+)-\d+-\d+-CX", key)
        if match and all(pd.notna(x) for x in coords[key]) and coords.get(match[1]) == coords[key]:
            aliases[key] = match[1]
    if not aliases:
        return feed

    # Only sort trips with a candidate. Several Connexion calls can flank one real call.
    affected = times.loc[times["stop_id"].isin(aliases), "trip_id"]
    if affected.empty:
        return feed
    call = times.loc[times["trip_id"].isin(affected.unique()),
                     ["trip_id", "stop_sequence", "stop_id", "arrival_time", "departure_time"]].copy()
    call["stop_sequence"] = pd.to_numeric(call["stop_sequence"], errors = "raise")
    call = call.sort_values(["trip_id", "stop_sequence"], kind = "stable")
    virtual = call["stop_id"].isin(aliases)
    call["physical"] = call["stop_id"].replace(aliases)
    keys = call[["trip_id", "physical", "arrival_time", "departure_time"]]
    group = keys.ne(keys.shift()).fillna(True).any(axis = 1).cumsum()
    timed = call[["arrival_time", "departure_time"]].fillna("").ne("").all(axis = 1)
    paired = timed & ((~virtual).groupby(group).transform("sum") == 1)
    # A single GTFS transfer may cover many trips. Redirect an ID only if all its calls are paired.
    ambiguous = set(call.loc[virtual & ~paired, "stop_id"])
    remove = set(call.loc[virtual, "stop_id"]) - ambiguous - set(stops.get("parent_station", []))
    # Keep IDs referenced by translations, which may contain language-specific connection labels.
    if "translations" in feed and "record_id" in feed["translations"]:
        remove -= set(feed["translations"]["record_id"])
    if not remove:
        return feed

    replace = {alias: aliases[alias] for alias in remove}
    result = dict(feed)
    result["stop_times"] = times.loc[~times["stop_id"].isin(remove)]
    result["stops"] = stops.loc[~stops["stop_id"].isin(remove)]
    for table in ("transfers", "pathways"):
        if table in feed:
            rules = feed[table].copy()
            # Keep timed transfers (including trip-specific rules) but discard walking
            # connections between two IDs that now describe the very same platform.
            different = rules["from_stop_id"] != rules["to_stop_id"]
            for column in ("from_stop_id", "to_stop_id"):
                rules[column] = rules[column].replace(replace)
            collapsed = different & (rules["from_stop_id"] == rules["to_stop_id"])
            if table == "transfers":
                collapsed &= pd.to_numeric(rules["transfer_type"]) == 2
            result[table] = rules.loc[~collapsed].drop_duplicates()
    logger.info("Folded %d Connexion calls at %d virtual stops into physical calls, kept %d ambiguous IDs",
                len(times) - len(result["stop_times"]), len(remove), len(ambiguous))
    return result


def write_zip(output_path, folder):
    """The files of output_path compressed into folder/merged-gtfs-<YYYYMMDD>.zip, with the date of the build (as the
    feeds merged by hand, e.g. merged_gtfs_20261103.zip). Files are streamed from disk (the Swiss feed has several GB)
    into a temporary file renamed at the end, so that an interrupted run leaves no truncated ZIP."""
    for name in os.listdir(folder):
        if name.startswith("merged-gtfs-") and name.endswith(".zip"):
            os.remove(os.path.join(folder, name))

    zip_path = os.path.join(folder, "merged-gtfs-%s.zip" % datetime.date.today().strftime("%Y%m%d"))
    tmp_path = "%s.tmp%d" % (zip_path, os.getpid())
    logger.info(f"Writing GTFS data to {zip_path} ...")
    try:
        with zipfile.ZipFile(tmp_path, "w", compression = zipfile.ZIP_DEFLATED, compresslevel = ZIP_COMPRESSION_LEVEL) as archive:
            for name in sorted(os.listdir(output_path)):
                if name.endswith(".txt"):
                    archive.write(os.path.join(output_path, name), arcname = name)
        os.replace(tmp_path, zip_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    return zip_path


def scenario_date(context):
    """The day the feeds must run on: gtfs_filter_date, else gtfs_date if it is a date. None for a pt2matsim rule
    (dayWithMostServices, ...), which picks a day only after the merge."""
    for value in (context.config("gtfs_filter_date"), context.config("gtfs_date")):
        value = str(value or "").strip()
        if value:
            try:
                return pd.Timestamp(value)
            except ValueError:
                logger.info(f"gtfs_date {value} is not a date: the calendars of the feeds are not aligned")
                return None
    return None


# Transfer times set by hand, from all the stops (platforms) of a station to all the ones of another, by their base code
# (the stop id before ":"): (from code, to code, min_transfer_time in s, why). They replace the rules of the feeds, and
# gtfs.add_nearby_transfers does not change them. E.g. ("8501120", "8592052", 360, "Lausanne -> Lausanne, Grancy (m2)").
# The neighbouring stops without a rule get a time from add_nearby_transfers (Lausanne -> Grancy: the 300 s of the station
# to the m2 at Lausanne, gare, plus the walk to Grancy).
MANUAL_TRANSFERS = []


def add_manual_transfers(feed):
    """Adds the MANUAL_TRANSFERS (transfer_type 2), replacing the rules that already link the same stops."""
    if not MANUAL_TRANSFERS:
        return feed, set()

    stops = feed["stops"]
    stops = stops[pd.to_numeric(stops["location_type"], errors = "coerce").fillna(0) == 0] if "location_type" in stops.columns else stops
    stop_ids = stops["stop_id"].astype(str)
    base = stop_ids.str.split(":").str[0]

    rows = []
    for from_code, to_code, seconds, why in MANUAL_TRANSFERS:
        origins, destinations = stop_ids[base == from_code].tolist(), stop_ids[base == to_code].tolist()
        if not origins or not destinations:
            logger.warning(f"Manual transfer {why}: no stop with the code {from_code if not origins else to_code}, not added")
            continue
        rows += [{"from_stop_id": a, "to_stop_id": b, "transfer_type": 2, "min_transfer_time": seconds} for a in origins for b in destinations]
        logger.info(f"Manual transfer {why}: {seconds} s between {len(origins)} x {len(destinations)} stops")

    if not rows:
        return feed, set()

    manual = pd.DataFrame(rows)
    pairs = set(zip(manual["from_stop_id"], manual["to_stop_id"]))
    transfers = feed["transfers"] if "transfers" in feed else pd.DataFrame(columns = manual.columns)
    existing = list(zip(transfers["from_stop_id"].astype(str), transfers["to_stop_id"].astype(str)))
    replaced = sum(pair in pairs for pair in existing)
    if replaced:
        logger.info(f"  {replaced} existing rule(s) replaced")

    feed = dict(feed)
    feed["transfers"] = pd.concat([transfers[[pair not in pairs for pair in existing]], manual], ignore_index = True)
    return feed, pairs


def _transfer_pairs(feed):
    if "transfers" not in feed:
        return set()
    return set(zip(feed["transfers"]["from_stop_id"].astype(str), feed["transfers"]["to_stop_id"].astype(str)))


def _source_of_ids(final_ids, ids_by_feed, sources):
    """{final id: source file}. merge_feeds() appends _m<k> to the ids of the k-th feed (from 1) that an earlier feed
    already has."""
    result = {}
    for k, ids in enumerate(ids_by_feed):
        for id_ in ids:
            result.setdefault(id_, sources[k])
            result.setdefault(f"{id_}_m{k + 1}", sources[k])
    return {id_: result.get(id_, "") for id_ in final_ids}


def _write_diagnostics(path, feed, sources, ids_by_feed, transfers_feeds, transfers_bridged, transfers_manual = frozenset(),
                       transfers_nearby = frozenset()):
    folder = os.path.join(path, "diagnostics")
    os.makedirs(folder, exist_ok = True)

    for slot, column in (("routes", "route_id"), ("stops", "stop_id")):
        final_ids = feed[slot][column].astype(str).unique()
        source = _source_of_ids(final_ids, ids_by_feed[slot], sources)
        pd.DataFrame({column: list(source), "source": list(source.values())}).to_csv(
            os.path.join(folder, f"{slot}_sources.csv"), index = False)

    if transfers_bridged is not None:
        kept = _transfer_pairs(feed)
        columns = ["from_stop_id", "to_stop_id", "min_transfer_time"]
        transfers = transfers_bridged[columns].astype({"from_stop_id": str, "to_stop_id": str})
        added = set(transfers_manual) | set(transfers_nearby)
        if added:
            final = feed["transfers"][columns].astype({"from_stop_id": str, "to_stop_id": str})
            final = final[[pair in added for pair in zip(final["from_stop_id"], final["to_stop_id"])]]
            transfers = pd.concat([transfers, final]).drop_duplicates(["from_stop_id", "to_stop_id"], keep = "last")
        pairs = list(zip(transfers["from_stop_id"], transfers["to_stop_id"]))
        transfers = transfers.assign(
            rule = ["manual" if pair in transfers_manual else "nearby" if pair in transfers_nearby
                    else "feed" if pair in transfers_feeds else "bridge" for pair in pairs],
            kept = [pair in kept for pair in pairs],
        )
        transfers.to_csv(os.path.join(folder, "transfers.csv"), index = False)


def validate(context):
    return source_signatures(context)
