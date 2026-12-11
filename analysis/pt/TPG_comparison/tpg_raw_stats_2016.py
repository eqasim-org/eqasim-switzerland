"""Processed TPG 2016 counts: the statistics over the working days (Monday to Friday) of the boardings and alightings
per stop, line, direction (_H / _R) and hour, from the raw daily counts of 2016 (data.txt), in the format of the 2024
ones (analysis.pt.TPG_comparison.tpg_raw_stats_2024). Run by the TPG comparisons with analysis.pt.tpg_rebuild_counts
when 2016 is in analysis.pt.tpg_dashboard_years (or is analysis.pt.tpg_year); they read the latest
tpg2016_agg_workday_<date>.csv of the processed folder.

The 2016 export is the one of 2024 with other names for the counts (Nb Montées Arrêt [Brut], Nb Descentes Arrêt [Brut])
and two more columns (Arrêt Code Didoc, Arrêt), not used. Its lines are the ones of the 2016 network: the stop comparison
holds, the line comparison only for the lines whose name and route have not changed since."""
import argparse
import datetime
import os

import pandas as pd

from analysis.pt.TPG_comparison import tpg_raw_stats_2024

# Public holidays of Geneva. They do not change the result: all the days from Monday to Friday are working days
# (tpg_raw_stats_2024.WORKDAY_TYPES), the holidays only have their own label in the log.
_BANK_HOLIDAYS_2016 = pd.to_datetime([
    "01.01.2016",
    "25.03.2016",  # Good Friday
    "28.03.2016",  # Easter Monday
    "05.05.2016",  # Ascension
    "16.05.2016",  # Whit Monday
    "01.08.2016",
    "08.09.2016",  # Jeûne genevois
    "25.12.2016",
    "31.12.2016",
], format = "%d.%m.%Y")


def configure(context):
    context.config("data_path")

    context.config("analysis.pt.tpg_data",                  default = "Geneva_passenger_counts/TPG")
    context.config("analysis.pt.tpg_raw_counts_path_2016",  default = "Geneva_passenger_counts/TPG/raw/2016/data.txt")
    context.config("analysis.pt.tpg_processed_counts_path", default = "Geneva_passenger_counts/TPG/processed")


def execute(context):

    # Aggregate the raw counts of the working days.

    data_path = context.config("data_path")
    result = aggregate_workday_stats(
        os.path.join(data_path, context.config("analysis.pt.tpg_raw_counts_path_2016")),
        os.path.join(data_path, context.config("analysis.pt.tpg_data")),
    )

    # Write them where the comparisons read the latest tpg2016_agg_workday_<date>.csv.

    path = os.path.join(data_path, context.config("analysis.pt.tpg_processed_counts_path"), f"tpg2016_agg_workday_{datetime.date.today():%Y%m%d}.csv")
    result.to_csv(path, index = False)
    print(f"Wrote {path} ({result.shape[0]} rows)")

    return dict(done = True, path = path)


def aggregate_workday_stats(raw_counts_path, tpg_data_path):
    return tpg_raw_stats_2024.aggregate_workday_stats(raw_counts_path, tpg_data_path, bank_holidays = _BANK_HOLIDAYS_2016, school_holidays = ())


def main():
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-counts-path", required = True, help = "Path to TPG's raw 2016 daily passenger counts (data.txt)")
    parser.add_argument("--tpg-data-path", required = True, help = "Path to the Geneva_passenger_counts/TPG folder (crosswalk files in TPG_stops_info)")
    parser.add_argument("--out", required = True, help = "Where to write tpg2016_agg_workday_<date>.csv (the processed counts folder)")
    args = parser.parse_args()

    result = aggregate_workday_stats(args.raw_counts_path, args.tpg_data_path)
    result.to_csv(args.out, index = False)
    print(f"Wrote {args.out} ({result.shape[0]} rows)")


if __name__ == "__main__":
    main()
