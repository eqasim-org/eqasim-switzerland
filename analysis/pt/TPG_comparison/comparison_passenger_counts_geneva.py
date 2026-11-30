import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
import stages
import tpg_data
from pt_data import PtData
from analysis import simulation_run

# The results of the TPG comparisons, in the MATSim output folder: the dashboard (all the years) and the results of all the
# years (SBB, Lemanis) in OUTPUT_FOLDER, the tables and figures of each year of the counts in OUTPUT_FOLDER/<year>
OUTPUT_FOLDER = "pt_comparison_tpg"

# The years whose raw counts have a stage (analysis.pt.TPG_comparison.tpg_raw_stats_<year>)
RAW_STATS_YEARS = (2016, 2024, 2025)


def configure(context):
    # The stops and routes are the ones of the GTFS of the simulation (the same stage as the comparison in Lausanne)
    context.stage("data.gtfs.cleaned")

    context.config("data_path")
    context.config("input_downsampling")
    simulation_run.configure_simulation_run(context)

    context.config("analysis.pt.tpg_processed_counts_path", default = "Geneva_passenger_counts/TPG/processed")
    context.config("analysis.pt.tpg_perimeter", default = "spatial/MMT/CMDP_Limites_WG84.shp")
    context.config("analysis.pt.tpg_data",      default = "Geneva_passenger_counts/TPG")
    context.config("analysis.pt.tpg_year",      default = 2025)
    # Years of the TPG counts offered on the dashboard (switched on the page), with analysis.pt.tpg_year: the years
    # whose processed counts are missing are left out
    context.config("analysis.pt.tpg_dashboard_years", default = [2024, 2025])

    # Rebuild the processed TPG counts of all the years of the dashboard from the raw ones first
    # (analysis.pt.TPG_comparison.tpg_raw_stats_<year>, several GB)
    context.config("analysis.pt.tpg_rebuild_counts", default = False)
    if context.config("analysis.pt.tpg_rebuild_counts"):
        for year in tpg_years(context):
            context.stage("analysis.pt.TPG_comparison.tpg_raw_stats_%d" % year)

    context.config("analysis.pt.min_stop_avg_events",   default = 10.0)
    context.config("analysis.pt.min_stop_active_hours", default = 6)
    context.config("analysis.pt.map_hour_start",        default = 6)
    context.config("analysis.pt.map_hour_end",          default = 22)
    context.config("analysis.pt.night_hours",           default = 5)
    context.config("analysis.pt.counts_source",         default = "auto")

    context.config("analysis.pt.stop_line_comparison", default = False)
    context.config("analysis.pt.stop", default = "Genève, gare Cornavin")
    context.config("analysis.pt.line", default = None)
    context.config("analysis.pt.stop_all_lines", default = None)
    context.config("analysis.pt.skip_global_comparison", default = False)

    context.config("specific_day_scenario", default = "workday")

    context.config("analysis.pt.include_sbb", default = True)
    context.config("analysis.pt.sbb_path",    default = "Geneva_passenger_counts/SBB/passagierfrequenz.csv")
    context.config("analysis.pt.sbb_year",    default = 2024)

    context.config("analysis.pt.include_lemanis",   default = True)
    context.config("analysis.pt.lemanis_year",      default = 2022)  # 2022 or 2024

    if context.config("analysis.pt.include_lemanis") and context.config("analysis.pt.lemanis_year") == 2024:
        context.config("analysis.pt.lemanis_path_2024", default = "Geneva_passenger_counts/Lemanis/2024")

    elif context.config("analysis.pt.include_lemanis") and context.config("analysis.pt.lemanis_year") == 2022:
        context.config("analysis.pt.lemanis_path_2022", default = "Geneva_passenger_counts/Lemanis/2022")

def execute(context):
    data_path = context.config("data_path")

    matsim_output_folder = simulation_run.simulation_path(context)

    lemanis_year = context.config("analysis.pt.lemanis_year")
    lemanis_path = None
    if context.config("analysis.pt.include_lemanis"):
        lemanis_path = os.path.join(data_path, context.config(f"analysis.pt.lemanis_path_{lemanis_year}"))

    output_dir = run(
        gtfs_path                 = "%s/output" % context.path("data.gtfs.cleaned"),
        perimeter_shapefile       = os.path.join(data_path, context.config("analysis.pt.tpg_perimeter")),
        tpg_data_path             = os.path.join(data_path, context.config("analysis.pt.tpg_data")),
        matsim_output_folder      = matsim_output_folder,
        input_downsampling        = context.config("input_downsampling"),
        year                      = context.config("analysis.pt.tpg_year"),
        tpg_processed_counts_path = os.path.join(data_path, context.config("analysis.pt.tpg_processed_counts_path")),
        min_stop_avg_events       = context.config("analysis.pt.min_stop_avg_events"),
        min_stop_active_hours     = context.config("analysis.pt.min_stop_active_hours"),
        map_hour_start            = context.config("analysis.pt.map_hour_start"),
        map_hour_end              = context.config("analysis.pt.map_hour_end"),
        night_hours               = context.config("analysis.pt.night_hours"),
        include_lemanis           = context.config("analysis.pt.include_lemanis"),
        lemanis_year              = lemanis_year,
        lemanis_path              = lemanis_path,
        day_scenario              = context.config("specific_day_scenario"),
        sbb_path                  = (os.path.join(data_path, context.config("analysis.pt.sbb_path"))
                                     if context.config("analysis.pt.include_sbb") else None),
        sbb_year                  = context.config("analysis.pt.sbb_year"),
        stop_line_comparison      = context.config("analysis.pt.stop_line_comparison"),
        stop                      = context.config("analysis.pt.stop"),
        line                      = context.config("analysis.pt.line"),
        stop_all_lines            = context.config("analysis.pt.stop_all_lines"),
        skip_global_comparison    = context.config("analysis.pt.skip_global_comparison"),
        counts_source             = context.config("analysis.pt.counts_source"),
        dashboard_years           = context.config("analysis.pt.tpg_dashboard_years"),
    )

    return dict(done = True, path = output_dir)


def validate(context):
    # run again when another simulation is read (analysis.simulation_run: latest)
    return simulation_run.validation_token(context)


def tpg_years(context):
    """analysis.pt.tpg_year and the years of analysis.pt.tpg_dashboard_years, those with a raw counts stage."""
    years = {int(context.config("analysis.pt.tpg_year")), *(int(y) for y in context.config("analysis.pt.tpg_dashboard_years"))}
    return sorted(year for year in years if year in RAW_STATS_YEARS)



def run(gtfs_path, perimeter_shapefile, tpg_data_path, matsim_output_folder, input_downsampling,
        year = 2025, output_dir = None, tpg_processed_counts_path = None,
        min_stop_avg_events = 10.0, min_stop_active_hours = 6, map_hour_start = 6, map_hour_end = 22,
        night_hours = 5, include_lemanis = False, lemanis_year = 2022, lemanis_path = None, day_scenario = "workday",
        sbb_path = None, sbb_year = 2024,
        stop_line_comparison = False, stop = "Genève, gare Cornavin", line = None,
        use_schedule_stops = True, stop_all_lines = None, skip_global_comparison = False, counts_source = "auto",
        dashboard_years = ()):

    if include_lemanis and not lemanis_path:
        raise RuntimeError("include_lemanis is true but lemanis_path is not set")

    if not os.path.isdir(matsim_output_folder):
        raise FileNotFoundError(
            f"MATSim output not found at {matsim_output_folder} - has the simulation been run "
            "and the PT passenger counts been written to it?"
        )

    tpg_data.counts_source_available(matsim_output_folder, counts_source)

    cfg = Config(
        gtfs_path                 = gtfs_path,
        perimeter_shapefile       = perimeter_shapefile,
        tpg_data_path             = tpg_data_path,
        matsim_output_folder      = matsim_output_folder,
        processed_counts_path     = tpg_processed_counts_path or tpg_data_path,
        input_downsampling        = input_downsampling,
        min_stop_avg_events       = min_stop_avg_events,
        min_stop_active_hours     = min_stop_active_hours,
        map_hour_start            = map_hour_start,
        map_hour_end              = map_hour_end,
        night_hours               = night_hours,
        # the 2022 counts are compared by stop and period within the global comparison; the 2024 ones
        # (loads at the border) have their own stage below
        include_lemanis           = include_lemanis and lemanis_year == 2022,
        lemanis_year              = lemanis_year,
        lemanis_path              = lemanis_path,
        sbb_path                  = sbb_path,
        use_schedule_stops        = use_schedule_stops,
        counts_source             = counts_source,
    )

    data = PtData(cfg)  # GTFS, MATSim counts and schedule: read once for all the stages

    output_dir = output_dir or os.path.join(matsim_output_folder, OUTPUT_FOLDER)

    border_crossing_df = None
    if include_lemanis and lemanis_year == 2024:
        print(f"Running the Lemanis 2024 border crossing load comparison -> {output_dir}")
        border_crossing_df = stages.run_lemanis_border_crossing(data, output_dir, day = day_scenario)

    sbb_station_df = None
    if sbb_path:
        print(f"Running the SBB station passenger counts comparison -> {output_dir}")
        sbb_station_df = stages.run_sbb_stations(data, output_dir, year = sbb_year, day = day_scenario)

    if not skip_global_comparison:
        # each year of the dashboard: its tables in <output_dir>/<year>, its part of the dashboard in output_dir (the
        # transfers, MATSim only, once); the years without processed counts are left out, except the main one
        years = sorted({int(year), *(int(y) for y in dashboard_years)})
        for other in [int(year)] + [y for y in years if y != int(year)]:
            if other != int(year):
                try:
                    stages._resolve_tpg_stats_path(cfg.processed_counts_path, other)
                except FileNotFoundError:
                    print(f"WARNING no processed TPG {other} counts in {cfg.processed_counts_path}: TPG {other} left out of the dashboard")
                    continue
            year_dir = os.path.join(output_dir, str(other))
            print(f"Running global (perimeter-wide) PT comparison for {other} -> {year_dir} (dashboard in {output_dir})")
            stages.run_global_comparison(data, year_dir, other, border_crossing_df = border_crossing_df, sbb_station_df = sbb_station_df,
                                         dashboard_dir = output_dir, variant = str(other) if len(years) > 1 else None,
                                         transfers = other == int(year))

    if stop_line_comparison:
        if line is None:
            line = "1_H" if year in (2016, 2024) else "1"

        print(f"Running {year} stop/line PT comparison for stop={stop!r} line={line!r} -> {output_dir}/{year}")
        stages.run_stop_line_comparison(data, os.path.join(output_dir, str(year)), year, stop = stop, line = line)

    if stop_all_lines:
        print(f"Running all-lines passenger movements for stop {stop_all_lines!r} -> {output_dir}")
        stages.run_stop_all_lines(data, output_dir, stop = stop_all_lines)

    return output_dir




def main(argv = None):
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matsim-output", required = True,
                        help = "MATSim output folder containing pt_passenger_counts.csv.gz or output_events.xml.gz")
    parser.add_argument("--counts-source", default = "auto", choices = tpg_data.COUNTS_SOURCES,
                        help = "file: pt_passenger_counts.csv.gz, events: count the passengers in output_events.xml.gz, "
                               "auto: the file if it exists")
    parser.add_argument("--gtfs", required = True, help = "GTFS of the simulated schedule: output folder of data.gtfs.cleaned (or a zip)")
    parser.add_argument("--perimeter", required = True, help = "Shapefile of the Geneva perimeter")
    parser.add_argument("--tpg-data", required = True, help = "Folder with the TPG data (stops info, line routes ...)")
    parser.add_argument("--input-downsampling", type = float, required = True,
                        help = "Sample rate of the simulated population (counts are divided by it)")
    parser.add_argument("--tpg-processed-counts", default = None,
                        help = "Folder with tpg<year>_agg_workday_*.csv (default: --tpg-data)")
    parser.add_argument("--year", type = int, default = 2025)
    parser.add_argument("--dashboard-years", type = int, nargs = "*", default = [2024, 2025],
                        help = "Years of the TPG counts offered on the dashboard, with --year (missing ones are left out)")
    parser.add_argument("--output-dir", default = None,
                        help = "Where to write the results (default: <matsim-output>/pt_comparison_tpg, a subfolder per year)")
    parser.add_argument("--min-stop-avg-events", type = float, default = 10.0)
    parser.add_argument("--min-stop-active-hours", type = int, default = 6)
    parser.add_argument("--map-hour-start", type = int, default = 6)
    parser.add_argument("--map-hour-end", type = int, default = 22)
    parser.add_argument("--night-hours", type = int, default = 5,
                        help = "The MATSim counts of the hours 0 to N-1 are replaced by the ones of the hours 24 to 24+N-1")
    parser.add_argument("--lemanis-path", default = None,
                        help = "Folder with the Lemanis counts of --lemanis-year; if given, Léman Express is included")
    parser.add_argument("--lemanis-year", type = int, default = 2022, choices = [2022, 2024])
    parser.add_argument("--sbb-path", default = None, help = "SBB passagierfrequenz.csv: station counts are added to the map")
    parser.add_argument("--sbb-year", type = int, default = 2024)
    parser.add_argument("--day-scenario", default = "workday",
                        help = "workday, weekend or a day name (Monday ...): days of the Lemanis 2024 loads")
    parser.add_argument("--no-schedule-stops", action = "store_true",
                        help = "Only use the stops of the GTFS. By default the stops of the simulated schedule "
                               "that the GTFS does not know (e.g. the French Leman Express stops) are added")
    parser.add_argument("--stop-line-comparison", action = "store_true")
    parser.add_argument("--stop-all-lines", default = None,
                        help = "Plot the MATSim boardings/alightings of all lines at this stop (e.g. Annemasse) over the day")
    parser.add_argument("--skip-global-comparison", action = "store_true",
                        help = "Skip the perimeter-wide TPG comparison (e.g. to only run --stop-all-lines)")
    parser.add_argument("--stop", default = "Genève, gare Cornavin")
    parser.add_argument("--line", default = None, help = "Default: 1_H for 2024, 1 otherwise")
    args = parser.parse_args(argv)

    output_dir = run(
        gtfs_path = args.gtfs, perimeter_shapefile = args.perimeter, tpg_data_path = args.tpg_data,
        matsim_output_folder = args.matsim_output, input_downsampling = args.input_downsampling,
        year = args.year, output_dir = args.output_dir, tpg_processed_counts_path = args.tpg_processed_counts,
        min_stop_avg_events = args.min_stop_avg_events, min_stop_active_hours = args.min_stop_active_hours,
        map_hour_start = args.map_hour_start, map_hour_end = args.map_hour_end, night_hours = args.night_hours,
        include_lemanis = args.lemanis_path is not None, lemanis_year = args.lemanis_year, lemanis_path = args.lemanis_path, day_scenario = args.day_scenario,
        sbb_path = args.sbb_path, sbb_year = args.sbb_year,
        stop_line_comparison = args.stop_line_comparison, stop = args.stop, line = args.line,
        use_schedule_stops = not args.no_schedule_stops,
        stop_all_lines = args.stop_all_lines, skip_global_comparison = args.skip_global_comparison,
        counts_source = args.counts_source, dashboard_years = args.dashboard_years,
    )
    print("Results written to", output_dir)


if __name__ == "__main__":
    main()
