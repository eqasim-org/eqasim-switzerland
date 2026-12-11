"""The MATSim run that the analyses read (PT comparisons and dashboards, count analyses).

analysis.simulation_run:
- "" (default): <output_path>/<output_id>/<simulation_directory>, as before;
- "latest": the simulation_output of the latest finished matsim.simulation.run of the working directory (the
  matsim.simulation.run__<hash>.cache whose <hash>.p, written by synpp when the stage ends, is the newest);
- a path: a matsim.simulation.run__<hash>.cache folder (its simulation_output) or a MATSim output folder.

A stage that reads the run returns validation_token(context) from its validate(context): synpp then runs it again when
another run becomes the latest one or when the run is written again, without depending on matsim.simulation.run (which
would run the simulation again after any change of its configuration).

The analyses write their results next to the simulation (e.g. <simulation>/pt_comparison_tpg): new folders, the
files of the run are left as they are."""
import glob
import os

OPTION = "analysis.simulation_run"
RUN_STAGE = "matsim.simulation.run"
EVENTS = ("output_events.xml.gz", "output_events.xml.zst")


def configure_simulation_run(context):
    context.config(OPTION, default = "")
    context.config("output_path")
    context.config("output_id")
    context.config("simulation_directory", default = "simulation_output")


def simulation_path(context, output_id = None):
    """The MATSim output folder to read. output_id (e.g. analysis.pt.line_comparison_output_id) wins over the option."""
    choice = str(context.config(OPTION) or "").strip()

    if output_id or not choice:
        return os.path.join(context.config("output_path"), output_id or context.config("output_id"), context.config("simulation_directory"))

    if choice == "latest":
        return latest_run(os.path.dirname(context.path()))

    path = os.path.abspath(os.path.expanduser(choice))
    return os.path.join(path, "simulation_output") if os.path.isdir(os.path.join(path, "simulation_output")) else path


def latest_run(working_directory):
    """simulation_output of the latest finished matsim.simulation.run of the working directory."""
    runs = []
    for marker in glob.glob(os.path.join(working_directory, f"{RUN_STAGE}__*.p")):
        output = os.path.join(marker[:-len(".p")] + ".cache", "simulation_output")
        if any(os.path.exists(os.path.join(output, name)) for name in EVENTS):
            runs.append((os.path.getmtime(marker), output))

    if not runs:
        raise FileNotFoundError(f"{OPTION}: latest, but no finished {RUN_STAGE} with output events in {working_directory}")

    return max(runs)[1]


def validation_token(context, output_id = None):
    """The run read and the time its events were written: changes when another run is read or the run is written again."""
    try:
        path = simulation_path(context, output_id)
    except FileNotFoundError as error:
        return f"missing: {error}"

    events = [os.path.join(path, name) for name in EVENTS if os.path.exists(os.path.join(path, name))]
    return f"{path}:{os.path.getmtime(events[0]) if events else 'no events'}"
