import hashlib
import logging
from pathlib import Path

from matsim.config.tools import parse_boolean
from matsim.scenario.network.utils import pt_link_report, schedule_transfers

logger = logging.getLogger("synpp")


def configure(context):
    context.config("pt_link_report", True)
    # Whether the PT routes mapped by pt2matsim are re-routed along the official line routes
    # (see matsim.scenario.network.corrected).
    if context.config("pt_route_correction", True):
        context.stage("matsim.scenario.network.corrected", alias = "pt_scenario")
    else:
        context.stage("matsim.scenario.network.mapped", alias = "pt_scenario")


def execute(context):
    """The network, schedule and vehicles used by the simulation.

    The schedule loses its minimal transfer times from or to stops that no route serves, on which SwissRailRaptor
    fails (see utils.schedule_transfers).
    """
    paths = dict(context.stage("pt_scenario"))
    schedule_path = "%s/transit_schedule.xml.gz" % context.path()

    removed, total = schedule_transfers.remove_unserved_transfers(paths["schedule"], schedule_path)
    logger.info("Removed %d of %d minimal transfer times from or to stops served by no route" % (removed, total))

    # Audit the schedule after any route corrections, without changing the simulation inputs.

    if parse_boolean(context.config("pt_link_report"), "pt_link_report"):
        folder = Path(context.path())
        count, conflicts = pt_link_report.write_reports(paths["network"], schedule_path, folder)
        logger.info("Flagged %d artificial links and %d stop pairs with timetable or shared-link conflicts in %s",
                    count, conflicts, folder)

    paths["schedule"] = schedule_path
    return paths


def validate(context):
    return hashlib.sha256(Path(pt_link_report.__file__).read_bytes()).hexdigest()
