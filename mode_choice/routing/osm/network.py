"""Prepare the Swiss OSM extract, adding Rhône-Alpes for external demand."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unicodedata import normalize

from scripts.monitoring import monitored
from mode_choice.defaults import Defaults


def configure(context):
    context.config("data_path")
    context.config("latest_osm_for_correction", Defaults.latest_osm_for_correction)
    context.config("osm_file", Defaults.osm_file)
    context.config("active_osm_external", Defaults.active_osm_external)


@monitored
def execute(context):

    # Merge both complete extracts when external demand is enabled.

    source = swiss_source(context)
    if context.config("active_osm_external"):
        exterior = rhone_alpes_source(context)
        target = Path(context.path()) / "switzerland-rhone-alpes.osm.pbf"
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            merge_prefer_swiss(source, exterior, target, Path(tmp))
        return str(target)

    # Reuse a PBF directly and convert older XML extracts in the stage cache.

    if source.suffix == ".pbf":
        return str(source)

    import osmium

    target = Path(context.path()) / "switzerland.osm.pbf"
    target.parent.mkdir(parents=True, exist_ok=True)
    with osmium.io.Reader(str(source)) as reader:
        with osmium.SimpleWriter(str(target), header=reader.header(), overwrite=True) as writer:
            osmium.apply(reader, writer)
    return str(target)


def validate(context):
    token = [file_signature(swiss_source(context))]
    if context.config("active_osm_external"):
        token.append(file_signature(rhone_alpes_source(context)))
    return token


def configure_network_dependency(context):
    external = context.config("active_osm_external", Defaults.active_osm_external)
    context.stage("mode_choice.routing.osm.network", config={"active_osm_external": True} if external else {},
                  alias="osm_network")


def rhone_alpes_source(context):
    configured = context.config("osm_file")
    files = configured if isinstance(configured, list) else [configured]
    root = Path(context.config("data_path")) / "osm"
    matches = set()
    for name in files:
        filename = normalize("NFKD", Path(name).name.lower()).encode("ascii", "ignore").decode("ascii")
        if "rhone-alpes" in filename.replace("_", "-").replace(" ", "-"):
            matches.add((root / name).resolve())
    if len(matches) != 1:
        raise ValueError("osm_file must contain exactly one Rhône-Alpes extract for external population routing")
    source = matches.pop()
    if not source.is_file():
        raise FileNotFoundError(f"Rhône-Alpes OSM extract unavailable: {source}")
    return source


def merge_prefer_swiss(swiss, exterior, target, temporary):
    import osmium

    # Find duplicate IDs before the native merge so Swiss objects win even
    # when the extracts have identical or missing OSM version metadata.
    tracker = osmium.IdTracker()
    ids = {"n": tracker.node_ids(), "w": tracker.way_ids(), "r": tracker.relation_ids()}
    with osmium.io.Reader(str(swiss), osmium.osm.NOTHING) as reader:
        bounds = reader.header().box()
    with osmium.io.Reader(str(exterior), osmium.osm.NOTHING) as reader:
        external_bounds = reader.header().box()
    has_bounds = bounds.valid() and external_bounds.valid()
    if has_bounds:
        bounds.extend(external_bounds)

    for item in osmium.FileProcessor(str(exterior)):
        ids[item.type_str()].set(item.id)

    for item in osmium.FileProcessor(str(swiss)).with_filter(tracker.id_filter()):
        ids[item.type_str()].unset(item.id)
    unique = temporary / "external-unique.osm.pbf"
    with osmium.SimpleWriter(str(unique)) as writer:
        osmium.apply(str(exterior), tracker.id_filter(), writer)

    merge = osmium.MergeInputReader()
    merge.add_file(str(unique))
    with osmium.io.Reader(str(swiss)) as reader:
        header = osmium.io.Header()
        if has_bounds:
            header.add_box(bounds)
        writer = osmium.io.Writer(str(target), header)
        try:
            merge.apply_to_reader(reader, writer)
        finally:
            writer.close()


def swiss_source(context):
    root = Path(context.config("data_path")) / "osm"
    latest = context.config("latest_osm_for_correction")
    if latest and (root / latest).is_file():
        return (root / latest).resolve()

    configured = context.config("osm_file")
    if isinstance(configured, list):
        swiss = [name for name in configured if "switzerland" in Path(name).name.lower()]
        if len(swiss) != 1:
            raise ValueError("osm_file must name exactly one Swiss extract when the correction extract is unavailable")
        configured = swiss[0]
    source = (root / configured).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Swiss OSM extract unavailable: {source}")
    return source


def file_signature(path):
    path = Path(path).resolve()
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns, stat.st_ino]
