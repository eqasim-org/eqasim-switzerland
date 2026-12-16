"""Build the shared penalties regions for network preparation and eqasim."""
import sqlite3
from pathlib import Path

from calibration.road_regions import tools


def configure(context):
    context.config("cross_border_exclude_shapefiles", None)
    context.config("include_external_population", True)
    context.config("network_regions.penalties_file", None)


def execute(context):

    # Read a supplied table or build the embedded region defaults.

    source = context.config("network_regions.penalties_file")
    table = tools.read(source, "penalties") if source else defaults(context)
    tools.validate_table(table, "penalties")

    # Write a local GeoPackage shared by network preparation and simulation.

    target = Path(context.path()) / "penalties_regions.gpkg"
    table.to_file(target, layer="regions", driver="GPKG", index=False)
    copy_v2_model(source, target)

    # Return the complete table path.

    return str(target)


def defaults(context):
    """Attach the embedded initial values and bounds to the named polygons."""
    regions = tools.read_embedded_table(DEFAULT_REGIONS)
    values = tools.read_embedded_table(DEFAULT_VALUES).set_index("name")
    table = tools.build_regions(context, regions, values.index)
    for road in tools.ROADS:
        for suffix in ("", "_min", "_max"):
            column = road + suffix
            table[column] = table.name.map(values[column])
    # V2 reads global road/centre effects and per-road regional offsets. V1 ignores
    # these metadata columns; zero coefficients leave the initial penalties neutral.
    table["v2_city_center"] = 0.0
    for road in tools.ROADS:
        for prefix in ("v2_road_", "v2_region_offset_", "v2_fallback_"):
            table[prefix + road] = 0.0
    return table


def copy_v2_model(source, target):
    """Preserve Java's embedded model when converting supplied region tables."""
    uri = "https://eqasim.org/network-parameters/penalty-model/v1"
    if source is None:
        model = None
    elif Path(source).suffix.lower() in {".parquet", ".geoparquet"}:
        import pyarrow.parquet as pq
        model = (pq.read_metadata(source).metadata or {}).get(b"eqasim:penaltyModel")
        model = model.decode("utf-8") if model else None
    else:
        with sqlite3.connect(Path(source).resolve().as_uri() + "?mode=ro", uri=True) as connection:
            exists = connection.execute("SELECT 1 FROM sqlite_master WHERE name='gpkg_metadata'").fetchone()
            row = connection.execute("SELECT metadata FROM gpkg_metadata WHERE md_standard_uri=?", (uri,)).fetchone() if exists else None
            model = row[0] if row else None
    with sqlite3.connect(target) as connection:
        # A debug rerun can overwrite a layer while retaining dataset metadata.
        exists = connection.execute("SELECT 1 FROM sqlite_master WHERE name='gpkg_metadata'").fetchone()
        if exists:
            refs = connection.execute("SELECT 1 FROM sqlite_master WHERE name='gpkg_metadata_reference'").fetchone()
            if refs:
                connection.execute("DELETE FROM gpkg_metadata_reference WHERE md_file_id IN "
                    "(SELECT id FROM gpkg_metadata WHERE md_standard_uri=?)", (uri,))
            connection.execute("DELETE FROM gpkg_metadata WHERE md_standard_uri=?", (uri,))
        if model is None:
            return
        connection.execute("CREATE TABLE IF NOT EXISTS gpkg_metadata (id INTEGER PRIMARY KEY, "
            "md_scope TEXT NOT NULL DEFAULT 'dataset', md_standard_uri TEXT NOT NULL, "
            "mime_type TEXT NOT NULL DEFAULT 'text/xml', metadata TEXT NOT NULL)")
        connection.execute("CREATE TABLE IF NOT EXISTS gpkg_metadata_reference ("
            "reference_scope TEXT NOT NULL, table_name TEXT, column_name TEXT, row_id_value INTEGER, "
            "timestamp DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), "
            "md_file_id INTEGER NOT NULL, md_parent_id INTEGER)")
        connection.execute("CREATE TABLE IF NOT EXISTS gpkg_extensions (table_name TEXT, column_name TEXT, "
            "extension_name TEXT NOT NULL, definition TEXT NOT NULL, scope TEXT NOT NULL)")
        for table in ("gpkg_metadata", "gpkg_metadata_reference"):
            connection.execute("INSERT INTO gpkg_extensions(table_name,column_name,extension_name,definition,scope) "
                "SELECT ?,NULL,'gpkg_metadata','http://www.geopackage.org/spec/#extension_metadata','read-write' "
                "WHERE NOT EXISTS (SELECT 1 FROM gpkg_extensions WHERE table_name=? AND extension_name='gpkg_metadata')",
                (table, table))
        identifier = connection.execute("INSERT INTO gpkg_metadata(md_scope,md_standard_uri,mime_type,metadata) "
                           "VALUES ('dataset',?,'application/json',?)", (uri, model)).lastrowid
        connection.execute("INSERT INTO gpkg_metadata_reference(reference_scope,md_file_id) VALUES ('geopackage',?)",
                           (identifier,))


def validate(context):
    return tools.fingerprint(context, "penalties", __file__)


# Built-in polygons in WGS84 (longitude, latitude); DEFAULT_VALUES sets their order.
DEFAULT_REGIONS = """
WKT,nom,description
"POLYGON ((6.2433552 46.3033983, 6.2473252 46.3596963, 6.3758652 46.4142593, 6.6248428 46.4669706, 6.7119539 46.4736943, 6.7359422 46.5144334, 6.6899369 46.540983, 6.660844 46.5654114, 6.6092026 46.5809203, 6.5589249 46.5756388, 6.5201981 46.5446669, 6.3872636 46.5004446, 6.2737611 46.4481443, 6.1923935 46.3962671, 6.1666381 46.3668324, 6.1018187 46.285276, 6.12489 46.2526193, 6.1023681 46.2385634, 6.0880858 46.2465415, 6.0677611 46.2427426, 6.0628173 46.2476812, 6.0463378 46.232864, 6.0326049 46.2389433, 5.9732787 46.2134817, 5.9666869 46.1959938, 5.9864087 46.1815968, 5.9605909 46.1462144, 5.9671827 46.1382217, 5.956059 46.133654, 5.9566083 46.1294665, 5.9783063 46.1334636, 5.9821515 46.14336, 6.0354352 46.1355572, 6.0538373 46.151352, 6.1348045 46.1403315, 6.1880882 46.1669684, 6.1856162 46.1791409, 6.2325828 46.2055689, 6.2504963 46.2069231, 6.2927937 46.2228874, 6.3087238 46.2422664, 6.3065266 46.2567012, 6.2944416 46.2642969, 6.2801594 46.2536626, 6.2642292 46.2498641, 6.2493977 46.2654362, 6.237862 46.2768276, 6.2439045 46.2851798, 6.2521442 46.2889758, 6.2521442 46.295808, 6.2433552 46.3033983))",GenevaLausanneRegion,
"POLYGON ((6.9058383 46.4469953, 6.6585 46.2726269, 6.6310342 45.8495359, 7.1693643 45.692439, 7.6692422 45.7116208, 8.1910928 45.8801373, 8.6799844 45.7346303, 9.0645059 45.7921127, 9.4050821 46.0290783, 9.7676309 46.0138207, 10.3663858 46.1814224, 10.8223184 46.5453311, 10.8442911 46.9218258, 10.3993448 47.0155388, 9.8115762 47.3515468, 9.536918 47.3515468, 9.2128213 47.2882416, 8.9271768 47.1651383, 8.6635049 47.0604628, 8.3738864 46.9143052, 8.060776 46.8354483, 7.8218234 46.7828126, 7.749039 46.7273014, 7.6240695 46.6990535, 7.5210727 46.742361, 7.4112094 46.7254187, 7.2931064 46.6896342, 7.1461642 46.6349701, 6.9772494 46.5717547, 6.9058383 46.4469953))",Alpes,
"POLYGON ((6.6893147 46.5005761, 6.6912373 46.5024194, 6.6931942 46.5055269, 6.6911368 46.5078727, 6.6868902 46.5104202, 6.6820149 46.5122305, 6.6771741 46.5142151, 6.6717496 46.5203341, 6.6685567 46.5216098, 6.6628575 46.525413, 6.6507609 46.5277978, 6.6471216 46.5286717, 6.626355 46.5351853, 6.6147507 46.5404281, 6.5989484 46.5449145, 6.5839372 46.5515853, 6.5763063 46.5503452, 6.573098 46.5502658, 6.5699757 46.5430143, 6.5719555 46.5379574, 6.5701899 46.5356163, 6.5762495 46.505744, 6.6893147 46.5005761))",Lausanne,
"POLYGON ((6.1782782 46.2213949, 6.1619765 46.2434601, 6.143025 46.2464042, 6.1305281 46.2418454, 6.1127722 46.2289955, 6.1041205 46.2183543, 6.0935462 46.2111324, 6.0879328 46.193608, 6.1071417 46.1836612, 6.121012 46.1683513, 6.1365302 46.1612178, 6.154383 46.1629299, 6.1696265 46.1718701, 6.1758063 46.1786218, 6.1895392 46.1880347, 6.1959937 46.2046698, 6.1898139 46.2136982, 6.1782782 46.2213949))",Geneva,
"POLYGON ((8.5377774 47.3569697, 8.5594299 47.3612023, 8.5662964 47.3703178, 8.5695413 47.3788967, 8.5593097 47.3853828, 8.5491216 47.3952436, 8.5401653 47.3968154, 8.538955 47.3982126, 8.5326292 47.3973005, 8.526368 47.4010361, 8.5128401 47.4012053, 8.4979402 47.3910889, 8.5167206 47.3825933, 8.5217241 47.3802373, 8.518823 47.3765525, 8.5199085 47.3742727, 8.5262873 47.370085, 8.5250058 47.367109, 8.5245938 47.3606908, 8.528027 47.3574348, 8.5377774 47.3569697))",Zurich,
"""

# Initial values from the completed RDA forced 10% run (200 iterations, December 2026).
# Final exported penalties, including sparse-group fallbacks, rounded to three decimals.
# Per-region bounds are retained for subsequent calibration.
# Later rows override earlier polygons, including France; global is the fallback.
# Penalties are fractions of freeflow travel time (0.15 means 15%).
DEFAULT_VALUES = """
name                ,motorway,motorway_min,motorway_max,primary,primary_min,primary_max,secondary,secondary_min,secondary_max,tertiary,tertiary_min,tertiary_max,residential,residential_min,residential_max
global              ,0.192   ,0.0         ,0.25        ,0.000  ,0.0        ,0.20       ,0.000    ,0.0          ,0.20         ,0.000   ,0.0         ,0.20        ,0.000      ,0.0            ,0.20
France              ,0.192   ,0.0         ,0.25        ,0.000  ,0.0        ,0.25       ,0.010    ,0.0          ,0.25         ,0.000   ,0.0         ,0.25        ,0.000      ,0.0            ,0.25
GenevaLausanneRegion,0.300   ,0.0         ,0.30        ,0.000  ,0.0        ,0.30       ,0.000    ,0.0          ,0.30         ,0.000   ,0.0         ,0.30        ,0.000      ,0.0            ,0.30
Alpes               ,0.000   ,0.0         ,0.25        ,0.000  ,0.0        ,0.25       ,0.000    ,0.0          ,0.25         ,0.000   ,0.0         ,0.25        ,0.000      ,0.0            ,0.25
Lausanne            ,0.000   ,0.0         ,0.35        ,0.350  ,0.0        ,0.35       ,0.000    ,0.0          ,0.35         ,0.000   ,0.0         ,0.35        ,0.000      ,0.0            ,0.35
Geneva              ,0.192   ,0.0         ,0.35        ,0.350  ,0.0        ,0.35       ,0.350    ,0.0          ,0.35         ,0.350   ,0.0         ,0.35        ,0.000      ,0.0            ,0.35
Zurich              ,0.192   ,0.0         ,0.35        ,0.350  ,0.0        ,0.35       ,0.346    ,0.0          ,0.35         ,0.175   ,0.0         ,0.35        ,0.000      ,0.0            ,0.35
"""
