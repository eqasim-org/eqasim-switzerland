"""The fares of the cars Région Haute-Savoie lines and of line 271, priced by origin and destination
(utils.gtfs_router.od_fares). The same as gtfs_router/haute_savoie.py of the Swiss PT explorer (keep the two in step).

Each line with a fare grid (Y02, Y21, Y22, Y51, Y62, Y63, 272) has a grid of its towns, the colour of each pair being
its fare class (cars_region_74/od_grid.csv of the pricing inputs, read from the fare sheets by scripts/extract_cars_region_74.py of
the Swiss PT explorer).
The other lines (Y03, Y04, Y13, Y81 to Y86, Y91 to Y94) have one price everywhere. The fare sheets of March 2026
(cars_region_haute_savoie_tarifs_MAJ-septembre_2026_<line>.pdf) give the prices, in EUR, converted at EUR_CHF:

- zones 1 to 4: 1.70, 4.00, 6.60, 8.90 EUR; the lines with one price: 1.70 EUR;
- 272 (Annecy - Cruseilles - Saint-Julien - Geneva) has its own: zones 1 to 5 1.60, 3.80, 6.40, 8.60, 11.30 EUR (zones 3
  to 5 also into Geneva, as Léman Pass "Parcours" tickets), the local zone 230 (Saint-Julien and around) 1.60 EUR. Its
  trips with Geneva in the Léman Pass zones 10 + 230 (the black cells) are that Léman Pass ticket, LEMAN_PASS_10_230 CHF
  (the Léman Pass is sold in CHF), and those within Geneva (Unireso) are priced as usual;
- the trips within Grand Annecy (the teal cells) are a ticket of the SIBRA network: its price (french_networks.SIBRA);
- the trips within Arlysère (Y51: Ugine, Marthod, Albertville) 1.40 EUR;
- under 10, on Y02, Y81 to Y86 and Y91 to Y94 only: 0.80 EUR in zone 1 and on the lines with one price, 2.00 EUR in
  zone 2. Under 6: free, as everywhere. The Déclic' price (under 26) and the 50 % with a disability card are not used.

Line 271 (Thonon - Douvaine - Geneva, Alpbus Fournier, LIT_271_Grille_tarifaire_2026.pdf) has a price for each pair of
towns (cars_region_74/od_prices_271.csv, also read by extract_cars_region_74.py): each pair is a fare class of
its own, with its junior price (under 16). Its trips to and from Geneva are the "Parcours" tickets of the Léman Pass;
Veigy - Geneva (Léman Pass zones 10 + 200) and the trips within Geneva are priced as usual.

Line 274 (Sallanches / Taninges - Nangy - Geneva airport, cars_region_haute_savoie_horaires_274_2025_2026.pdf, page 1)
has two small grids, one per branch (Taninges - ... - Nangy and Sallanches - Bonneville - Nangy), written here (GRID_274):
zones 1, 2, 4, 5 at 1.60, 3.80, 8.60, 11.30 EUR; no price between the two branches (priced as usual). Its trips to and
from Geneva are the Léman Pass "Parcours" tickets of the sheet, by town: Fillinges 4.60, Saint-Jeoire, Viuz-en-Sallaz
and Ville-en-Sallaz 6.00, Bonneville 6.40, Taninges and Mieussy 7.50, Sallanches 11.40 EUR; Nangy - Geneva (Léman Pass
zones 10 + 210) is priced as usual.

On the trips to and from Geneva of 272 and 274 (their label in Geneva: Line.geneva), the under 16 pay half price, as in
zone 10: their classes get a copy "<class>_geneva" with that child price. Their trips within France have no child price.

The prices are written to pricingDescription.xml (add_to_description), one <odFares> element per line, so that they can
be changed there as the other fares:

    <odFares line="Y02" ticket="Cars Région Y02" childAgeMax="9">
        <fareClass id="zone1" price="1.60" childPrice="0.75"/>
        <fareClass id="grand_annecy" price="1.88" ticket="SIBRA"/>
    </odFares>

and which pair of stops has which class to od_fares.csv and od_stops.csv (write_inputs, run by data.pt_pricing.pt_pricing).

The stops of a line are given the labels of its grid (write_inputs): a label is a
town (its commune, communes_france.gpkg), and some a stop of it ("MIEUSSY Les Vagnys"): a stop goes to the label of its
town whose stop names it has, else to the label of its town without stop names, else to the nearest label of its town.
A stop in no commune of the file (Savoie, Switzerland) goes to the nearest label placed by a point (Genève, Ugine...),
and a stop in no town of the grid to the nearest label; both within
MAX_LABEL_KM. 272 is also in the Swiss feed (agency 611, Alpbus Fournier): both copies get the labels; 271 is only there.
"""
import logging
import os
import re
import unicodedata
from dataclasses import dataclass, field

import geopandas as gpd
import numpy as np
import pandas as pd

from lxml import etree

from data.pt_pricing.french_networks import COMMUNE_SNAP_M, SIBRA, trip_stops
from utils.gtfs_router.od_fares import ANY, FARES_FILE, STOPS_FILE

logger = logging.getLogger("synpp")

EUR_CHF = 0.94          # as the prices of the French networks (data.pt_pricing.french_networks)
MAX_LABEL_KM = 8.0      # a stop in no town of the grid is given the nearest label only this close
AGENCY = "HAUTExSAVOIE:Network:1:LOC"
COPIES = {"272": ("611",), "271": ("611",), "274": ("804",)}   # the agencies of the Swiss feed that run a line (too)
GRID_FILE = os.path.join("cars_region_74", "od_grid.csv")
PRICES_271_FILE = os.path.join("cars_region_74", "od_prices_271.csv")


@dataclass(frozen = True)
class Label:
    """How the stops of a label of a grid are found: its commune (normalized name, _norm), the names of its
    stops (parts of them; empty: all the stops of the commune that no other label takes) and a point (lat, lon) for a
    label in no commune of the file."""
    commune: str = ""
    stops: tuple = ()
    point: tuple = None


@dataclass(frozen = True)
class Line:
    """A line: its fare classes and their prices in EUR (full, child or None; None: a price for each pair of labels, see
    PRICES_271_FILE), its labels (none: one price), its ticket name (default: "Cars Région <line>") and the highest age
    of the child price; grid: the class of each pair of labels, if it is not in od_grid.csv ({(a, b): class}, one way);
    geneva: the label of its stops in Geneva, whose trips have half price under child_age_max (see the module)."""
    prices: dict
    labels: dict = field(default_factory = dict)
    ticket: str = None
    child_age_max: int = 9
    grid: dict = None
    geneva: str = None


# The grids of 274 as on its sheet (checked symmetric), and its trips to Geneva by town
_TANINGES = ["Nangy", "Fillinges", "Viuz-en-Sallaz", "Ville-en-Sallaz", "Saint-Jeoire", "Mieussy", "Taninges"]
_TANINGES_ZONES = ["-111222", "1-11222", "1111122", "211-112", "2211112", "22211-1", "222221-"]
GRID_274 = {(a, b): f"zone{z}" for a, row in zip(_TANINGES, _TANINGES_ZONES) for b, z in zip(_TANINGES, row) if z != "-"}
GRID_274 |= {("Nangy", "Bonneville"): "zone2", ("Bonneville", "Sallanches"): "zone4", ("Nangy", "Sallanches"): "zone5"}
GRID_274 |= {(town, "Genève"): f"parcours{z}" for z, towns in ((1, ["Fillinges"]), (2, ["Saint-Jeoire", "Viuz-en-Sallaz", "Ville-en-Sallaz"]),
                                                            (3, ["Bonneville"]), (4, ["Taninges", "Mieussy"]), (5, ["Sallanches"])) for town in towns}


ZONES = {"zone1": (1.70, None), "zone2": (4.00, None), "zone3": (6.60, None), "zone4": (8.90, None)}
ZONES_CHILD = {"zone1": (1.70, 0.80), "zone2": (4.00, 2.00), "zone3": (6.60, None), "zone4": (8.90, None)}
FLAT, FLAT_CHILD = {"flat": (1.70, None)}, {"flat": (1.70, 0.80)}
GRAND_ANNECY = "grand_annecy"   # a SIBRA ticket
LEMAN_PASS, LEMAN_PASS_10_230 = "leman_pass", 4.60   # a Léman Pass ticket for zones 10 + 230 (CHF)


def _norm(text):
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def _town(label):
    """The commune of a label written as on the Y sheets: its words in capitals ("SAINT-JEOIRE Poste": SAINT-JEOIRE)."""
    words = label.split()
    town = []
    for w in words:
        if w.upper() != w or not re.search(r"[A-ZÀ-Ý]", w):
            break
        town.append(w)
    return Label(_norm(" ".join(town)), tuple(_norm(w) for w in [" ".join(words[len(town):])] if w))


def _labels(names, **special):
    """The Labels of a grid, from the labels as on the sheet, with those of special (by name) instead."""
    return {name: special.get(name, _town(name)) for name in names}


SAVOIE = {"ALBERTVILLE": Label(point = (45.6758, 6.3925)), "MARTHOD": Label(point = (45.7286, 6.3953)),
          "UGINE": Label(point = (45.7517, 6.4153))}
ARAVIS = ["LA CLUSAZ", "LE GRAND-BORNAND", "SAINT-JEAN-DE-SIXT", "LES-VILLARDS-SUR-THÔNES", "THÔNES", "THÔNES Morette / Thuy",
          "LA BALME-DE-THUY", "DINGY-SAINT-CLAIR", "ANNECY-LE-VIEUX", "ALEX", "MENTHON-SAINT-BERNARD", "VEYRIER-DU-LAC",
          "VEYRIER-DU-LAC Chavoires", "ANNECY Albigny", "ANNECY"]
ARAVIS_SPECIAL = {"THÔNES Morette / Thuy": Label("THONES", ("MORETTE", "THUY")),
                  "ANNECY-LE-VIEUX": Label("ANNECY", ("BUISSON", "TILLEULS", "ENTREEPARC"), (45.9196, 6.1428)),
                  "ANNECY Albigny": Label("ANNECY", ("ALBIGNY", "PETITPORT")),
                  "LES-VILLARDS-SUR-THÔNES": Label("LESVILLARDSSURTHONES")}

LINES = {
    "Y02": Line(ZONES_CHILD, _labels(
        ["SIXT-FER-A-CHEVAL", "SAMOËNS", "MORILLON", "VERCHAIX", "TANINGES", "MIEUSSY Les Vagnys", "MIEUSSY Matringes",
         "MIEUSSY Chef lieu", "MIEUSSY Ancienne gare", "SAINT-JEOIRE Pont du Risse", "SAINT-JEOIRE Trémercier",
         "SAINT-JEOIRE Poste", "LA TOUR Entreverges", "VILLE-EN-SALLAZ Café Duchosal", "VIUZ-EN-SALLAZ Office de tourisme",
         "VIUZ-EN-SALLAZ Brégny", "FILLINGES Pont de Fillinges", "BONNE Centre", "CRANVES-SALES La Bergue",
         "CRANVES-SALES Taninges", "VETRAZ-MONTHOUX Bas - Chapelle", "ANNEMASSE"],
        **{"VETRAZ-MONTHOUX Bas - Chapelle": Label("VETRAZMONTHOUX", ("CHAPELLE",))})),
    "Y21": Line(ZONES, _labels(["SEYSSEL", "DESINGY", "CLERMONT", "MENTHONNEX", "CHILLY", "SILLINGY", "EPAGNY METZ-TESSY", "ANNECY"],
                               MENTHONNEX = Label("MENTHONNEXSOUSCLERMONT"))),
    "Y22": Line(ZONES, _labels(
        ["VALSERHONE", "ELOISE", "CHÊNE-EN-SEMINE", "VANZY", "CHESSENAZ", "FRANGY", "MUSIEGES", "SALLENOVES", "MESIGNY",
         "LA BALME-DE-SILLINGY", "SILLINGY Collège", "SILLINGY Les Grands Champs", "EPAGNY METZ-TESSY", "ANNECY"])),
    "Y51": Line(ZONES | {"arlysere": (1.40, None)}, _labels(
        ["ALBERTVILLE", "MARTHOD", "UGINE", "VAL DE CHAISE", "SAINT-FERREOL", "FAVERGES-SEYTHENEX", "GIEZ", "DOUSSARD Gare",
         "LATHUILE", "DOUSSARD Bout du Lac", "DOUSSARD Bredannaz", "DUINGT", "SAINT-JORIOZ", "SEVRIER", "ANNECY"], **SAVOIE)),
    "Y62": Line(ZONES, _labels(ARAVIS, **ARAVIS_SPECIAL)),
    "Y63": Line(ZONES, _labels(ARAVIS, **ARAVIS_SPECIAL)),
    "272": Line({"zone1": (1.60, None), "zone2": (3.80, None), "zone3": (6.40, None), "zone4": (8.60, None),
                 "zone5": (11.30, None), "local_230": (1.60, None)}, {
        "Genève ou Saint-Julien Douane": Label("SAINTJULIENENGENEVOIS", ("DOUANE",), (46.1800, 6.1200)),
        "Saint-Julien sauf arrêt Douane": Label("SAINTJULIENENGENEVOIS"),
        "Neydens": Label("NEYDENS"), "Beaumont": Label("BEAUMONT"), "Présilly": Label("PRESILLY"),
        "Saint-Blaise": Label("SAINTBLAISE"), "Andilly": Label("ANDILLY"), "Copponex": Label("COPPONEX"),
        "Cruseilles": Label("CRUSEILLES"), "Allonzier": Label("ALLONZIERLACAILLE"), "Fillière": Label("FILLIERE"),
        "Annecy Pringy": Label("ANNECY", ("PRINGY",)), "Annecy": Label("ANNECY")},
        child_age_max = 15, geneva = "Genève ou Saint-Julien Douane"),
    "274": Line({"zone1": (1.60, None), "zone2": (3.80, None), "zone4": (8.60, None), "zone5": (11.30, None),
                 "parcours1": (4.60, None), "parcours2": (6.00, None), "parcours3": (6.40, None), "parcours4": (7.50, None),
                 "parcours5": (11.40, None)}, {
        "Nangy": Label("NANGY"), "Fillinges": Label("FILLINGES"), "Viuz-en-Sallaz": Label("VIUZENSALLAZ"),
        "Ville-en-Sallaz": Label("VILLEENSALLAZ"), "Saint-Jeoire": Label("SAINTJEOIRE"), "Mieussy": Label("MIEUSSY"),
        "Taninges": Label("TANINGES"), "Bonneville": Label("BONNEVILLE"), "Sallanches": Label("SALLANCHES"),
        "Genève": Label(point = (46.2150, 6.1600))}, child_age_max = 15, grid = GRID_274, geneva = "Genève"),
    "271": Line(None, {
        "Veigy": Label("VEIGYFONCENEX"), "Douvaine": Label("DOUVAINE"), "Massongy": Label("MASSONGY"), "Sciez": Label("SCIEZ"),
        "Margencel": Label("MARGENCEL"), "Thonon": Label("THONONLESBAINS"), "Messery": Label("MESSERY"),
        "Nernier": Label("NERNIER"), "Yvoire": Label("YVOIRE"), "Excenevex": Label("EXCENEVEX"),
        "Genève": Label(point = (46.2400, 6.1900))}, ticket = "Alpbus 271", child_age_max = 15),
    **{line: Line(FLAT) for line in ("Y03", "Y04", "Y13")},
    **{line: Line(FLAT_CHILD) for line in ("Y81", "Y82", "Y83", "Y84", "Y85", "Y86", "Y91", "Y92", "Y93", "Y94")},
}


def _chf(eur):
    return round(eur * EUR_CHF, 2) if eur is not None else None


def _pair(a, b):
    """The fare class of a pair of labels priced each on its own (271): the two labels in order, or one."""
    return a if a == b else " - ".join(sorted((a, b)))


def fares(inputs_folder):
    """The fares of the lines: (classes, cells). classes: {line: (ticket, child_age_max, [(class id, price CHF, child
    price CHF or None, ticket of the class or None)])}, the contents of the <odFares> elements; cells: the rows of
    od_fares.csv (line, from_label, to_label, fare_class), from the grids (od_grid.csv), the prices of 271
    (od_prices_271.csv) and one row "*" for the lines with one price, in inputs_folder. A class priced as usual
    (unireso) is left out."""
    grid = pd.read_csv(os.path.join(inputs_folder, GRID_FILE), dtype = str)
    prices_271 = pd.read_csv(os.path.join(inputs_folder, PRICES_271_FILE), dtype = {"from_label": str, "to_label": str})
    classes, cells = {}, []
    for line, spec in LINES.items():
        if spec.prices is None:   # a price for each pair
            own = {}
            for a, b, eur, child in zip(prices_271["from_label"], prices_271["to_label"], prices_271["price_eur"], prices_271["child_price_eur"]):
                own[_pair(a, b)] = (_chf(eur), _chf(child) if pd.notna(child) else None, None)
                cells.append((line, a, b, _pair(a, b)))
        else:
            own = {c: (_chf(eur), _chf(child), None) for c, (eur, child) in spec.prices.items()}
            if not spec.labels:
                cells.append((line, ANY, ANY, "flat"))
            else:
                if spec.grid is not None:   # written here, one way
                    pairs = spec.grid | {(b, a): c for (a, b), c in spec.grid.items()}
                    mine = pd.DataFrame([(line, a, b, c) for (a, b), c in pairs.items()], columns = ["line", "from_label", "to_label", "fare_class"])
                else:
                    mine = grid[grid["line"] == line]
                if not len(mine):
                    raise ValueError(f"{line}: no fare grid in {GRID_FILE} (extract_cars_region_74.py of the Swiss PT explorer)")
                used = set(mine["fare_class"])
                if GRAND_ANNECY in used:
                    own[GRAND_ANNECY] = (SIBRA.prices[0], None, SIBRA.name)
                if LEMAN_PASS in used:
                    own[LEMAN_PASS] = (LEMAN_PASS_10_230, None, "Léman Pass (Zone 10 + Zone 230)")
                mine = [(a, b, c) for a, b, c in zip(mine["from_label"], mine["to_label"], mine["fare_class"]) if c in own]
                if spec.geneva:   # to and from Geneva: half price under child_age_max (the classes of the line's prices)
                    to_geneva = {c for a, b, c in mine if spec.geneva in (a, b) and c in spec.prices}
                    for c in sorted(to_geneva):
                        price = own[c][0]
                        own[f"{c}_geneva"] = (price, round(price / 2, 2), None)
                    mine = [(a, b, f"{c}_geneva" if spec.geneva in (a, b) and c in to_geneva else c) for a, b, c in mine]
                    own = {c: v for c, v in own.items() if c in {c for _, _, c in mine}}
                cells += [(line, a, b, c) for a, b, c in mine]
        classes[line] = (spec.ticket or f"Cars Région {line}", spec.child_age_max,
                         [(c, price, child, ticket) for c, (price, child, ticket) in own.items()])
    return classes, pd.DataFrame(cells, columns = ["line", "from_label", "to_label", "fare_class"])


def add_to_description(pricing_path, classes):
    """Writes the fares (classes, see fares) to pricingDescription.xml as <odFares> elements, one per line, replacing
    those already there (eqasim-java reads only the elements it knows: these are left out of its prices)."""
    tree = etree.parse(pricing_path, etree.XMLParser(remove_blank_text = True))
    root = tree.getroot()
    for old in root.findall("odFares"):
        root.remove(old)
    for line, (ticket, child_age_max, rows) in classes.items():
        element = etree.SubElement(root, "odFares", line = line, ticket = ticket, childAgeMax = str(child_age_max))
        for class_id, price, child, own_ticket in rows:
            c = etree.SubElement(element, "fareClass", id = class_id, price = f"{price:.2f}")
            if child is not None:
                c.set("childPrice", f"{child:.2f}")
            if own_ticket:
                c.set("ticket", own_ticket)
    etree.indent(root, space = "    ")
    tree.write(pricing_path, encoding = "utf-8")


def line_stops(feed_path):
    """The stops of the routes of the lines: DataFrame route_id, line, stop_id (each served stop once). feed_path: the
    folder of the feed."""
    routes = pd.read_csv(f"{feed_path}/routes.txt", dtype = str, keep_default_na = False,
                         usecols = ["route_id", "agency_id", "route_short_name"])
    own = (routes["agency_id"] == AGENCY) & routes["route_short_name"].isin(LINES)
    copies = pd.Series(False, index = routes.index)
    for line, agencies in COPIES.items():
        copies |= (routes["route_short_name"] == line) & routes["agency_id"].isin(agencies)
    routes = routes[own | copies].rename(columns = {"route_short_name": "line"})
    trips = pd.read_csv(f"{feed_path}/trips.txt", dtype = str, usecols = ["route_id", "trip_id"])
    trips = trips[trips["route_id"].isin(routes["route_id"])]
    stop_times = trip_stops(feed_path, trips["trip_id"])
    served = stop_times.merge(trips, on = "trip_id")[["route_id", "stop_id"]].drop_duplicates()
    return served.merge(routes[["route_id", "line"]], on = "route_id")


def assign_labels(stops, labels):
    """The label of each stop of a line: stops (stop_id, stop_name, commune (normalized name, "" if none), x, y in
    LV95); labels: {label: Label}. Returns {stop_id: label} (the stops too far from any label are left out)."""
    def in_town(town, label):
        return bool(town) and town == label.commune

    found, points = {}, {}
    # the stops of the labels with stop names, and of the labels of a whole commune
    for row in stops.itertuples():
        name = _norm(row.stop_name)
        towns = [(n, l) for n, l in labels.items() if in_town(row.commune, l)]
        named = [n for n, l in towns if l.stops and any(s in name for s in l.stops)]
        whole = [n for n, l in towns if not l.stops]
        if named:
            found[row.stop_id] = named[0]
        elif whole:
            found[row.stop_id] = whole[0]
    # where each label is: its point, else the middle of its stops
    to_lv95 = lambda lat, lon: gpd.GeoSeries(gpd.points_from_xy([lon], [lat]), crs = 4326).to_crs(2056).iloc[0]
    for n, l in labels.items():
        if l.point is not None:
            p = to_lv95(*l.point)
            points[n] = (p.x, p.y)
        else:
            mine = stops[stops["stop_id"].map(found) == n]
            if len(mine):
                points[n] = (mine["x"].mean(), mine["y"].mean())
    # the others: the nearest label of their commune, else the nearest label within MAX_LABEL_KM
    for row in stops.itertuples():
        if row.stop_id in found:
            continue
        towns = [n for n, l in labels.items() if in_town(row.commune, l) and n in points]
        # a stop in no commune of the file (Switzerland, Savoie) goes to a label placed by its point (Genève...)
        placed = [n for n, l in labels.items() if l.point is not None] if not row.commune else []
        candidates = towns or placed or [n for n in labels if n in points]
        if not candidates:
            continue
        d, n = min((np.hypot(points[n][0] - row.x, points[n][1] - row.y), n) for n in candidates)
        if towns or d <= MAX_LABEL_KM * 1000:
            found[row.stop_id] = n
    return found


def stop_rows(feed_path, communes_path):
    """The rows of od_stops.csv: route_id, line, stop_id, label (ANY for the lines with one price)."""
    served = line_stops(feed_path)
    stops = pd.read_csv(f"{feed_path}/stops.txt", dtype = str, keep_default_na = False,
                        usecols = ["stop_id", "stop_name", "stop_lat", "stop_lon"])
    stops["stop_id"] = stops["stop_id"].str.strip()
    stops = stops[stops["stop_id"].isin(served["stop_id"])].drop_duplicates("stop_id")
    points = gpd.GeoDataFrame(stops, crs = 4326, geometry = gpd.points_from_xy(stops["stop_lon"].astype(float), stops["stop_lat"].astype(float))).to_crs(2056)
    communes = gpd.read_file(communes_path).to_crs(2056)[["name", "geometry"]]
    commune_of = gpd.sjoin(points, communes, predicate = "within").drop_duplicates("stop_id").set_index("stop_id")["name"]
    outside = points[~points["stop_id"].isin(commune_of.index)]
    near = gpd.sjoin_nearest(outside, communes, max_distance = COMMUNE_SNAP_M, distance_col = "distance_m")
    commune_of = pd.concat([commune_of, near.sort_values("distance_m").drop_duplicates("stop_id").set_index("stop_id")["name"]])
    points["commune"] = points["stop_id"].map(commune_of).fillna("").map(lambda c: _norm(c) if c else "")
    points["x"], points["y"] = points.geometry.x, points.geometry.y

    rows = []
    for (route_id, line), group in served.groupby(["route_id", "line"]):
        spec = LINES[line]
        mine = points[points["stop_id"].isin(group["stop_id"])]
        labels = {s: ANY for s in mine["stop_id"]} if not spec.labels else assign_labels(mine, spec.labels)
        missing = len(mine) - len(labels)
        unused = sorted(set(spec.labels) - set(labels.values())) if spec.labels else []
        logger.info(f"  {line} ({route_id}): {len(labels)} of {len(mine)} stops labelled"
                    + (f", {missing} too far from the grid" if missing else "")
                    + (f"; labels without a stop: {', '.join(unused)}" if unused else ""))
        rows += [{"route_id": route_id, "line": line, "stop_id": s, "label": label} for s, label in labels.items()]
    return pd.DataFrame(rows)


def write_inputs(pricing_folder, inputs_folder, feed_path, communes_path):
    """Writes the prices to pricingDescription.xml (<odFares>), and od_fares.csv and od_stops.csv (the class of each
    pair of labels, the label of each stop of the feed) to the pricing folder. inputs_folder: the folder of the fare
    grids (cars_region_74/); feed_path: the folder of the feed. Returns the numbers of stops and pairs."""
    classes, cells = fares(inputs_folder)
    add_to_description(os.path.join(pricing_folder, "pricingDescription.xml"), classes)
    stops = stop_rows(feed_path, communes_path)
    cells.to_csv(os.path.join(pricing_folder, FARES_FILE), index = False)
    stops.to_csv(os.path.join(pricing_folder, STOPS_FILE), index = False)
    return len(stops), len(cells)
