"""Comparisons of the subscriptions of the Swiss agents with reference counts: the tabs of subscriptions_map.html.

- Geneva: the holders counted by tpg by commune and age band (tp_<year>-subscriptions_Municipalities.xlsx).
- Lausanne: the Mobilis subscriptions sold in a year, one row per ticket (Ventes-<year>_Reporting_MNC_anonymisé.xlsx),
  by postal code of the buyer in the canton of Vaud and age band. Only the postal code, age, product and validity
  dates of the tickets are read: the addresses stay in the file.
- SBB: the GA, half-fare and annual Verbund subscriptions by postal code, from data.sbb.ch (verbunde.csv and
  generalabo-halbtax-mit-bevolkerungsdaten.csv, as in data.pt_subscriptions.sbb).

Each comparison is a dict for the page with the following entries:
- key, title, ref_name (the reference source), unit (commune or postal code), units (their names), bands and segments;
- ref: {"<product>_<duration>": [[by band] by unit]}, the holders or tickets of the source, with "population" when
  the source counts the inhabitants;
- stock: the same keys, the subscriptions valid on an average day;
- model: {count: [[by band] by unit]}, the agents scaled up by 1 / input_downsampling;
- types, durations, counting, stock_label, scale, outlines (GeoJSON, WGS84, property i: index in units) and notes.

How the durations are counted. The model gives who holds a subscription on a typical day, a stock. A sum of the
annual, monthly and weekly holders of a source counts everyone who held one at some time in the year. A person with
two monthly tickets counts as much as an annual holder. The average-day equivalent weights each ticket by the share
of the year it is valid. For tpg, which gives holders, not tickets, the weights are 1 for an annual holder, 1/12 for a
monthly one and 1/52 for a weekly one, which assumes one ticket each. For Mobilis, which gives each ticket with its
validity, the weight is the number of days the ticket is valid / 365.25, ending at the refund for a partial refund.
Tickets fully refunded or cancelled are not counted.
"""
import json
import logging
import re
import unicodedata

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

logger = logging.getLogger("synpp")

VERBUND_CODES = (2, 4)    # pt_subscription: 1 GA, 2 Verbundabo, 3 half-fare card, 4 Verbundabo and half-fare card
HALF_FARE_CODES = (3, 4)
YEAR_DAYS = 365.25
COORD_DIGITS = 5          # decimals of the coordinates of the outlines (about 1 m)


# ---------------------------------------------------------------- shared

def place_homes(persons, units):
    """Persons whose home (home_x, home_y) lies in one of the units (GeoDataFrame, LV95, with column u: the index of
    the unit), with u. A home on a shared border goes to the first unit found."""
    homes = gpd.GeoDataFrame(persons, geometry = gpd.points_from_xy(persons["home_x"], persons["home_y"]), crs = 2056)
    joined = gpd.sjoin(homes, units[["u", "geometry"]].to_crs(2056), how = "inner", predicate = "within")
    joined = joined[~joined.index.duplicated()]
    return pd.DataFrame(joined.drop(columns = ["geometry", "index_right"]))


def band_index(ages, lows):
    """The age band of each age: the index of the last lower bound at or below it."""
    return np.searchsorted(np.asarray(lows), np.asarray(ages, float), side = "right") - 1


def grid(units, bands, n_units, n_bands, values = None, digits = 1):
    """The sum of values (1 each when None) by unit and band, as [[by band] by unit]; entries with a unit or band
    below 0 are left out."""
    units, bands = np.asarray(units, int), np.asarray(bands, int)
    values = np.ones(len(units)) if values is None else np.asarray(values, float)
    keep = (units >= 0) & (bands >= 0)
    counts = np.zeros((n_units, n_bands))
    np.add.at(counts, (units[keep], bands[keep]), values[keep])
    return np.round(counts, digits).tolist()


def model_grids(people, flags, n_units, lows, scale):
    """The agents (with u and age) flagged in each of flags ({count: boolean array}), scaled up, by unit and band."""
    b = band_index(people["age"], lows) if len(lows) > 1 else np.zeros(len(people), int)
    u = people["u"].to_numpy()
    return {name: grid(u[flag], b[flag], n_units, len(lows), np.full(flag.sum(), scale)) for name, flag in flags.items()}


def verbund_flags(people):
    """The arrays used by the flags of the comparisons: Verbundabo, its product and its network (operator)."""
    return (people["pt_subscription"].isin(VERBUND_CODES).to_numpy(), people["subscription_product"].fillna("").to_numpy(),
            people["subscription_operator"].fillna("").to_numpy())


def outlines_geojson(units, tolerance):
    """The GeoJSON (WGS84) of the units, simplified by tolerance (metres) and rounded to COORD_DIGITS, with property i."""
    frame = units[["u", "geometry"]].rename(columns = {"u": "i"}).copy()
    frame["geometry"] = frame.geometry.simplify(tolerance)
    frame = frame.to_crs(4326)
    frame["geometry"] = shapely.set_precision(frame.geometry.values, 10 ** -COORD_DIGITS)
    return json.loads(frame[~frame.geometry.is_empty].to_json(drop_id = True))


def age_labels(lows, highs):
    return [f"{lo}-{hi}" if hi < 999 else f"{lo}+" for lo, hi in zip(lows, highs)]


def unit_names(units, municipalities):
    """Names of postal codes: "1003 Lausanne", from the municipality that contains a point of each one."""
    points = gpd.GeoDataFrame(units[["u", "postal_code"]], geometry = units.geometry.representative_point(), crs = units.crs)
    named = gpd.sjoin(points, municipalities[["municipality_name", "geometry"]].to_crs(units.crs), how = "left", predicate = "within")
    named = named[~named.index.duplicated()].sort_values("u")
    return [f"{int(p)} {n}" if isinstance(n, str) else f"{int(p)}" for p, n in zip(named["postal_code"], named["municipality_name"])]


def postal_units(postal_codes, cantons = None, canton_id = None):
    """The postal codes (dissolved), optionally only those whose representative point lies in one canton, with u."""
    units = postal_codes.assign(postal_code = postal_codes["postal_code"].astype(int)).dissolve("postal_code").reset_index()
    if canton_id is not None:
        canton = cantons[cantons["canton_id"] == canton_id].to_crs(units.crs).union_all()
        units = units[units.geometry.representative_point().within(canton)]
    return units.sort_values("postal_code").reset_index(drop = True).assign(u = lambda df: np.arange(len(df)))


# ---------------------------------------------------------------- Geneva and tpg

GENEVA_BFS = (6600, 6700)   # the BFS numbers of the communes of the canton of Geneva: 6601 to 6645
TPG_COLUMN = re.compile(r"^pop_abonne_(annuel|mensuel|hebdo)(LP|TG|L|SD)$")
TPG_DURATIONS = {"annuel": "annual", "mensuel": "monthly", "hebdo": "weekly"}
TPG_STOCK = {"annual": 1.0, "monthly": 1 / 12, "weekly": 1 / 52}   # one ticket per holder, valid this share of the year
TPG_SEGMENTS = {"junior": "junior", "adulte": "adult", "sénior": "senior"}
# The subscription types of the tab: key, label, the products of tpg (LP, TG, L, SD) and the counts of the model summed
GENEVA_TYPES = [
    {"key": "unireso", "label": "Unireso", "ref": ["TG"], "model": ["unireso"]},
    {"key": "lemanpass", "label": "Léman Pass", "ref": ["LP"], "model": ["lemanpass"]},
    {"key": "tpg_network", "label": "Unireso + Léman Pass", "ref": ["TG", "LP"], "model": ["unireso", "lemanpass"]},
    {"key": "ga", "label": "GA (tpg: Service Direct sales)", "ref": ["SD"], "model": ["ga"]},
    {"key": "local", "label": "Local France (tpg only)", "ref": ["L"], "model": []},
    {"key": "other_verbundabo", "label": "Other Verbundabo (model only)", "ref": [], "model": ["other_verbundabo"]},
]


def read_tpg(path):
    """The holders counted by tpg: one row per commune and age band, with commune, age_min, age_max, segment,
    population and one column per product and duration ("TG_annual")."""
    df = pd.read_excel(path, sheet_name = 0)
    products = {c: "%s_%s" % (m.group(2), TPG_DURATIONS[m.group(1)]) for c in df.columns if (m := TPG_COLUMN.match(str(c)))}
    if not products:
        raise ValueError(f"No subscription column (pop_abonne_...) in {path}")
    # the bands are read from ageMIN and ageMAX: Excel turned the label "10-14" of tranche_age into a date
    result = pd.DataFrame({"commune": df["commune"].astype(str).str.strip(), "age_min": df["ageMIN"].astype(int),
                           "age_max": df["ageMAX"].astype(int),
                           "segment": df["pop_segment_clientele"].map(TPG_SEGMENTS).fillna(df["pop_segment_clientele"]),
                           "population": df["population"].fillna(0)})
    for column, name in products.items():
        result[name] = df[column].fillna(0)
    logger.info(f"tpg subscriptions: {result['commune'].nunique()} communes, year {', '.join(map(str, df['annee'].unique()))}")
    return result.groupby(["commune", "age_min", "age_max", "segment"], as_index = False).sum()


def commune_key(name):
    """A name to match the communes of tpg with those of swisstopo: "Genève (Ville)", "Genève" -> "geneve";
    "Le Grand-Saconnex", "Grand-Saconnex" -> "grandsaconnex"; "Carouge (GE)" -> "carouge"."""
    text = unicodedata.normalize("NFKD", str(name).replace("œ", "oe")).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"\(.*?\)", "", text).strip()
    text = re.sub(r"^(le|la|les)\s+", "", text)
    return re.sub(r"[^a-z0-9]", "", text)


def geneva_comparison(persons, municipalities, tpg, scale):
    """The subscriptions of the Swiss agents of the communes of tpg, scaled up, and those counted by tpg."""

    # Match the communes of tpg with the BFS numbers of the canton of Geneva.

    canton = municipalities[municipalities["municipality_id"].between(*GENEVA_BFS)]
    bfs_of = {commune_key(n): int(i) for i, n in zip(canton["municipality_id"], canton["municipality_name"])}
    communes = sorted(tpg["commune"].unique(), key = commune_key)
    missing = [c for c in communes if commune_key(c) not in bfs_of]
    if missing:
        raise ValueError(f"Communes of tpg without a municipality of the canton of Geneva: {', '.join(missing)}")
    bfs = [bfs_of[commune_key(c)] for c in communes]
    units = canton[canton["municipality_id"].isin(bfs)].dissolve("municipality_id").reset_index()
    units["u"] = units["municipality_id"].map({b: k for k, b in enumerate(bfs)})

    # Place the agents in the communes, and count them and their subscriptions by age band of tpg.
    # The home is placed in the polygons: home_municipality_id matched only a few hundred agents of the canton.

    bands = tpg[["age_min", "age_max", "segment"]].drop_duplicates("age_min").sort_values("age_min")
    lows = bands["age_min"].to_numpy()
    people = place_homes(persons, units)
    verbund, product, operator = verbund_flags(people)
    unireso = verbund & (product == "Verbundabo") & (operator == "Unireso")
    flags = {"persons": np.ones(len(people), bool), "unireso": unireso, "lemanpass": verbund & (product == "Léman Pass"),
             "ga": (people["pt_subscription"] == 1).to_numpy(), "other_verbundabo": verbund & (product != "Léman Pass") & ~unireso}
    model = model_grids(people, flags, len(communes), lows, scale)
    logger.info(f"Geneva tab: {len(people)} agents in the communes of tpg; scaled up: "
                + ", ".join(f"{n} {np.sum(v):,.0f}" for n, v in model.items()))

    # The counts of tpg in the same layout, as holders and as subscriptions valid on an average day.

    u = tpg["commune"].map({n: k for k, n in enumerate(communes)}).to_numpy()
    b = tpg["age_min"].map({lo: k for k, lo in enumerate(lows)}).to_numpy()
    products = [c for c in tpg.columns if c.split("_")[0] in ("LP", "TG", "L", "SD")]
    ref = {name: grid(u, b, len(communes), len(lows), tpg[name], 0) for name in ["population"] + products}
    stock = {name: grid(u, b, len(communes), len(lows), tpg[name] * TPG_STOCK[name.split("_")[1]]) for name in products}

    return {"key": "geneva", "title": "Geneva vs tpg", "ref_name": "tpg", "unit": "commune", "units": communes, "bands":
            age_labels(bands["age_min"], bands["age_max"]), "segments": bands["segment"].tolist(), "ref": ref,
            "stock": stock, "model": model, "types": GENEVA_TYPES, "durations": list(TPG_DURATIONS.values()),
            "counting": True, "stock_label": "average day (monthly ÷ 12, weekly ÷ 52)", "scale": scale,
            "outlines": outlines_geojson(units, 15),
            "notes": ["Model: the Swiss agents living in each commune. Unireso: a Verbundabo of Unireso; Léman Pass: a "
                      "Verbundabo replaced by a Léman Pass for a commute into its area abroad; GA: the general abonnement.",
                      "tpg: holders by commune of residence and age. The average day assumes one ticket per holder "
                      "(an annual holder counts 1, a monthly one 1/12, a weekly one 1/52); the sum counts everyone who held "
                      "a ticket in the year, and a person may be counted under more than one duration.",
                      "<span class=\"warn\">Service Direct counts only the GAs sold by tpg, so it is not a total of the GA "
                      "holders. Local France: French local networks, not in the Swiss model.</span>"]}


# ---------------------------------------------------------------- Lausanne and Mobilis

VAUD = 22
MOBILIS_COLUMNS = ["Zip", "Country", "Product Name", "Age", "EGT-Date", "LGT-Date", "Sav Type", "Sav Date"]
# after-sales of a ticket that is then not used: full refund, cancellation, refund of a blocked card (replaced)
MOBILIS_DROPPED = ("VOLLERSTATTUNG", "ANNULLATION", "ANNULLATION_ERSTATTUNG", "SPERRUNG_ERSTATTUNG", "ENTSPERRUNG_ERSTATTUNG")
MOBILIS_PARTIAL = "TEILERSTATTUNG"   # partial refund: valid until the refund
# the bands of the Mobilis prices: children 6-15 (under 6 travel free), youth 16-24, adults 25-64, seniors 65+
MOBILIS_LOWS = [0, 6, 16, 20] + list(range(25, 95, 5))
MOBILIS_TYPES = [
    {"key": "mobilis", "label": "Mobilis", "ref": ["MOB"], "model": ["mobilis"]},
    {"key": "other_verbundabo", "label": "Other Verbundabo (model only)", "ref": [], "model": ["other_verbundabo"]},
]


def mobilis_segment(low):
    return "child" if low < 16 else "youth" if low < 25 else "adult" if low < 65 else "senior"


def mobilis_duration(product):
    """annual, monthly or other (school half-year subscription, FlexiAbo of 104 travel days) for a product name."""
    name = str(product).lower()
    if "mensuel" in name or "monat" in name:
        return "monthly"
    if "flexi" in name or "halbjahr" in name:
        return "other"
    return "annual"


def read_mobilis(path):
    """The Mobilis tickets bought by residents of Switzerland and not cancelled: postal_code, age, product, duration
    (annual, monthly, other) and stock (the share of a year the ticket is valid)."""
    df = pd.read_excel(path, sheet_name = 0, usecols = MOBILIS_COLUMNS, engine = "calamine")
    sold = len(df)
    dropped = df["Sav Type"].isin(MOBILIS_DROPPED)
    df = df[~dropped & (df["Country"].astype(str) == "CH")].copy()
    end = df["LGT-Date"].where(df["Sav Type"] != MOBILIS_PARTIAL, df["Sav Date"].clip(lower = df["EGT-Date"], upper = df["LGT-Date"]))
    result = pd.DataFrame({"postal_code": pd.to_numeric(df["Zip"], errors = "coerce"), "age": df["Age"].astype(float),
                           "product": df["Product Name"].astype(str).str.strip(),
                           "duration": df["Product Name"].map(mobilis_duration),
                           "stock": (end - df["EGT-Date"]).dt.total_seconds().clip(lower = 0) / 86400 / YEAR_DAYS})
    logger.info(f"Mobilis tickets: {sold:,} sold, {dropped.sum():,} refunded or cancelled, {len(result):,} of residents of "
                f"Switzerland; valid on an average day: " + ", ".join(f"{d} {v:,.0f}" for d, v in result.groupby("duration")["stock"].sum().items()))
    return result


def lausanne_comparison(persons, postal_codes, cantons, municipalities, tickets, scale):
    """The subscriptions of the Swiss agents of the postal codes of the canton of Vaud, scaled up, and the Mobilis
    tickets sold to their residents."""

    # The postal codes of the canton of Vaud, with the agents living there.

    units = postal_units(postal_codes, cantons, VAUD)
    names = unit_names(units, municipalities)
    people = place_homes(persons, units)
    verbund, product, operator = verbund_flags(people)
    mobilis = verbund & (product == "Verbundabo") & (operator == "Mobilis")
    flags = {"persons": np.ones(len(people), bool), "mobilis": mobilis, "other_verbundabo": verbund & ~mobilis}
    model = model_grids(people, flags, len(units), MOBILIS_LOWS, scale)
    logger.info(f"Lausanne tab: {len(people)} agents in {len(units)} postal codes of Vaud; scaled up: "
                + ", ".join(f"{n} {np.sum(v):,.0f}" for n, v in model.items()))

    # The tickets by postal code of the buyer and age band, as tickets sold and as subscriptions valid on an average day.

    u = tickets["postal_code"].map(dict(zip(units["postal_code"], units["u"]))).fillna(-1).astype(int).to_numpy()
    b = band_index(tickets["age"], MOBILIS_LOWS)
    outside = u < 0
    logger.info(f"Lausanne tab: {outside.sum():,} Mobilis tickets ({100 * outside.mean():.1f} %, "
                f"{tickets.loc[outside, 'stock'].sum():,.0f} on an average day) of buyers outside the postal codes of Vaud, left out")
    durations = ["annual", "monthly", "other"]
    ref, stock = {}, {}
    for d in durations:
        on = (tickets["duration"] == d).to_numpy()
        ref[f"MOB_{d}"] = grid(u[on], b[on], len(units), len(MOBILIS_LOWS), None, 0)
        stock[f"MOB_{d}"] = grid(u[on], b[on], len(units), len(MOBILIS_LOWS), tickets["stock"].to_numpy()[on])

    highs = [lo - 1 for lo in MOBILIS_LOWS[1:]] + [999]
    return {"key": "lausanne", "title": "Vaud vs Mobilis", "ref_name": "Mobilis", "unit": "postal code", "units": names,
            "bands": age_labels(MOBILIS_LOWS, highs), "segments": [mobilis_segment(lo) for lo in MOBILIS_LOWS],
            "ref": ref, "stock": stock, "model": model, "types": MOBILIS_TYPES, "durations": durations, "counting": True,
            "stock_label": "average day (days valid ÷ 365)", "scale": scale, "outlines": outlines_geojson(units, 30),
            "notes": ["Model: the Swiss agents living in each postal code of Vaud. Mobilis: a Verbundabo of Mobilis; "
                      "other Verbundabo: another network, a Léman Pass, or no network found.",
                      "Mobilis: the tickets sold in the year (one row per ticket, by postal code and age of the buyer), "
                      "without full refunds and cancellations. Sum: tickets sold, so a holder of monthly tickets all year "
                      "counts 12 times. Average day: each ticket weighted by the share of the year it is valid "
                      "(a partial refund ends it), the count comparable with the model.",
                      "Other: school half-year subscriptions and the FlexiAbo (104 travel days in a year), counted over "
                      "their whole validity. Buyers outside Vaud and abroad are left out. Per 100 inhabitants uses the "
                      "agents as inhabitants on both sides."]}


# ---------------------------------------------------------------- Switzerland and SBB

# the networks of verbunde.csv and their name in the model (subscription_operator; Léman Pass: subscription_product)
SBB_NETWORKS = {"ZVV": "ZVV", "unireso": "Unireso", "Mobilis": "Mobilis", "Libero": "Libero", "OSTWIND": "Ostwind",
                "Arcobaleno": "Arcobaleno", "Frimobil": "Frimobil", "Passepartout": "Passepartout", "A-Welle": "Awelle",
                "Onde Verte": "OndeVerte", "Tarifverbund Zug": "ZVB", "Z-Pass A-Welle": "ZPassAwelle",
                "Z-Pass OSTWIND": "ZPassOstwind", "Z-Pass Schwyz/Zug": "ZPassSchwyzZug", "Tarifverbund Schwyz": "TVSZ",
                "TransReno": "Transreno", "engadinmobil": "EngadinMobil", "Tarifverbund Davos": "Davos",
                "Tarifverbund Klosters": "Klosters", "Léman Pass": "Léman Pass"}
SBB_VERBUND_FILE = "verbunde.csv"
SBB_GA_FILE = "generalabo-halbtax-mit-bevolkerungsdaten.csv"


def read_sbb(folder, year):
    """The subscriptions of SBB of one year by postal code: population (of the last year counted up to it), GA, HT
    and VB (all the Verbunds), and one column per network of SBB_NETWORKS ("VB:ZVV")."""
    ga = pd.read_csv(f"{folder}/{SBB_GA_FILE}", sep = ";", encoding = "utf-8-sig")
    ga.columns = ["year", "postal_code", "ga", "ga_flag", "ht", "ht_flag", "population", "ga_percentage", "ht_percentage"]
    verbund = pd.read_csv(f"{folder}/{SBB_VERBUND_FILE}", sep = ";", encoding = "utf-8-sig")
    verbund.columns = ["year", "postal_code", "network", "count", "flag"]
    if year not in set(ga["year"]) or year not in set(verbund["year"]):
        raise ValueError(f"No SBB subscriptions for {year}: GA from {ga['year'].min()} to {ga['year'].max()}, "
                         f"Verbunds from {verbund['year'].min()} to {verbund['year'].max()}")

    counted = ga[(ga["year"] <= year)].groupby("year")["population"].sum()
    population_year = int(counted[counted > 0].index.max())
    population = ga[ga["year"] == population_year].groupby("postal_code")["population"].sum()
    result = ga[ga["year"] == year].groupby("postal_code")[["ga", "ht"]].sum().rename(columns = {"ga": "GA", "ht": "HT"})
    networks = verbund[verbund["year"] == year].pivot_table(index = "postal_code", columns = "network", values = "count",
                                                            aggfunc = "sum", fill_value = 0)
    result = result.join(networks.sum(axis = 1).rename("VB"), how = "outer").join(population, how = "outer")
    for network in SBB_NETWORKS:
        if network in networks:
            result[f"VB:{network}"] = networks[network]
    logger.info(f"SBB {year}: GA {result['GA'].sum():,.0f}, half-fare {result['HT'].sum():,.0f}, Verbund {result['VB'].sum():,.0f}"
                f" (population of {population_year}); networks not compared: {', '.join(sorted(set(networks) - set(SBB_NETWORKS)))}")
    return result.fillna(0).reset_index(), year, population_year


def sbb_comparison(persons, postal_codes, municipalities, sbb, scale):
    """The GA, half-fare cards and Verbundabos of the Swiss agents of each postal code, scaled up, and those of SBB."""
    sbb, year, population_year = sbb

    # The postal codes of Switzerland, with the agents living there.

    units = postal_units(postal_codes)
    names = unit_names(units, municipalities)
    people = place_homes(persons, units)
    verbund, product, operator = verbund_flags(people)
    code = people["pt_subscription"].to_numpy()
    flags = {"persons": np.ones(len(people), bool), "ga": code == 1, "ht": np.isin(code, HALF_FARE_CODES), "verbund": verbund}
    types = [{"key": "ga", "label": "GA", "ref": ["GA"], "model": ["ga"]},
             {"key": "ht", "label": "Half-fare card", "ref": ["HT"], "model": ["ht"]},
             {"key": "verbund", "label": "Verbundabo, all networks", "ref": ["VB"], "model": ["verbund"]}]
    for network, name in SBB_NETWORKS.items():
        if f"VB:{network}" not in sbb:
            continue
        held = verbund & (product == name) if name == "Léman Pass" else verbund & (operator == name) & (product == "Verbundabo")
        flags[f"vb:{name}"] = held
        types.append({"key": f"vb:{name}", "label": f"Verbundabo: {network}", "ref": [f"VB:{network}"], "model": [f"vb:{name}"]})
    model = model_grids(people, flags, len(units), [0], scale)
    logger.info(f"SBB tab: {len(people)} agents in {len(units)} postal codes; scaled up: GA {np.sum(model['ga']):,.0f}, "
                f"half-fare {np.sum(model['ht']):,.0f}, Verbundabo {np.sum(model['verbund']):,.0f}")

    # The counts of SBB in the same layout (one band: all ages).

    u = sbb["postal_code"].map(dict(zip(units["postal_code"], units["u"]))).fillna(-1).astype(int).to_numpy()
    outside = u < 0
    logger.info(f"SBB tab: {outside.sum()} postal codes of SBB without an outline ({sbb.loc[outside, 'GA'].sum():,.0f} GA, "
                f"{sbb.loc[outside, 'VB'].sum():,.0f} Verbund), left out")
    b = np.zeros(len(u), int)
    columns = [c for t in types for c in t["ref"]]
    ref = {"population": grid(u, b, len(units), 1, sbb["population"], 0)}
    ref.update({f"{c}_annual": grid(u, b, len(units), 1, sbb[c]) for c in columns})

    return {"key": "sbb", "title": "Switzerland vs SBB", "ref_name": "SBB", "unit": "postal code", "units": names,
            "bands": ["all ages"], "segments": [""], "ref": ref, "stock": {}, "model": model, "types": types,
            "durations": ["annual"], "counting": False, "stock_label": "", "scale": scale,
            "outlines": outlines_geojson(units, 150),
            "notes": [f"SBB ({year}): the GA and half-fare cards, and the annual Verbund subscriptions, by postal code of the holder; inhabitants of {population_year}. Model: the Swiss agents "
                      "of each postal code; GA: pt_subscription 1, half-fare card: 3 or 4, Verbundabo: 2 or 4, by "
                      "network (subscription_operator).",
                      "<span class=\"warn\">SBB counts only annual Verbund subscriptions, while the model (from the "
                      "Mikrozensus) does not tell annual from monthly ones: a model / SBB ratio above 1 is expected. In the "
                      "Mobilis sales of 2024, monthly tickets add about 0.55 valid subscriptions per annual one on an average day, "
                      "0.71 in the TNW report (data.pt_subscriptions.sbb).</span>",
                      "The GAs of SBB probably leave out the free GAs of the staff of the transport companies and their "
                      "families (FVP, about 100,000 in 2021), which the Mikrozensus includes."]}
