"""Download official Ticino and Thurgau traffic-count deliveries for offline stages.

Run with: uv run --with pymupdf -m scripts.download_cantonal_counts --counts-directory PATH
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import geopandas as gpd
from lxml import etree
import pandas as pd
import requests

TI_PAGE = "https://www.oasi.ti.ch/web/dati/traffico.html"
TI_LOCATIONS = ("https://www.oasi.ti.ch/map?service=WFS&version=1.1.0&request=GetFeature"
                "&typename=ch.ti.oasi.maps.public.traffic.counts.road&srsname=EPSG:21781")
TG_PAGE = "https://data.tg.ch/explore/dataset/dbu-tba-2/information/"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts-directory", type=Path, required=True)
    parser.add_argument("--year", type=int, default=2025)
    args = parser.parse_args()
    if args.year >= datetime.now().year:
        parser.error("Use a completed year: the current Thurgau year is not validated.")
    download_ticino(args.counts_directory / "Ticino", args.year)
    download_thurgau(args.counts_directory / "Thurgau", args.year)


def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_bytes(response.content)
    temporary.replace(path)
    return {"url": url, "file": path.name,
            "sha256": hashlib.sha256(response.content).hexdigest(), "bytes": len(response.content)}


def download_ticino(directory, year):
    directory.mkdir(parents=True, exist_ok=True)
    report = directory / f"Tutti_posti_{year}.pdf"
    locations = directory / "stations.gml"
    sources = [download(f"https://m4.ti.ch/fileadmin/DT/temi/conteggi_traffico/documenti/Tutti_posti_{year}.pdf", report),
               download(TI_LOCATIONS, locations)]
    rows = extract_ticino_report(report, locations)
    rows.to_csv(directory / f"annual_counts_{year}.csv", index=False)
    save_metadata(directory, "Ticino", year, TI_PAGE, sources,
                  "Published TGM and TFM; both directions. Original report year retained per station. "
                  "Missing weekday values are not replaced by all-days averages.")
    print(f"Ticino: extracted {len(rows)} station reports into {directory}")


def extract_ticino_report(report, locations):
    import pymupdf

    root = etree.fromstring(Path(locations).read_bytes())
    ns = {"g": "http://www.opengis.net/gml", "m": "http://mapserver.gis.umn.edu/mapserver"}
    coordinates = []
    for member in root.findall("g:featureMember", ns):
        station = member.findtext(".//m:N_USTRA", namespaces=ns)
        position = member.findtext(".//g:Point/g:pos", namespaces=ns)
        if station and position:
            x, y = map(float, position.split())
            coordinates.append({"station_id": station, "x_lv03": x, "y_lv03": y})
    locations = pd.DataFrame(coordinates)
    points = gpd.GeoSeries(gpd.points_from_xy(locations.x_lv03, locations.y_lv03), crs=21781).to_crs(2056)
    locations["x"], locations["y"] = points.x, points.y
    rows = []
    with pymupdf.open(report) as document:
        for page_number, page in enumerate(document):
            text = page.get_text()
            header = re.search(r"Base di dati\s*\n(.+)\nVeicoli totali\n(\d+)\n(.+)\n(20\d{2})", text)
            if header is None:
                continue  # Exclude bicycle reports and historical summary pages.
            def total(label, end):
                section = text.split(label, 1)[-1].split(end, 1)[0] if label in text else ""
                values = re.findall(r"(?m)^\d+$", section)
                return float(values[1]) if len(values) == 3 else float("nan")
            days = re.search(r"Giorni in funzione:\s*\n(\d+)", text)
            rows.append(dict(station_id=header[2], name=header[1], municipality=header[3],
                year=int(header[4]), flow=total("Traffico giornaliero medio TGM:", "Giorni in funzione:"),
                flow_w=total("Traffico feriale medio TFM:", "TGM/TFM:"),
                days_in_operation=int(days[1]) if days else 0, report_page=page_number + 1))
    if not rows:
        raise ValueError("No motor-vehicle station reports were found in the Ticino PDF")
    return pd.DataFrame(rows).merge(locations[["station_id", "x", "y"]], on="station_id", how="left", validate="one_to_one")


def download_thurgau(directory, year):
    from dateutil.easter import easter

    directory.mkdir(parents=True, exist_ok=True)
    source = download(f"https://ogdtg.ch/verkehrsdaten/total/{year}_data.csv.gz", directory / f"{year}_data.csv.gz")
    # Thurgau public holidays; weekends are excluded independently by the stage.
    fixed = [(1, 1, "Neujahr"), (1, 2, "Berchtoldstag"), (5, 1, "Tag der Arbeit"),
             (8, 1, "Bundesfeiertag"), (12, 25, "Weihnachten"), (12, 26, "Stephanstag")]
    holidays = [{"date": f"{year}-{month:02d}-{day:02d}", "name": name} for month, day, name in fixed]
    sunday = pd.Timestamp(easter(year))
    for offset, name in [(-2, "Karfreitag"), (1, "Ostermontag"), (39, "Auffahrt"), (50, "Pfingstmontag")]:
        holidays.append({"date": str((sunday + pd.Timedelta(days=offset)).date()), "name": name})
    pd.DataFrame(holidays).sort_values("date").to_csv(directory / f"holidays_{year}.csv", index=False)
    save_metadata(directory, "Thurgau", year, TG_PAGE, [source],
                  "Validated completed-year hourly motor-vehicle counts. Local time (MET). "
                  "Weekday means exclude weekends and listed cantonal public holidays; only complete 24-hour, all-lane days. "
                  "Minimum 120 complete weekdays across at least six months. Parking counters and parallel "
                  "Kreisel/Bypass counters are not road cross-sections and are excluded. No imputation.",
                  license="CC0 1.0",
                  holiday_reference="https://www.rechtsbuch.tg.ch/app/de/texts_of_law/822.9")
    print(f"Thurgau: downloaded validated {year} archive into {directory}")


def save_metadata(directory, canton, year, page, files, rules, **extra):
    payload = dict(canton=canton, requested_year=year, source_page=page,
                   retrieved_utc=datetime.now(timezone.utc).isoformat(), files=files,
                   processor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   processing=rules, **extra)
    (directory / "sources.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
