"""Snapshot the canton of St. Gallen's published motor-vehicle DWV reports.

uv run --with pypdf -m scripts.download_saint_gallen_counts --counts-directory PATH --year 2025
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
from urllib.parse import unquote, urljoin

from lxml import html
import pandas as pd
import requests

from scripts.download_cantonal_counts import download, save_metadata

PAGE = "https://www.sg.ch/bauen/tiefbau/verkehrszahlen.html"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts-directory", type=Path, required=True)
    parser.add_argument("--year", type=int, default=2025)
    args = parser.parse_args()
    root = args.counts_directory / "Saint-gallen"
    directory = root / f"cantonal_reports_{args.year}"
    directory.mkdir(parents=True, exist_ok=True)
    source = download(PAGE, directory / "index.html")
    tree = html.fromstring((directory / "index.html").read_bytes())
    urls = sorted({urljoin(PAGE, link) for link in tree.xpath('//a/@href')
                   if "/aktuell/" in link and link.endswith("_MIV.pdf")})
    if not urls:
        raise ValueError("No cantonal motor-vehicle report links found")
    def fetch(url):
        path = directory / Path(unquote(url)).name
        try:
            reference = download(url, path)
        except requests.HTTPError as error:
            if error.response.status_code not in (404, 410):
                raise
            return {"url": url, "file": path.name, "status": error.response.status_code}, None, {
                "file": path.name, "reason": f"Publisher link returned HTTP {error.response.status_code}"}
        try:
            row = extract_report(path)
            return reference, row, None
        except ValueError as error:
            return reference, None, {"file": path.name, "reason": str(error)}
    rows, excluded, references = [], [], [source]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, (reference, row, exclusion) in enumerate(pool.map(fetch, urls), 1):
            references.append(reference)
            if row is not None: rows.append(row)
            if exclusion is not None: excluded.append(exclusion)
            if i % 10 == 0: print(f"St. Gallen: processed {i}/{len(urls)} reports", flush=True)
    pd.DataFrame(rows).to_csv(root / f"cantonal_counts_{args.year}.csv", index=False)
    pd.DataFrame(excluded, columns=["file", "reason"]).to_csv(directory / "extraction_exclusions.csv", index=False)
    save_metadata(directory, "St. Gallen canton", args.year, PAGE, references,
                  "Published motor-vehicle DTV and DWV cross-section totals (QS), with LV95 coordinates. "
                  "No substitution of DTV for missing DWV; bicycle reports excluded. Original year and duration retained.")
    print(f"St. Gallen: extracted {len(rows)} reports; {len(excluded)} excluded. Saved in {root}", flush=True)


def extract_report(path):
    import pypdf

    page = pypdf.PdfReader(path).pages[0]
    text = page.extract_text(extraction_mode="layout")
    def required(pattern, description):
        match = re.search(pattern, text, re.MULTILINE)
        if match is None: raise ValueError(f"Missing {description}")
        return match
    def number(value):
        return float(value.replace("’", "").replace("'", ""))
    station = re.match(r"(\d+)_", Path(path).name)
    if station is None: raise ValueError("Missing station number in official filename")
    year = required(r"Datenblatt\s+(20\d{2})", "reference year")
    xy = required(r"Koordinaten\s*\(E/N\)\s+([\d'’]+)\s*/\s*([\d'’]+)", "LV95 coordinates")
    dtv = required(r"^DTV\s+QS\s+([\d'’]+)", "DTV cross-section total")
    dwv = required(r"^DWV\s+QS\s+([\d'’]+)", "DWV cross-section total")
    section = text[dwv.start():].split("\nMSPW", 1)[0]
    directions = []
    for direction in ["R1", "R2"]:
        value = re.search(rf"\b{direction}\s+([\d'’]+)", section)
        directions.append(number(value[1]) if value else float("nan"))
    days = required(r"Zähldauer in Tagen\s+(\d+)", "duration")
    name = re.sub(r"^\d+_|_MIV$", "", Path(path).stem).replace("_", " ")
    return dict(station_id=station[1], name=name, year=int(year[1]), x=number(xy[1]), y=number(xy[2]),
                flow=number(dtv[1]), flow_w=number(dwv[1]), flow_w_r1=directions[0], flow_w_r2=directions[1],
                days_in_operation=int(days[1]), source_file=Path(path).name)


if __name__ == "__main__":
    main()
