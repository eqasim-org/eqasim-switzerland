"""Download the public City of Fribourg permanent road-counter observations.

Reads the same public application client header used by the map, without storing
it in source code or the delivery. No authenticated account is used.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import quote, urljoin

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from scripts.download_cantonal_counts import save_metadata

PORTAL = "https://comptages-villefr.ch/map"
BASE = "https://comptages-villefr.ch"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts-directory", type=Path, required=True)
    parser.add_argument("--year", type=int, default=2025)
    args = parser.parse_args()
    download_delivery(args.counts_directory / "Fribourg", args.year)


def public_client_headers():
    session = client()
    page = session.get(PORTAL, timeout=30)
    page.raise_for_status()
    asset = re.search(r'<script[^>]+src=["\']([^"\']*main-[^"\']+\.js)', page.text)
    if asset is None:
        raise ValueError("The public Fribourg application bundle was not found")
    script = session.get(urljoin(BASE, asset[1]), timeout=30)
    script.raise_for_status()
    match = re.search(r'BATTERY_API_TOKEN:"([^"\s]+)"', script.text)
    if match is None:
        raise ValueError("The public Fribourg client header definition changed")
    return {"x-token": match[1]}


def client():
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=0.5,
                                                          status_forcelist=[502, 503, 504])))
    return session


def download_delivery(directory, year):
    directory.mkdir(parents=True, exist_ok=True)
    raw = directory / f"observations_{year}"
    raw.mkdir(exist_ok=True)
    headers = public_client_headers()
    url = BASE + "/api/measure_points"
    response = client().get(url, headers=headers, timeout=30)
    response.raise_for_status()
    # ACET permanent road loops provide a single total-motor-vehicle class.
    # Other classification schemes and bicycle counters need separate validation.
    stations = [station for station in response.json()
                if station.get("station_type") == "permanent" and station.get("counter_type") == "acet"]
    if not stations:
        raise ValueError("No public permanent ACET road counters found")
    data = json.dumps(stations, ensure_ascii=False, separators=(",", ":")).encode()
    (directory / "stations.json").write_bytes(data)
    references = [{"url": url, "file": "stations.json", "sha256": hashlib.sha256(data).hexdigest()}]
    start = quote(f"{year}-01-01T00:00:00.000Z", safe="")
    stop = quote(f"{year + 1}-01-01T00:00:00.000Z", safe="")
    def fetch(station):
        url = f"{BASE}/api/measure_points_data/{station['id']}/{start}/{stop}"
        response = client().get(url, headers=headers, timeout=90)
        response.raise_for_status()
        observations = response.json()
        if not isinstance(observations, list):
            raise ValueError("Unexpected Fribourg observation schema")
        content = json.dumps(observations, separators=(",", ":")).encode()
        path = raw / f"{station['id']}.json.gz"
        path.write_bytes(gzip.compress(content, mtime=0))
        print(f"Fribourg city: {station['name']}: {len(observations)} hourly observations", flush=True)
        return {"url": url, "file": str(path.relative_to(directory)),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "observations": len(observations)}
    with ThreadPoolExecutor(max_workers=3) as pool:
        references.extend(pool.map(fetch, stations))
    save_metadata(directory, "Fribourg city", year, PORTAL, references,
                  "Public permanent ACET road counters, total class tCat0. Both directions A/B must have "
                  "24 unique hourly records per day. No zero filling; duplicate or missing hours invalidate the day. "
                  "Weekday means exclude weekends and Fribourg public holidays; minimum 120 complete weekdays "
                  "across six months. Other counter types are not included.")


if __name__ == "__main__":
    main()
