"""Annual passengers of the TL lines (and of the LEB line R20), 2017-2025: the Trends tab of tl_dashboard.html.

The file of the TL (tl_fréquentation 2017-2025.xlsx, sheet DATA) has one row per line and year: annual passengers
(Voyageurs annuels), route, type of line. It has no stops, hours or directions: it is not compared with MATSim, it shows
how the year of the counts (2024) stands among the other years.

- A few line-years have several rows (R20 in 2024 and 2025: Bouclement, Bouclement_corr, Bouclement hors substitution):
  the one valid for the year (Validité de la référence pour l'année considérée = 1) is kept, so that each line has one
  figure per year. The other rows that are not valid are line-years without passengers (44, 53 and m3 in 2023).
- The lines have the names of the TL network (m1, m2, R20, N1-N6), the ones of the stop records of the dashboard."""
import argparse
import json

import pandas as pd

SHEET = "DATA"
COLUMNS = {
    "Ligne": "line", "Année": "year", "Voyageurs annuels": "passengers", "Type": "type", "Mode": "mode", "ET": "operator",
    "Description itinéraire": "route", "Validité de la référence pour l'année considérée": "valid",
}


def read_annual(path):
    """One row per line and year: line, year, passengers, type, mode, operator, route."""
    df = pd.read_excel(path, sheet_name = SHEET, na_values = ["#N/A"], usecols = list(COLUMNS)).rename(columns = COLUMNS)
    df = df[df["valid"] == 1].drop(columns = "valid")
    df["line"] = df["line"].astype(str).str.strip()
    df["year"] = df["year"].astype(int)

    duplicates = df[df.duplicated(["line", "year"], keep = False)]
    if len(duplicates):
        raise ValueError(f"{path}: several valid rows for the line-years {sorted(set(zip(duplicates['line'], duplicates['year'])))}")

    return df.sort_values(["line", "year"]).reset_index(drop = True)


def payload(annual, count_year = 2024):
    """The Trends part: years, the year of the counts, and per line its passengers per year (None: no figure)."""
    years = sorted(annual["year"].unique().tolist())
    lines = []
    for line, rows in annual.groupby("line", sort = False):
        by_year = rows.set_index("year")["passengers"]
        last = rows.iloc[-1]   # the latest description of the line
        lines.append({
            "n": line, "type": None if pd.isna(last["type"]) else last["type"], "mode": last["mode"], "op": last["operator"],
            "route": None if pd.isna(last["route"]) else " ".join(str(last["route"]).split()),
            "v": [None if pd.isna(by_year.get(y)) else int(by_year[y]) for y in years],
        })

    return {"years": years, "countYear": int(count_year), "lines": lines}


def write(output_dir, path, count_year = 2024, prefix = "tl"):
    """Writes the Trends part of <prefix>_dashboard.html in output_dir (and the page)."""
    from analysis.pt import dashboard

    data = payload(read_annual(path), count_year)
    print(f"TL annual passengers {data['years'][0]}-{data['years'][-1]}: {len(data['lines'])} lines -> Trends tab")
    return dashboard.write_part(output_dir, prefix, "trends", data, "TL", source = path)


def main():
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annual", required = True, help = "tl_fréquentation 2017-2025.xlsx")
    parser.add_argument("--output-dir", default = None, help = "Folder of tl_dashboard.html: adds its Trends tab (default: print)")
    parser.add_argument("--count-year", type = int, default = 2024)
    args = parser.parse_args()

    if args.output_dir:
        write(args.output_dir, args.annual, args.count_year)
    else:
        print(json.dumps(payload(read_annual(args.annual), args.count_year), ensure_ascii = False, indent = 1)[:2000])


if __name__ == "__main__":
    main()
