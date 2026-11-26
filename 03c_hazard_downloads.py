"""
03c_hazard_downloads.py - download the public earthquake/fault data for the
round-2 Tier 1 variants (no Earth Engine needed).

  1. USGS ShakeMap grid.xml for the 2015 Gorkha mainshock (us20002926, M7.8)
     and the 12 May 2015 aftershock (us20002ejl, M7.3), from the USGS event
     API. Each event has several ShakeMap versions; the PREFERRED one (highest
     preferredWeight, the one the USGS event page shows) is used. grid.xml
     holds PGA in %g on a regular lon/lat grid.
     -> data/raw/usgs_shakemap/<event>_grid.xml, <event>_info.json
  2. GEM Global Active Faults Database, harmonized GeoPackage, from GitHub
     (GEMScienceTools/gem-global-active-faults, master branch).
     -> data/raw/gem_faults/gem_active_faults_harmonized.gpkg

A small table of what was downloaded (source, version, URL, date) is written
to data/raw/hazard_downloads_quake.csv.
"""
from datetime import date

import pandas as pd
import requests

import config

EVENTS = {"us20002926": "Gorkha mainshock 2015-04-25",
          "us20002ejl": "Aftershock 2015-05-12"}
EVENT_API = "https://earthquake.usgs.gov/fdsnws/event/1/query?eventid={}&format=geojson"
GEM_REPO = "GEMScienceTools/gem-global-active-faults"
GEM_FILE = "geopackage/gem_active_faults_harmonized.gpkg"
LOG = config.RAW / "hazard_downloads_quake.csv"
TIMEOUT = 120


def fetch(url, path):
    r = requests.get(url, timeout=TIMEOUT)
    r.raise_for_status()
    path.write_bytes(r.content)
    print(f"  saved {path.name} ({len(r.content) / 1e6:.1f} MB)")


def main():
    rows = []
    for event, label in EVENTS.items():
        print(f"{event} ({label})")
        props = requests.get(EVENT_API.format(event), timeout=TIMEOUT).json()["properties"]
        shakemaps = sorted(props["products"]["shakemap"],
                           key=lambda p: p["preferredWeight"], reverse=True)
        sm = shakemaps[0]
        p = sm["properties"]
        print(f"  {props['title']}; preferred ShakeMap: source {sm['source']}, "
              f"version {p.get('version')}, status {p.get('map-status')} "
              f"({len(shakemaps)} versions available)")
        for key, name in (("download/grid.xml", f"{event}_grid.xml"),
                          ("download/info.json", f"{event}_info.json")):
            url = sm["contents"][key]["url"]
            fetch(url, config.SHAKEMAP_DIR / name)
            rows.append({"item": f"{event} {key.split('/')[-1]}", "source": sm["source"],
                         "version": p.get("version"), "status": p.get("map-status"),
                         "url": url, "downloaded": date.today().isoformat()})

    print("GEM Global Active Faults")
    commit = requests.get(f"https://api.github.com/repos/{GEM_REPO}/commits",
                          params={"path": GEM_FILE, "per_page": 1}, timeout=TIMEOUT).json()[0]
    url = f"https://raw.githubusercontent.com/{GEM_REPO}/{commit['sha']}/{GEM_FILE}"
    fetch(url, config.FAULTS_DIR / GEM_FILE.split("/")[-1])
    rows.append({"item": "gem_active_faults_harmonized.gpkg", "source": GEM_REPO,
                 "version": f"commit {commit['sha'][:10]} "
                            f"({commit['commit']['committer']['date'][:10]})",
                 "status": "", "url": url, "downloaded": date.today().isoformat()})

    pd.DataFrame(rows).to_csv(LOG, index=False)
    print(f"Saved {LOG}")


if __name__ == "__main__":
    main()
