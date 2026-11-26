"""Step 4: get dated landslide incidents from the BIPAD portal.

BIPAD has no official API docs, but its web app reads a public REST API at
https://bipadportal.gov.np/api/v1/. This script filters server-side by
hazard = Landslide and each district in config.DISTRICTS, pages through the
results, and saves one row per incident with date, coordinates, losses and a
`district` column (the BIPAD district the incident is filed under).

Notes on the API (checked 2026-11):
- `count` is always 2**63-1 and `next` is never null, so paging stops when a
  page comes back empty.
- Filters `hazard=<id>` and `district=<id>` work; date filters are ignored,
  so the DAILY_START cut-off is applied here.
- Many points are ward/municipality centroids, not exact landslide sites.

If the API stops working, follow the manual steps printed at the end and
save the export as config.BIPAD_FILE.
"""
import pandas as pd
import requests

import config

API = "https://bipadportal.gov.np/api/v1"
PAGE_SIZE = 500

MANUAL_STEPS = f"""
Automatic download did not work. Get the data manually:
  1. Open https://bipadportal.gov.np and go to the Incident module.
  2. Set Hazard = Landslide, Region = each of these districts:
     {", ".join(config.DISTRICTS)},
     and the widest date range available (from 2011 if possible).
     Add a `district` column and combine them into one file.
  3. Use the download/export option and save the file as:
     {config.BIPAD_FILE}
  4. Make sure it has a date column and latitude/longitude (or a point).
If no export option is offered, check the Data Archive module, or email
NDRRMA to request historical landslide incident records for the project.
"""


def get(path, **params):
    resp = requests.get(f"{API}/{path}/", params={"format": "json", **params},
                        timeout=120)
    resp.raise_for_status()
    return resp.json()


def lookup_id(path, wanted):
    data = get(path, limit=1000)
    for item in data.get("results", data):
        if wanted in str(item.get("title", "")).lower():
            return item["id"], item["title"]
    raise ValueError(f"'{wanted}' not found in /{path}/")


def fetch(hazard_id, district_id):
    rows, offset = [], 0
    while True:
        page = get("incident", hazard=hazard_id, district=district_id,
                   expand="loss", limit=PAGE_SIZE, offset=offset)["results"]
        if not page:
            return rows
        rows.extend(page)
        offset += PAGE_SIZE
        print(f"  fetched {len(rows):,} incidents so far...")


def to_row(r):
    point = ((r.get("point") or {}).get("coordinates")
             or [None, None])
    loss = r.get("loss") if isinstance(r.get("loss"), dict) else {}
    return {
        "id": r["id"],
        "incident_on": r.get("incidentOn"),
        "reported_on": r.get("reportedOn"),
        "longitude": point[0],
        "latitude": point[1],
        "title": r.get("title"),
        "street_address": r.get("streetAddress"),
        "wards": ";".join(str(w) for w in r.get("wards") or []),
        "verified": r.get("verified"),
        "approved": r.get("approved"),
        "data_source": r.get("dataSource"),
        "deaths": loss.get("peopleDeathCount"),
        "missing": loss.get("peopleMissingCount"),
        "injured": loss.get("peopleInjuredCount"),
        "families_affected": loss.get("familyAffectedCount"),
        "houses_destroyed": loss.get("infrastructureDestroyedHouseCount"),
        "houses_affected": loss.get("infrastructureAffectedHouseCount"),
    }


def main():
    frames = []
    try:
        hazard_id, hazard = lookup_id("hazard", "landslide")
        print(f"Hazard: {hazard} (id {hazard_id})")
        for name, (_, bipad_match) in config.DISTRICTS.items():
            district_id, title = lookup_id("district", bipad_match)
            print(f"District {name}: BIPAD '{title}' (id {district_id})")
            part = pd.DataFrame([to_row(r) for r in fetch(hazard_id, district_id)])
            if part.empty:
                print("  no landslide incidents")
                continue
            frames.append(part.assign(district=name))
    except Exception as err:
        print(f"  failed: {err}")
        print(MANUAL_STEPS)
        return

    if not frames:
        print("Connected, but found no landslide incidents for the districts.")
        print(MANUAL_STEPS)
        return
    df = pd.concat(frames, ignore_index=True)

    dates = pd.to_datetime(df["incident_on"], errors="coerce", utc=True)
    df = df[dates >= pd.Timestamp(config.DAILY_START, tz="UTC")]
    df = df.drop_duplicates("id").sort_values("incident_on")
    df.to_csv(config.BIPAD_FILE, index=False)
    print(f"Saved {len(df):,} landslide incidents "
          f"(since {config.DAILY_START}) to {config.BIPAD_FILE}")
    print(df.groupby("district").size().rename("incidents").to_string())


if __name__ == "__main__":
    main()
