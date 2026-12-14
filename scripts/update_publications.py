#!/usr/bin/env python3
"""
Fetches Sara Shafiee's publication list from the public ORCID API
and rewrites the section of README.md between the markers:
  <!--PUBLICATIONS:START--> ... <!--PUBLICATIONS:END-->

Uses only the Python standard library (no pip installs needed in CI).
"""
import json
import re
import urllib.request
from pathlib import Path

ORCID_ID = "0000-0001-9433-5060"
API_URL = f"https://pub.orcid.org/v3.0/{ORCID_ID}/works"
README_PATH = Path(__file__).resolve().parent.parent / "README.md"
# Venues kept with the research map, used when ORCID lists a work without one
# (conference papers often have no journal title in ORCID).
MAP_PATH = README_PATH.parent / "research-map-data.json"
MAX_ITEMS = 8

START_MARKER = "<!--PUBLICATIONS:START-->"
END_MARKER = "<!--PUBLICATIONS:END-->"


def fetch_works():
    req = urllib.request.Request(API_URL, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.load(resp)
    return data.get("group", [])


def norm_title(title):
    return re.sub(r"[^a-z0-9]", "", title.lower())[:70]


def known_venues():
    try:
        pubs = json.loads(MAP_PATH.read_text(encoding="utf-8"))["pubs"]
    except (OSError, ValueError, KeyError):
        return {}
    return {norm_title(p["t"]): p["v"] for p in pubs if p.get("v")}


def extract_entry(group, venues=None):
    """Pull the most useful work-summary out of a group (ORCID groups duplicate
    submissions of the same work together)."""
    summaries = group.get("work-summary", [])
    if not summaries:
        return None
    summary = summaries[0]

    title = (
        summary.get("title", {})
        .get("title", {})
        .get("value", "Untitled")
    )
    journal = (summary.get("journal-title") or {}).get("value")
    if not journal and venues:
        journal = venues.get(norm_title(title))
    date = summary.get("publication-date") or {}
    year = (date.get("year") or {}).get("value")

    doi = None
    for eid in (summary.get("external-ids") or {}).get("external-id", []):
        if eid.get("external-id-type") == "doi":
            doi = eid.get("external-id-value")
            break

    link = f"https://doi.org/{doi}" if doi else f"https://orcid.org/{ORCID_ID}"

    month = (date.get("month") or {}).get("value") or "00"
    sort_key = f"{year or '0000'}-{month}"
    return sort_key, title, journal, year, link


def format_line(entry):
    _, title, journal, year, link = entry
    meta = " · ".join(x for x in (journal, year) if x)
    if meta:
        return f"- [{title}]({link}) — {meta}"
    return f"- [{title}]({link})"


def main():
    groups = fetch_works()
    venues = known_venues()
    entries = [extract_entry(g, venues) for g in groups]
    entries = [e for e in entries if e]
    # Skip editorial notices (retractions, corrections, errata) — not research outputs
    skip = re.compile(r"^\s*(retraction|correction|erratum|corrigendum|expression of concern)", re.I)
    entries = [e for e in entries if not skip.match(e[1])]
    entries.sort(key=lambda e: e[0], reverse=True)
    seen, unique = set(), []
    for e in entries:
        key = re.sub(r"\W+", "", e[1].lower())
        if key not in seen:
            seen.add(key)
            unique.append(e)
    entries = unique
    top = entries[:MAX_ITEMS]

    if not top:
        lines = ["- (No publications found via ORCID — check the API response.)"]
    else:
        lines = [format_line(e) for e in top]

    block = "\n".join(lines)

    text = README_PATH.read_text(encoding="utf-8")
    pattern = re.compile(
        re.escape(START_MARKER) + r".*?" + re.escape(END_MARKER),
        re.DOTALL,
    )
    replacement = f"{START_MARKER}\n{block}\n{END_MARKER}"
    new_text = pattern.sub(replacement, text)

    README_PATH.write_text(new_text, encoding="utf-8")
    print(f"Updated README with {len(top)} publications.")


if __name__ == "__main__":
    main()
