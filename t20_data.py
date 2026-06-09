"""
t20_data.py  —  download and parse Cricsheet T20 JSON data

Cricsheet distributes T20 matches as a zip of individual JSON files,
one per match. This module handles the download and converts them into
two flat DataFrames: matches and deliveries.
"""

import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATA_DIR    = Path("data")
RAW_DIR     = DATA_DIR / "raw_json"
MATCHES_CSV = DATA_DIR / "matches.csv"
DELIV_CSV   = DATA_DIR / "deliveries.csv"

T20_URL     = "https://cricsheet.org/downloads/t20s_json.zip"
IPL_URL     = "https://cricsheet.org/downloads/ipl_json.zip"
PSL_URL     = "https://cricsheet.org/downloads/psl_json.zip"


# ── download ──────────────────────────────────────────────────────────────────

def _progress(count, block, total):
    pct = min(count * block / total * 100, 100)
    bar = "█" * int(pct / 2) + "░" * (50 - int(pct / 2))
    sys.stdout.write(f"\r  [{bar}] {pct:5.1f}%")
    sys.stdout.flush()


def download_and_extract(url: str, label: str):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR / "tmp.zip"

    print(f"  Downloading {label} ...")
    headers = {"User-Agent": "t20-predictor/1.0 (github.com/yourname/t20-predictor)"}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req) as resp, open(zip_path, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        chunk = 1024 * 64
        while True:
            block = resp.read(chunk)
            if not block:
                break
            f.write(block)
            downloaded += len(block)
            if total:
                _progress(downloaded, 1, total)
    print()

    print("  Extracting ...")
    with zipfile.ZipFile(zip_path) as z:
        for member in z.namelist():
            if member.endswith(".json"):
                target = RAW_DIR / Path(member).name
                if not target.exists():
                    with z.open(member) as src, open(target, "wb") as dst:
                        dst.write(src.read())
    zip_path.unlink()


# ── parse one JSON file ───────────────────────────────────────────────────────

def _parse_match(path: Path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)

    info   = d.get("info", {})
    teams  = info.get("teams", [])
    if len(teams) < 2:
        return None, []

    outcome = info.get("outcome", {})
    winner  = outcome.get("winner", "")
    if not winner:                        # no result / tie / D/L
        return None, []

    # match_type filter — only T20 variants
    match_type = info.get("match_type", "")
    if match_type not in ("T20", "IT20"):
        return None, []

    match_id = path.stem

    match_row = {
        "id":            match_id,
        "date":          info.get("dates", [""])[0],
        "team1":         teams[0],
        "team2":         teams[1],
        "winner":        winner,
        "venue":         info.get("venue", ""),
        "city":          info.get("city", ""),
        "event":         info.get("event", {}).get("name", ""),
        "toss_winner":   info.get("toss", {}).get("winner", ""),
        "toss_decision": info.get("toss", {}).get("decision", ""),
        "player_of_match": ", ".join(info.get("player_of_match", [])),
    }

    deliveries = []
    for inning in d.get("innings", []):
        batting_team = inning.get("team", "")
        bowling_team = teams[1] if batting_team == teams[0] else teams[0]
        for over_data in inning.get("overs", []):
            over_num = over_data.get("over", 0)
            for ball_num, delivery in enumerate(over_data.get("deliveries", [])):
                runs  = delivery.get("runs", {})
                wkt   = delivery.get("wickets", [])
                deliveries.append({
                    "match_id":     match_id,
                    "batting_team": batting_team,
                    "bowling_team": bowling_team,
                    "over":         over_num,
                    "ball":         ball_num,
                    "batter_runs":  runs.get("batter", 0),
                    "extras":       runs.get("extras", 0),
                    "total_runs":   runs.get("total", 0),
                    "is_wicket":    1 if wkt else 0,
                    "wicket_kind":  wkt[0].get("kind", "") if wkt else "",
                })

    return match_row, deliveries


# ── build DataFrames ──────────────────────────────────────────────────────────

def build_csvs():
    json_files = sorted(RAW_DIR.glob("*.json"))
    print(f"  Parsing {len(json_files):,} JSON match files ...")

    match_rows = []
    deliv_rows = []

    for i, path in enumerate(json_files, 1):
        if i % 500 == 0:
            sys.stdout.write(f"\r  {i:,}/{len(json_files):,} parsed ...")
            sys.stdout.flush()
        m, d = _parse_match(path)
        if m:
            match_rows.append(m)
            deliv_rows.extend(d)

    print(f"\r  {len(json_files):,}/{len(json_files):,} parsed.    ")

    matches    = pd.DataFrame(match_rows)
    deliveries = pd.DataFrame(deliv_rows)

    matches.to_csv(MATCHES_CSV, index=False)
    deliveries.to_csv(DELIV_CSV, index=False)
    print(f"  Saved {len(matches):,} matches and {len(deliveries):,} deliveries.")
    return matches, deliveries


# ── public entry point ────────────────────────────────────────────────────────

def load(force_reparse: bool = False):
    """
    Return (matches_df, deliveries_df).
    Downloads and parses data on first run; reads cached CSVs thereafter.
    """
    if not MATCHES_CSV.exists() or not DELIV_CSV.exists() or force_reparse:
        if not any(RAW_DIR.glob("*.json")):
            download_and_extract(T20_URL,  "T20 internationals")
            download_and_extract(IPL_URL,  "IPL")
            download_and_extract(PSL_URL,  "PSL")
        build_csvs()

    matches    = pd.read_csv(MATCHES_CSV, low_memory=False)
    deliveries = pd.read_csv(DELIV_CSV,   low_memory=False)

    matches["date"] = pd.to_datetime(matches["date"], errors="coerce")
    matches = (
        matches
        .dropna(subset=["date", "winner", "team1", "team2"])
        .sort_values("date")
        .reset_index(drop=True)
    )

    return matches, deliveries
