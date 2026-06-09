"""
analyze.py  —  team leaderboards, head-to-head records, form guide, venue stats
"""

import sys
from pathlib import Path

import pandas as pd

import train as _train
from t20_data import MATCHES_CSV


def _load_matches() -> pd.DataFrame:
    if not MATCHES_CSV.exists():
        print("  Match data not found. Run train.py first.")
        sys.exit(1)
    df = pd.read_csv(MATCHES_CSV, low_memory=False)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df.dropna(subset=["date", "winner"]).sort_values("date").reset_index(drop=True)


# ── leaderboard ───────────────────────────────────────────────────────────────

def leaderboard(payload: dict, n: int = 25):
    elo     = payload["elo"]
    wins    = payload["wins"]
    played  = payload["played"]
    profiles = payload["profiles"]

    rows = [
        {
            "team":      t,
            "elo":       e,
            "played":    played.get(t, 0),
            "wins":      wins.get(t, 0),
            "win_pct":   wins.get(t, 0) / played.get(t, 1) * 100,
            "avg_score": profiles.get(t, {}).get("avg_score", 0),
        }
        for t, e in elo.items()
    ]
    rows.sort(key=lambda x: x["elo"], reverse=True)

    print(f"\n{'─'*68}")
    print(f"  Top {n} teams by ELO rating")
    print(f"{'─'*68}")
    print(f"  {'#':>3}  {'Team':<28}  {'ELO':>6}  {'Win%':>6}  {'Avg':>5}  {'Played':>7}")
    print(f"  {'─'*3}  {'─'*28}  {'─'*6}  {'─'*6}  {'─'*5}  {'─'*7}")
    for i, r in enumerate(rows[:n], 1):
        print(f"  {i:>3}  {r['team']:<28}  {r['elo']:>6.0f}  "
              f"{r['win_pct']:>5.1f}%  {r['avg_score']:>5.1f}  {r['played']:>7}")
    print()


# ── head-to-head ──────────────────────────────────────────────────────────────

def head_to_head(t1: str, t2: str):
    df   = _load_matches()
    mask = (
        ((df["team1"] == t1) & (df["team2"] == t2)) |
        ((df["team1"] == t2) & (df["team2"] == t1))
    )
    h2h = df[mask].copy()

    if h2h.empty:
        print(f"\n  No matches found between {t1!r} and {t2!r}.\n")
        return

    w1 = (h2h["winner"] == t1).sum()
    w2 = (h2h["winner"] == t2).sum()

    print(f"\n{'─'*64}")
    print(f"  {t1}  vs  {t2}")
    print(f"{'─'*64}")
    print(f"  {t1}: {w1} wins     {t2}: {w2} wins     Total: {len(h2h)}")
    print(f"\n  Last 10 meetings:")
    print(f"  {'Date':<12}  {'Winner':<28}  {'Event'}")
    print(f"  {'─'*12}  {'─'*28}  {'─'*22}")
    for _, row in h2h.tail(10).iterrows():
        event = str(row.get("event", ""))[:22]
        print(f"  {str(row['date'])[:10]:<12}  {str(row['winner']):<28}  {event}")
    print()


# ── form guide ────────────────────────────────────────────────────────────────

def form_guide(team: str, n: int = 10):
    df   = _load_matches()
    mask = (df["team1"] == team) | (df["team2"] == team)
    last = df[mask].tail(n)

    if last.empty:
        print(f"\n  No matches found for {team!r}.\n")
        return

    print(f"\n{'─'*64}")
    print(f"  Recent form: {team}  (last {n} matches)")
    print(f"{'─'*64}")
    print(f"  {'Date':<12}  {'Opponent':<26}  {'Result'}  {'Venue'}")
    print(f"  {'─'*12}  {'─'*26}  {'─'*6}  {'─'*22}")

    w_count = 0
    for _, row in last.iterrows():
        opp    = row["team2"] if row["team1"] == team else row["team1"]
        won    = row["winner"] == team
        result = "WIN " if won else "LOSS"
        flag   = "✓" if won else "✗"
        venue  = str(row.get("venue", ""))[:22]
        if won:
            w_count += 1
        print(f"  {str(row['date'])[:10]:<12}  {opp:<26}  {flag} {result}  {venue}")

    print(f"\n  {w_count} wins from last {len(last)} matches\n")


# ── venue stats ───────────────────────────────────────────────────────────────

def venue_stats(query: str):
    df   = _load_matches()
    mask = df["venue"].str.contains(query, case=False, na=False)
    v    = df[mask]

    if v.empty:
        print(f"\n  No matches found at venues matching {query!r}.\n")
        return

    print(f"\n{'─'*50}")
    print(f"  Venue: {query}")
    print(f"{'─'*50}")
    print(f"  Total T20 matches: {len(v)}")

    td = v["toss_decision"].value_counts()
    bat_n   = td.get("bat", 0)
    field_n = td.get("field", 0)

    bat_wins = ((v["toss_decision"] == "bat") &
                (v["winner"] == v["toss_winner"])).sum()
    fld_wins = ((v["toss_decision"] == "field") &
                (v["winner"] == v["toss_winner"])).sum()

    if bat_n:
        print(f"  Bat-first wins:    {bat_wins}/{bat_n} ({bat_wins/bat_n*100:.0f}%)")
    if field_n:
        print(f"  Field-first wins:  {fld_wins}/{field_n} ({fld_wins/field_n*100:.0f}%)")

    print(f"\n  Top teams here:")
    for team, cnt in v["winner"].value_counts().head(6).items():
        print(f"    {team:<30}  {cnt} wins")
    print()


# ── menu ──────────────────────────────────────────────────────────────────────

def main():
    payload = _train.load_model()

    while True:
        print("\n" + "=" * 46)
        print("  T20 Cricket  —  Analyzer")
        print("=" * 46)
        print("  1  Team leaderboard (ELO rankings)")
        print("  2  Head-to-head record")
        print("  3  Team form guide")
        print("  4  Venue statistics")
        print("  5  Quit")
        choice = input("\n  > ").strip()

        if choice == "1":
            n = input("  Top N teams [25]: ").strip() or "25"
            leaderboard(payload, int(n))
        elif choice == "2":
            t1 = input("  Team 1: ").strip()
            t2 = input("  Team 2: ").strip()
            head_to_head(t1, t2)
        elif choice == "3":
            team = input("  Team name: ").strip()
            n    = input("  Last N matches [10]: ").strip() or "10"
            form_guide(team, int(n))
        elif choice == "4":
            q = input("  Venue name (partial ok): ").strip()
            venue_stats(q)
        elif choice in ("5", "q", "quit"):
            break


if __name__ == "__main__":
    main()
