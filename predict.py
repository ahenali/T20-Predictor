"""
predict.py  —  interactive T20 match predictor

Usage:
    python predict.py
    python predict.py --t1 "India" --t2 "Pakistan" --venue "Eden Gardens" --toss t1 --decision bat
"""

import argparse

import pandas as pd

import train as _train

ELO_BASE = _train.ELO_BASE
FEATURES = _train.FEATURES


# ── core prediction ───────────────────────────────────────────────────────────

def predict(t1: str, t2: str, venue: str = "",
            toss_winner: str = "", toss_decision: str = "bat",
            payload: dict = None) -> dict:
    model    = payload["model"]
    le_venue = payload["le_venue"]
    elo      = payload["elo"]
    wins     = payload["wins"]
    played   = payload["played"]
    profiles = payload["profiles"]

    e1  = elo.get(t1, ELO_BASE)
    e2  = elo.get(t2, ELO_BASE)
    n1  = played.get(t1, 0)
    n2  = played.get(t2, 0)
    wr1 = wins.get(t1, 0) / n1 if n1 else 0.5
    wr2 = wins.get(t2, 0) / n2 if n2 else 0.5
    p1  = profiles.get(t1, {})
    p2  = profiles.get(t2, {})

    toss_win  = 1 if toss_winner == t1 else 0
    bat_first = int(
        (toss_winner == t1 and toss_decision == "bat") or
        (toss_winner == t2 and toss_decision == "field")
    )

    v_enc = int(le_venue.transform([venue])[0]) \
        if venue in le_venue.classes_ else 0

    row = pd.DataFrame([{
        "elo_diff":         e1 - e2,
        "wr_diff":          wr1 - wr2,
        "avg_score_diff":   p1.get("avg_score", 150) - p2.get("avg_score", 150),
        "avg_wickets_diff": p1.get("avg_wickets", 6) - p2.get("avg_wickets", 6),
        "toss_win":         toss_win,
        "bat_first":        bat_first,
        "elo_t1":           e1,
        "elo_t2":           e2,
        "wr_t1":            wr1,
        "wr_t2":            wr2,
        "n_t1":             n1,
        "n_t2":             n2,
        "venue_enc":        v_enc,
    }])

    prob_t1 = float(model.predict_proba(row)[0][1])

    return {
        "t1": t1, "t2": t2, "venue": venue,
        "toss_winner": toss_winner, "toss_decision": toss_decision,
        "prob_t1": prob_t1, "prob_t2": 1 - prob_t1,
        "elo_t1": e1, "elo_t2": e2,
        "wr_t1": wr1, "wr_t2": wr2,
        "avg_score_t1": p1.get("avg_score", 0),
        "avg_score_t2": p2.get("avg_score", 0),
        "n_t1": n1, "n_t2": n2,
    }


# ── display ───────────────────────────────────────────────────────────────────

def _bar(prob, width=42):
    filled = round(prob * width)
    return "█" * filled + "░" * (width - filled)


def display(r: dict):
    w = 60
    sep = "─" * w

    print(f"\n{sep}")
    print(f"  {r['t1']}  vs  {r['t2']}")
    if r["venue"]:
        print(f"  Venue:   {r['venue']}")
    if r["toss_winner"]:
        print(f"  Toss:    {r['toss_winner']} elected to {r['toss_decision']}")
    print(sep)

    print(f"\n  {'Win probability':}")
    print(f"  {r['t1']:<28}  {r['prob_t1']:>5.1%}")
    print(f"  {r['t2']:<28}  {r['prob_t2']:>5.1%}")
    bar = _bar(r["prob_t1"])
    print(f"\n  [{bar}]")

    print(f"\n  {'':4}{'':28}  {'ELO':>6}  {'Win%':>6}  {'Avg':>5}  {'N':>5}")
    print(f"  {'':4}{'─'*28}  {'─'*6}  {'─'*6}  {'─'*5}  {'─'*5}")
    for side in ("t1", "t2"):
        team = r[side]
        print(f"  {'':4}{team:<28}  {r[f'elo_{side}']:>6.0f}  "
              f"{r[f'wr_{side}']:>5.1%}  {r[f'avg_score_{side}']:>5.1f}  "
              f"{r[f'n_{side}']:>5}")

    winner = r["t1"] if r["prob_t1"] >= r["prob_t2"] else r["t2"]
    conf   = max(r["prob_t1"], r["prob_t2"])
    margin = "comfortable" if conf > 0.70 else "narrow"
    print(f"\n  {winner} predicted to win ({margin}, {conf:.1%})")
    print(f"{sep}\n")


# ── interactive loop ──────────────────────────────────────────────────────────

def _ask(prompt, default=""):
    val = input(f"  {prompt}").strip()
    return val or default


def interactive(payload: dict):
    teams = sorted(payload["elo"].keys())
    print(f"\n  {len(teams)} teams in database.  Type 'list' to see them, 'quit' to exit.\n")

    while True:
        t1 = _ask("Team 1: ")
        if t1.lower() in ("quit", "q", "exit"):
            break
        if t1.lower() == "list":
            cols = 3
            for i, t in enumerate(teams):
                end = "\n" if (i + 1) % cols == 0 else "  "
                print(f"    {t:<28}", end=end)
            print("\n")
            continue

        t2 = _ask("Team 2: ")
        if t2.lower() in ("quit", "q", "exit"):
            break

        venue = _ask("Venue (Enter to skip): ")
        toss  = _ask(f"Toss winner [{t1} / {t2}] (Enter = {t1}): ", t1)
        dec   = _ask("Toss decision [bat / field] (Enter = bat): ", "bat").lower()
        if dec not in ("bat", "field"):
            dec = "bat"

        r = predict(t1, t2, venue, toss, dec, payload)
        display(r)

        if _ask("Another? [Y/n]: ").lower() in ("n", "no"):
            break


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--t1",       type=str)
    parser.add_argument("--t2",       type=str)
    parser.add_argument("--venue",    type=str, default="")
    parser.add_argument("--toss",     type=str, default="", dest="toss_winner")
    parser.add_argument("--decision", type=str, default="bat",
                        choices=["bat", "field"], dest="toss_decision")
    args = parser.parse_args()

    payload = _train.load_model()

    if args.t1 and args.t2:
        tw = args.toss_winner or args.t1
        display(predict(args.t1, args.t2, args.venue, tw, args.toss_decision, payload))
    else:
        print("\n  T20 Cricket Match Predictor")
        print("  ─────────────────────────────")
        interactive(payload)
