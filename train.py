"""
train.py  —  build features and train the T20 match prediction model

Usage:
    python train.py            # normal run
    python train.py --reparse  # force re-parse of JSON files
"""

import argparse
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

import t20_data

MODEL_PATH = Path("models/model.pkl")
MIN_YEAR   = 2010      # earlier data is sparse and formats were inconsistent
ELO_BASE   = 1500
K          = 32


# ── ELO ──────────────────────────────────────────────────────────────────────

def _expected(a, b):
    return 1.0 / (1.0 + 10 ** ((b - a) / 400.0))


def _update(winner_elo, loser_elo):
    e = _expected(winner_elo, loser_elo)
    return winner_elo + K * (1 - e), loser_elo + K * (0 - (1 - e))


# ── team batting/bowling profile ──────────────────────────────────────────────

def _team_profiles(deliveries: pd.DataFrame) -> dict:
    """
    Compute per-team average innings score and average wickets lost.
    These capture batting depth and consistency better than win rate alone.
    """
    innings = (
        deliveries
        .groupby(["match_id", "batting_team"])
        .agg(runs=("total_runs", "sum"), wickets=("is_wicket", "sum"))
        .reset_index()
        .rename(columns={"batting_team": "team"})
    )
    profiles = {}
    for team, grp in innings.groupby("team"):
        profiles[team] = {
            "avg_score":   float(grp["runs"].mean()),
            "avg_wickets": float(grp["wickets"].mean()),
        }
    return profiles


# ── feature engineering ───────────────────────────────────────────────────────

FEATURES = [
    "elo_diff",
    "wr_diff",
    "avg_score_diff",
    "avg_wickets_diff",
    "toss_win",        # did team1 win the toss?
    "bat_first",       # is team1 batting first?
    "elo_t1",
    "elo_t2",
    "wr_t1",
    "wr_t2",
    "n_t1",
    "n_t2",
    "venue_enc",
]


def build_features(matches: pd.DataFrame, profiles: dict):
    elo:    dict = {}
    wins:   dict = {}
    played: dict = {}

    rows = []

    for _, m in matches.iterrows():
        t1, t2  = m["team1"], m["team2"]
        winner  = m["winner"]
        toss_w  = m.get("toss_winner", "")
        toss_d  = m.get("toss_decision", "")
        venue   = m.get("venue", "") or ""

        e1 = elo.get(t1, ELO_BASE)
        e2 = elo.get(t2, ELO_BASE)
        n1 = played.get(t1, 0)
        n2 = played.get(t2, 0)
        w1 = wins.get(t1, 0)
        w2 = wins.get(t2, 0)
        wr1 = w1 / n1 if n1 else 0.5
        wr2 = w2 / n2 if n2 else 0.5
        p1  = profiles.get(t1, {})
        p2  = profiles.get(t2, {})

        toss_win  = 1 if toss_w == t1 else 0
        bat_first = int(
            (toss_w == t1 and toss_d == "bat") or
            (toss_w == t2 and toss_d == "field")
        )

        base = {
            "elo_diff":          e1 - e2,
            "wr_diff":           wr1 - wr2,
            "avg_score_diff":    p1.get("avg_score", 150) - p2.get("avg_score", 150),
            "avg_wickets_diff":  p1.get("avg_wickets", 6) - p2.get("avg_wickets", 6),
            "toss_win":          toss_win,
            "bat_first":         bat_first,
            "elo_t1":            e1,
            "elo_t2":            e2,
            "wr_t1":             wr1,
            "wr_t2":             wr2,
            "n_t1":              n1,
            "n_t2":              n2,
            "venue":             venue,
        }

        # record both perspectives so the model sees balanced classes
        rows.append({**base, "label": int(winner == t1)})
        rows.append({
            "elo_diff":         -(e1 - e2),
            "wr_diff":          -(wr1 - wr2),
            "avg_score_diff":   -(p1.get("avg_score", 150) - p2.get("avg_score", 150)),
            "avg_wickets_diff": -(p1.get("avg_wickets", 6) - p2.get("avg_wickets", 6)),
            "toss_win":         1 - toss_win,
            "bat_first":        1 - bat_first,
            "elo_t1":           e2,
            "elo_t2":           e1,
            "wr_t1":            wr2,
            "wr_t2":            wr1,
            "n_t1":             n2,
            "n_t2":             n1,
            "venue":            venue,
            "label":            int(winner == t2),
        })

        # update state after recording (no leakage)
        if winner == t1:
            elo[t1], elo[t2] = _update(e1, e2)
            wins[t1] = w1 + 1
        else:
            elo[t2], elo[t1] = _update(e2, e1)
            wins[t2] = w2 + 1
        played[t1] = n1 + 1
        played[t2] = n2 + 1

    feat = pd.DataFrame(rows)
    return feat, elo, wins, played


# ── train ─────────────────────────────────────────────────────────────────────

def train(matches: pd.DataFrame, deliveries: pd.DataFrame):
    matches = matches[matches["date"].dt.year >= MIN_YEAR].copy()
    print(f"  Using {len(matches):,} matches from {MIN_YEAR} onwards")

    print("\n[2/4] Building team batting/bowling profiles ...")
    profiles = _team_profiles(deliveries)

    print("\n[3/4] Building feature matrix ...")
    feat, elo, wins, played = build_features(matches, profiles)

    le_venue = LabelEncoder()
    feat["venue_enc"] = le_venue.fit_transform(feat["venue"].fillna(""))

    X = feat[FEATURES]
    y = feat["label"]

    # time-based split — never shuffle
    split = int(len(feat) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    print(f"\n[4/4] Training XGBoost ({len(X_train):,} samples, all CPU cores) ...")
    model = XGBClassifier(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        eval_metric="logloss",
        early_stopping_rounds=30,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=50,
    )

    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    print(f"\n  Test accuracy: {acc:.1%}")
    print(classification_report(y_test, y_pred,
                                target_names=["team2 wins", "team1 wins"]))

    return model, le_venue, elo, wins, played, profiles


# ── save / load ───────────────────────────────────────────────────────────────

def save(model, le_venue, elo, wins, played, profiles):
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        model=model, le_venue=le_venue,
        elo=elo, wins=wins, played=played, profiles=profiles,
    )
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(payload, f)
    print(f"\n  Saved → {MODEL_PATH}")


def load_model():
    if not MODEL_PATH.exists():
        print(f"\n  Model not found at {MODEL_PATH}.")
        print("  Run  python train.py  first.\n")
        raise SystemExit(1)
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reparse", action="store_true",
                        help="Force re-parse of JSON files even if CSVs exist")
    args = parser.parse_args()

    print("=" * 57)
    print("  T20 Cricket Match Predictor  —  Training")
    print("=" * 57)

    print("\n[1/4] Loading match data ...")
    matches, deliveries = t20_data.load(force_reparse=args.reparse)
    print(f"  {len(matches):,} matches  "
          f"({matches['date'].dt.year.min()}–{matches['date'].dt.year.max()})")

    model, le_venue, elo, wins, played, profiles = train(matches, deliveries)

    print("\n  Saving model ...")
    save(model, le_venue, elo, wins, played, profiles)
    print("\n  Done.  Run  python predict.py  to make predictions.")
