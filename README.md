# t20-predictor

A machine learning model for predicting T20 cricket match outcomes.

Trained on ball-by-ball data from [Cricsheet](https://cricsheet.org), covering T20 internationals, IPL, and PSL. Features ELO ratings, batting/bowling profiles, venue encoding, and toss modelling.

---

## Quickstart (Windows)

**Prerequisites:** [Python 3.10+](https://www.python.org/downloads/) — tick *Add to PATH* during install.

```
SETUP.bat   install Python packages
TRAIN.bat   download data + train model  (~5 min)
PREDICT.bat predict a match
ANALYZE.bat leaderboards, head-to-head, form guide
```

Or from the command line:

```bash
python train.py
python predict.py
python predict.py --t1 "India" --t2 "Pakistan" --venue "Eden Gardens" --toss India --decision bat
python analyze.py
```

---

## How it works

### Data

Cricsheet JSON files are downloaded automatically the first time you run `train.py`. Three sources are pulled:

- T20 internationals (all men's)
- IPL
- PSL

Raw JSON is parsed into `data/matches.csv` and `data/deliveries.csv` and cached — subsequent runs skip the download entirely.

### Features

| Feature | Description |
|---|---|
| `elo_diff` | ELO gap between the two teams |
| `wr_diff` | Historical win-rate gap |
| `avg_score_diff` | Batting strength gap (avg innings runs) |
| `avg_wickets_diff` | Batting depth gap (avg wickets lost) |
| `toss_win` | Did team 1 win the toss? |
| `bat_first` | Is team 1 batting first? |
| `venue_enc` | Label-encoded venue |

ELO ratings are updated *after* each match is recorded, so no future data leaks into the features.

### Model

XGBoost classifier with early stopping, trained on an 80/20 time-split (earliest 80% of matches for training, most recent 20% for evaluation). Expected accuracy is **63–67%** — roughly where professional models sit for T20 cricket, a format with a high upset rate.

---

## Project layout

```
t20-predictor/
├── t20_data.py          download and parse Cricsheet JSON
├── train.py             feature engineering + model training
├── predict.py           match prediction CLI
├── analyze.py           stats explorer
├── notebooks/
│   └── explore.ipynb    visualisations and ad-hoc analysis
├── data/                auto-created on first run
│   ├── raw_json/        individual match JSON files
│   ├── matches.csv      parsed match summary
│   └── deliveries.csv   ball-by-ball data
└── models/
    └── model.pkl        saved model + lookup tables
```

---

## Retraining

```bash
# normal retrain (uses cached CSVs if present)
python train.py

# force re-parse of all JSON files (e.g. after Cricsheet updates)
python train.py --reparse
```

---

## Notes

- Accuracy sits around 63–67%. T20 cricket has a high variance — a single over can swing a match.
- Venue encoding is based on historical data. Neutral venues or venues with few matches will default to a generic encoding.
- Team names must match exactly as they appear in the data. Use `analyze.py → leaderboard` to see the full list.
