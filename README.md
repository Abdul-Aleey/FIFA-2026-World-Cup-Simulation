# FIFA World Cup 2026 Match Prediction Simulator

A data-driven simulation of the FIFA World Cup 2026, predicting scores, standings, and match statistics for all 104 matches for datacamp competition— group stage through the Final.

---

## Overview

This project builds a **blended team strength model** by combining:

- **Feature-based strength** — FIFA ranking, squad market value, World Cup history, recent wins/losses/goals
- **Historical strength** — real match results since 2018 from a large international results dataset

Using this combined score, the simulator predicts every match in the tournament: scoreline, corners, yellow/red cards, winner, and penalty shootout outcomes for knockout ties.

**Predicted Winner: Spain** (beats Argentina on penalties in the Final)

---

## Project Structure

```
FIFA-Analytics/
├── FIFA_2026_simulation.ipynb   # Main simulation notebook
├── data/
│   ├── group_fixtures.csv       # 72 group-stage fixtures (teams, venues, dates)
│   ├── knockout_slots.csv       # 32 knockout fixtures with slot definitions
│   ├── featureranking.csv       # Team features: FIFA rank, squad value, WC history
│   └── results.csv              # Historical international match results
├── requirements.txt
├── ARCHITECTURE.md
├── .gitignore
└── README.md
```

---

## How It Works

### 1. Data Preparation
- Load historical match results and clean dates, scores, and missing values
- Load team feature data: FIFA ranking, squad market value, age, World Cup history, host status

### 2. Feature Strength Score
Each team gets a `feature_strength` score computed as a weighted sum of:

| Feature | Weight |
|---|---|
| FIFA points | +0.45 |
| FIFA rank | −2.0 per rank |
| Wins (last 4 years) | +25 each |
| Losses (last 4 years) | −15 each |
| Goals scored (last 4 years) | +20 each |
| Goals conceded (last 4 years) | −20 each |
| Squad market value (EUR) | +0.000001 per EUR |
| World Cup titles | +120 each |
| World Cup participations | +12 each |
| Historical WC round progression | +10 to +35 per round |
| Host nation bonus | +80 |

### 3. Historical Strength Score
From ~284 teams in the historical dataset (since 2018):

| Metric | Weight |
|---|---|
| Win | +30 |
| Draw | +8 |
| Loss | −18 |
| Goal difference | +18 per goal |
| Goals scored | +10 each |
| Goals conceded | −10 each |

### 4. Blended Strength Score
Both scores are normalized (z-score) and blended based on how much historical data exists for each team:

| Matches available | Historical weight |
|---|---|
| ≥ 25 matches | 35% historical + 65% features |
| 15–24 matches | 25% historical + 75% features |
| 8–14 matches | 15% historical + 85% features |
| < 8 matches | 8% historical + 92% features |

### 5. Match Prediction
For each match, expected goals are derived from the strength difference:

```
home_lambda = max(0.25, 1.30 + diff / 650)
away_lambda = max(0.25, 1.10 - diff / 650)
```

Additional prediction logic:
- **Group stage**: draws are allowed; close matches (diff < 80) tend toward equal scores
- **Knockout stage**: no draws — tied matches go to penalties; winner determined by strength

Match statistics are also predicted:
- **Corners**: `8 + abs(diff) / 250` (capped 4–16)
- **Yellow cards**: `3 + abs(diff) / 400` (capped 1–9)
- **Red cards**: 0 normally, 1 for large mismatches (diff > 700)

### 6. Tournament Flow

```
Group Stage (72 matches)
        ↓
Group Standings (points → goal diff → goals scored → strength)
        ↓
Qualification: 12 group winners + 12 runners-up + 8 best third-place teams
        ↓
Knockout Stage (32 matches)
Round of 32 → Round of 16 → Quarter-finals → Semi-finals → Final
```

---

## Output

The notebook produces predictions for all **104 matches** with these columns:

| Column | Description |
|---|---|
| `match_id` | Unique match number |
| `round` | Tournament round |
| `home_team` | Home team name |
| `away_team` | Away team name |
| `home_score` | Predicted home goals |
| `away_score` | Predicted away goals |
| `score` | Scoreline (e.g. `2-1`) |
| `corners` | Predicted total corners |
| `yellow_cards` | Predicted yellow cards |
| `red_cards` | Predicted red cards |
| `winning_team` | `home` / `away` / `draw` |
| `winner_team_name` | Name of winning team |
| `penalties` | `True` if decided by penalties |


---

## Requirements

```
pandas
numpy
```

Install with:

```bash
pip install -r requirements.txt
```

---

## Usage

1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Open `FIFA_2026_simulation.ipynb` in Jupyter Notebook or JupyterLab
4. Run all cells from top to bottom

The notebook runs fully sequentially — each section depends on the previous one.

---

## Data Sources

| File | Description |
|---|---|
| `group_fixtures.csv` | Official FIFA 2026 group-stage schedule |
| `knockout_slots.csv` | Knockout bracket with slot placeholders |
| `featureranking.csv` | Team-level features curated for the 48 qualified nations |
| `results.csv` | International match results dataset |

---

## Key Design Decisions

- **No Poisson sampling** — scores are deterministic from expected goals, keeping results reproducible and explainable
- **Adaptive blending** — teams with richer match histories lean more on actual results; teams with sparse data rely more on pre-tournament features
- **Penalty logic** — knockout ties always produce a winner using team strength as the tiebreaker, with a fixed 5-4 penalty score
- **Third-place qualification** — the best 8 third-placed teams are ranked globally (not by group) before knockout slot assignment
