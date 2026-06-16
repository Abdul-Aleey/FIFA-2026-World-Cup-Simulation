# Architecture & Algorithm Design

## High-Level Pipeline

```
raw data (4 CSV files)
        │
        ▼
┌───────────────────┐
│  Data Preparation │  Clean dates, scores, drop nulls
└────────┬──────────┘
         │
         ▼
┌────────────────────────┐
│  Feature Strength      │  Weighted sum of FIFA features → z-score normalize
└────────┬───────────────┘
         │
         ▼
┌────────────────────────┐
│  Historical Strength   │  Aggregate results.csv since 2018 → z-score normalize
└────────┬───────────────┘
         │
         ▼
┌────────────────────────┐
│  Blended Strength      │  Adaptive weighted blend → scale × 1000
└────────┬───────────────┘
         │
         ▼
┌────────────────────────┐
│  predict_match()       │  Lambda model → goals, corners, cards, penalties
└────────┬───────────────┘
         │
    ┌────┴─────┐
    ▼          ▼
Group        Knockout
Stage        Stage
(72)         (32)
    │          │
    └────┬─────┘
         ▼
  Final Output (104 matches)
```

---

## Data Inputs

| File | Rows | Key columns |
|---|---|---|
| `group_fixtures.csv` | 72 | `match_id`, `group`, `home_team`, `away_team` |
| `knockout_slots.csv` | 32 | `match_id`, `round`, `slot_home`, `slot_away` |
| `featureranking.csv` | 48 | FIFA rank, squad value, WC history, form stats |
| `results.csv` | ~50k+ | `date`, `home_team`, `away_team`, `home_score`, `away_score` |

---

## Stage 1 — Data Preparation

**Historical results (`results.csv`):**
- Parse `date` column with `pd.to_datetime(errors="coerce")`
- Drop rows missing `date`, `home_team`, `away_team`, `home_score`, or `away_score`
- Cast scores to `int` after coercing non-numeric values
- Filter to matches from **2018-01-01 onward** for all strength calculations

**Feature data (`featureranking.csv`):**
- Cast all numeric columns with `pd.to_numeric(errors="coerce")`
- Fill remaining NaN values with column means (`fillna(mean(numeric_only=True))`)
- Drop the `version` column if present

---

## Stage 2 — Feature Strength Score

Each of the 48 qualified teams receives a raw `feature_strength` score:

```
feature_strength =
    fifa_points_pre_tournament      × 0.45
  − fifa_rank_pre_tournament        × 2.0
  + wins_last_4y                    × 25
  − losses_last_4y                  × 15
  + draws_last_4y                   × 5
  + goals_scored_last_4y            × 20
  − goals_received_last_4y          × 20
  + squad_total_market_value_eur    × 0.000001
  + world_cup_titles_before         × 120
  + world_cup_participations_before × 12
  + groups_passed_before            × 10
  + round16_before                  × 12
  + quarterfinals_before            × 18
  + semifinals_before               × 25
  + finals_before                   × 35
  + is_host                         × 80
```

Then **z-score normalize** across all 48 teams:

```
feature_strength_norm = (feature_strength − mean) / std
```

**Design rationale:**
- FIFA points and rank capture current form and official standing
- Market value is a proxy for squad quality and depth
- WC round progression rewards historically elite nations more than mere participants
- Host bonus (+80 in raw space) reflects home advantage in major tournaments

---

## Stage 3 — Historical Strength Score

From `results.csv` (since 2018), each match is split into two team-level rows:

```
home record:  team=home_team, goals_for=home_score, goals_against=away_score
away record:  team=away_team, goals_for=away_score, goals_against=home_score
```

Per-team aggregates:

```
historical_strength =
    hist_wins       × 30
  + hist_draws      × 8
  − hist_losses     × 18
  + hist_goal_diff  × 18
  + hist_goals_for  × 10
  − hist_goals_against × 10
```

Then **z-score normalize** across all ~284 teams found in the dataset:

```
historical_strength_norm = (historical_strength − mean) / std
```

Only the 48 qualified teams are merged into the final model; unqualified teams contribute to the normalization baseline but are otherwise unused.

---

## Stage 4 — Adaptive Blended Strength

The two normalized scores are blended with a weight that depends on how much historical data exists for each team:

```
history_weight =
    0.35   if matches_played ≥ 25
    0.25   if matches_played ≥ 15
    0.15   if matches_played ≥  8
    0.08   otherwise
```

```
strength_score = (1 − history_weight) × feature_strength_norm
               +      history_weight  × historical_strength_norm
```

Finally rescaled:

```
strength_score = strength_score × 1000
```

This gives a practical working range of roughly **−800 to +2400** across the 48 teams, making the lambda formula (below) numerically stable.

**Design rationale:**  
Teams with 25+ matches since 2018 have demonstrated their level on the pitch — their actual results deserve more weight than pre-tournament ratings. Teams with sparse data (e.g. some CONCACAF or OFC sides) rely almost entirely on FIFA features.

---

## Stage 5 — Match Prediction Function (`predict_match`)

### Expected Goals (Lambda Model)

```python
diff = strength_map[home_team] − strength_map[away_team]

home_lambda = max(0.25, 1.30 + diff / 650)
away_lambda = max(0.25, 1.10 − diff / 650)
```

- The **1.30 / 1.10** base values encode a small home advantage
- The **650 divisor** controls sensitivity: a strength gap of 650 points shifts expected goals by ±1.0
- The **0.25 floor** prevents degenerate zero-goal predictions for heavy underdogs

Predicted goals are rounded to integers: `home_goals = round(home_lambda)`

### Close Match Logic (`abs(diff) < 80`)

A threshold of 80 strength points defines an "evenly matched" game:

- **Group stage**: both teams are set to `round((home_lambda + away_lambda) / 2)` — this increases the frequency of realistic draws between similar teams
- **Knockout stage**: both teams are set to `round((home_lambda + away_lambda) / 2)` clamped to 1–2, then the match goes straight to penalties — reflecting that close knockout ties often finish level after 90 minutes

### Zero-Zero Fix

If both predicted goals round to 0 and it is not a close match:
```
diff > 0 → 1-0  (home wins)
diff < 0 → 0-1  (away wins)
```
This avoids an unrealistic 0-0 for a clearly stronger team.

### Knockout Penalty Logic

When a knockout match ends level:
```
winner = home_team  if home_strength ≥ away_strength
winner = away_team  otherwise

home_penalties = 5, away_penalties = 4  (if winner = home)
home_penalties = 4, away_penalties = 5  (if winner = away)
```

A fixed 5-4 scoreline is used rather than sampling — this keeps output deterministic and readable.

### Match Statistics

```
corners      = clamp(round(8 + abs(diff) / 250), 4, 16)
yellow_cards = clamp(round(3 + abs(diff) / 400), 1, 9)
red_cards    = 1  if abs(diff) > 700  else  0
```

Higher strength gaps produce more corners (dominant team attacks more) and slightly more cards (more fouls from weaker team defending). Red cards only appear in heavily one-sided matches.

---

## Stage 6 — Group Stage

### Predicting Matches
All 72 group fixtures from `group_fixtures.csv` are passed through `predict_match(knockout=False)`.

### Building Standings
Points, goals, and goal difference are accumulated for each team. Final group table sort order (highest priority first):

1. Points (3 for win, 1 for draw)
2. Goal difference
3. Goals scored
4. Wins
5. Blended strength score (tiebreaker of last resort)

### Qualification
From each of the 12 groups:
- **Position 1** → Group winner (12 teams)
- **Position 2** → Runner-up (12 teams)
- **Position 3** → Enters best-third-place pool

The **best 8 third-placed teams** are ranked globally across all 12 groups using the same 5-criterion sort and advance to the Round of 32.

---

## Stage 7 — Knockout Slot Resolution

`knockout_slots.csv` uses text placeholders for each match slot, for example:

```
Winner Group A
Runner-up Group B
Best 3rd (Groups A/B/C/D/F)
Winner Match 73
```

`resolve_slot()` converts each placeholder to an actual team name by:

1. Looking up the slot text in `slot_map` (populated during group stage and after each knockout match)
2. Direct team name match (already a known team)
3. `Best 3rd` slots: match the allowed group letters against the remaining best-third-place pool and consume the top-ranked available team
4. After every knockout match, `slot_map` is updated with `Winner Match {id}` and `Loser Match {id}` entries for later rounds

---

## Stage 8 — Knockout Stage

All 32 knockout matches from `knockout_slots.csv` are processed **in `match_id` order** (critical — later rounds reference earlier results).

For each match:
1. Resolve `slot_home` and `slot_away` to team names
2. Call `predict_match(knockout=True)`
3. Record result and update `slot_map` with winner and loser

Rounds in order: Round of 32 → Round of 16 → Quarter-finals → Semi-finals → Third-place playoff → Final

---

## Stage 9 — Output Format

Group and knockout results are standardised into a single DataFrame with 104 rows:

| Column | Group stage | Knockout stage |
|---|---|---|
| `penalties` | Always `False` | `True` if tied after normal time |
| `winning_team` | `home` / `away` / `draw` | `home` / `away` (never `draw`) |
| `winner_team_name` | Team name or blank (draw) | Always a team name |
| `score` | `'2-1'` format | `'1-1'` format (pre-penalty score) |

The `score` column is prefixed with `'` to prevent spreadsheet software from misreading scorelines like `1-0` as dates.

---

## Reproducibility

The model is fully **deterministic** — no random sampling is used. Running the notebook from top to bottom always produces identical results. This is intentional: the goal is an explainable, point-estimate prediction rather than a probabilistic simulation.
