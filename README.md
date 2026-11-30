# Football Quant Predictor

> 🌐 Language / Lingua: **English** | [Italiano](README.it.md)

Production-grade quantitative football match modeling, probability calibration, and Value Betting engine focused on **Serie A** (`I1`) with an extensible multi-league architecture ready for **UEFA Champions League** (`CL`).

> **Guiding Principle:** The objective is **not** to maximize classification accuracy (1X2 hit rate), but to **minimize multiclass Log-Loss and Brier Score** (probability calibration) so Expected Value ($EV$), Closing Line Value ($CLV$), and Fractional Kelly bankroll sizing are mathematically coherent.

---

## 1. Architecture Overview (Medallion + Strict Anti-Leakage)

```text
football-data.co.uk (7 seasons incl. live 26/27 + HxG/AxG + Max/BFE/Pinnacle odds)
  + ESPN Public Soccer API (European Cups/Coppa Italia schedules + live Serie A/UCL odds)
  + Optional API-Football v3 (live injuries/suspensions/lineups)
  + Optional The Odds API v4 (15+ bookmakers live multi-book line shopping)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ BRONZE LAYER  (data/bronze/*.csv + cached JSON)          │
│ Raw immutable seasonal match/xG/odds + cup schedules     │
└──────────────────────────────────────────────────────────┘
        │  Entity Resolution (config/team_mapping.yaml)
        ▼
┌──────────────────────────────────────────────────────────┐
│ SILVER LAYER  (data/silver/football.duckdb + .parquet)   │
│ Tables: silver_teams, silver_matches (xG + sharp/max     │
│ odds + O/U 2.5), silver_cup_matches (UCL/UEL/UECL/Coppa) │
└──────────────────────────────────────────────────────────┘
        │  Point-in-Time Engine (strictly match_date < t)
        ▼
┌──────────────────────────────────────────────────────────┐
│ GOLD LAYER    (data/gold/features.parquet + DuckDB view) │
│ 91 leak-free pre-match features:                         │
│ • xG / xGA EMAs (5/10, overall & venue) + GF-xG overperf │
│ • True cross-competition rest days, midweek Europe flags │
│ • 14-day fixture congestion & upcoming UCL/UEL turnover  │
│ • Goals/SOT/Points EMAs & Elo ratings                    │
└──────────────────────────────────────────────────────────┘
        │  Expanding-Window Walk-Forward Validation
        ▼
┌──────────────────────────────────────────────────────────┐
│ MODELING, AVAILABILITY & LINE SHOPPING ENGINE            │
│ • Dixon-Coles (log-space MLE, analytical grad, warmstart)│
│ • Calibrated LightGBM (chronological FrozenEstimator)    │
│ • Log-Loss Ensemble + Squad Availability Adjuster        │
│ • Bayesian Market-Prior Shrinkage + Soft-Line Shopping   │
└──────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ SERVING & ANALYTICS                                      │
│ • FastAPI (/predict, /fixtures/upcoming, /line-shop,     │
│            /value-bets, /backtest/summary, /metrics)     │
│ • Streamlit + Plotly Dashboard (4 interactive tabs)      │
└──────────────────────────────────────────────────────────┘
```

### Key Competitive Capabilities
1. **Live Season (`2627`) + xG/xGA + Cross-Competition European Fatigue:**
   - Ingests 7 Serie A seasons (`2020/21`–`2026/27`, **2,400 matches**), using native `HxG/AxG` where available (`2627`) and a deterministic match-local shot-to-xG proxy on earlier seasons.
   - Ingests **760+ European Cup (UCL/UEL/UECL) & Coppa Italia fixtures** via ESPN's zero-key API to compute true cross-competition `true_rest_days`, `played_midweek_europe`, `matches_last_14d`, and pre-scheduled `upcoming_europe_4d` turnover risk.
2. **Squad Availability, Injuries & Official Lineups (`ingestion/availability.py`):**
   - Resilient **API-Football v3** client (`FQP_API_FOOTBALL_KEY`, free tier 100 req/day) + zero-key ESPN roster fallback + interactive UI/API absence overrides.
   - Bounded concave log-space intensity adjustments ($\lambda' = \lambda e^{-\Delta_{\text{att}, h} + \Delta_{\text{def}, a}}$) update Dixon-Coles score matrices and shift Ensemble 1X2 probabilities coherently.
3. **Bayesian Market-Prior Shrinkage & Multi-Bookmaker Line Shopping (`betting/line_shopping.py`, `ingestion/odds_api.py`):**
   - Combines our calibrated statistical ensemble with devigged sharp market probabilities via a log-linear opinion pool:
     $$p_{\text{anchored}} \propto p_{\text{sharp}}^{1-\omega} \cdot p_{\text{model}}^{\omega}$$
     where $\omega \in [0, 1]$ is optimized strictly chronologically on validation Log-Loss.
   - Screens soft bookmakers (live via **The Odds API v4** `FQP_ODDS_API_KEY` + ESPN DraftKings fallback, and historically via `MaxH/MaxD/MaxA`) + evaluates **Over/Under 2.5** and **BTTS** 2-way markets.

---

## 2. Empirical Walk-Forward Backtest Results (Real Serie A Data)

Ingested **7 Serie A seasons** (`2020/21`–`2026/27` YTD, **2,400 matches**, **29 clubs**) + **760 cross-competition European/Coppa fixtures**.
Strict expanding-window Walk-Forward Backtest across **`2024/25`, `2025/26`, and `2026/27` YTD** (**880 out-of-sample matches**, periodic refits every 28 days, **zero data leakage**):

### Probabilistic Calibration (880 Out-of-Sample Matches)

| Model / Benchmark | Multiclass Log-Loss (↓) | Multiclass Brier Score (↓) | ECE (↓) |
| :--- | :---: | :---: | :---: |
| **Market Opening (Power Devigged)** | **0.95350** | **0.56593** | 0.01784 |
| **Pinnacle Closing Line (Power Devigged)** | **0.95393** | 0.56654 | — |
| **Market-Anchored Bayesian Ensemble** | **0.95447** | **0.56651** | 0.01860 |
| **Dixon-Coles (Time-Decayed MLE)** | 0.97376 | 0.57937 | — |
| **Pure Statistical Ensemble (DC + LGBM)** | 0.97772 | 0.58191 | **0.01720** |
| **Calibrated LightGBM (91 Gold Features)** | 0.99954 | 0.59595 | — |
| Naive Uniform Baseline ($\ln 3$, $2/3$) | 1.09861 | 0.66667 | — |

### Betting & Closing Line Value Comparison (880 Out-of-Sample Matches)

| Strategy | Bets | Win Rate | Final Bankroll (€1k) | ROI % | Yield % | Max Drawdown | CLV Raw / No-Vig | % Beat Close |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Market-Anchored + Best Line (`MaxH/D/A`)** | **180** | **30.00%** | **€1,039.48** | **+3.95%** | **+4.59%** | **14.73%** | **+7.37% / +3.31%** | **73.33%** |
| Pure Ensemble vs Pinnacle Open (Baseline) | 739 | 26.66% | €195.95 | -80.41% | -16.92% | 89.06% | -0.44% / -3.72% | 44.93% |

### Per-Season Line Shopping Breakdown
- **`2024/25`** (380 matches): 129 bets, Yield `-0.08%` (vs `-16.95%` pure baseline)
- **`2025/26`** (380 matches): 34 bets, Yield **`+4.54%`** (vs `-23.44%` pure baseline)
- **`2026/27` YTD** (120 matches, native `HxG`/`AxG`): 17 bets, Yield **`+68.58%`** (pure Ensemble also **`+4.09%`**)

---

## 3. Quickstart

### Install Dependencies (`uv`)
```bash
uv sync --extra dev
```

### Optional Live API Keys (`.env`)
Copy `.env.example` to `.env`. The app works **out-of-the-box with zero keys** (using ESPN live schedules, European cups, and DraftKings odds), and automatically upgrades when free-tier keys are provided:
- `FQP_ODDS_API_KEY` — [The Odds API](https://the-odds-api.com/) free tier (500 req/month) for Pinnacle + 15+ soft bookmakers.
- `FQP_API_FOOTBALL_KEY` — [API-Football](https://www.api-football.com/) free tier (100 req/day) for live injuries, suspensions & confirmed starting XIs.

### Run End-to-End Pipeline
```bash
# 1. Ingest 7 seasons of Serie A (incl. xG & Max odds) + European/Coppa schedules
uv run python scripts/run_ingestion.py

# 2. Build 91 leak-free Gold features & train production Ensemble bundle
uv run python scripts/run_training.py --rebuild-features

# 3. Execute Walk-Forward Backtest (Pure vs Market-Anchored Line Shopping)
uv run python scripts/run_backtest.py
```

### Start FastAPI Server
```bash
uv run uvicorn football_predictor.api.main:app --host 127.0.0.1 --port 8000 --reload
```
Swagger UI: `http://127.0.0.1:8000/docs` (endpoints: `/health`, `/teams`, `/fixtures/upcoming`, `/predict`, `/line-shop`, `/value-bets`, `/backtest/summary`, `/metrics`).

### Launch Streamlit Dashboard (4 Tabs)
```bash
uv run streamlit run src/football_predictor/dashboard/app.py
```

### Quality & Verification
```bash
uv run pytest -v
uv run ruff check src scripts tests
```
