"""Bilingual (Italian / English) translations and explanatory hints for the Streamlit dashboard."""

from __future__ import annotations

from typing import Literal

LangCode = Literal["it", "en"]

TRANSLATIONS: dict[LangCode, dict[str, str]] = {
    "it": {
        "app_title": "⚽ Football Quant Predictor — Motore Quantitativo Serie A & UCL",
        "language_label": "🌐 Lingua / Language",
        "tab_live": "Partite Live & Line Shopping",
        "tab_predictor": "Predittore & Assenze",
        "tab_backtest": "Backtest & Calibrazione",
        "tab_ratings": "Power Ratings Squadre",
        "missing_artifacts_err": (
            "Modello o database Silver non trovati. Esegui prima `scripts/run_ingestion.py` "
            "e `scripts/run_training.py`."
        ),
        # Tab 1: Live Fixtures
        "live_help_title": "ℹ️ Come leggere questa schermata",
        "live_help_body": (
            "Scarica automaticamente il calendario delle **prossime partite** di Serie A o Champions League, "
            "calcola le probabilità calibrate usando xG, Elo e fatica europea, e confronta le quote del "
            "mercato sharp con i bookmaker soft (**Line Shopping**). Il parametro **ω** regola quanto "
            "pesare il modello statistico rispetto al mercato sharp."
        ),
        "competition": "Competizione",
        "comp_serie_a": "Serie A (Live)",
        "comp_ucl": "UEFA Champions League",
        "horizon_days": "Orizzonte (giorni)",
        "bankroll": "Bankroll (€)",
        "model_weight_sharp": "Peso Modello vs Mercato Sharp (ω)",
        "model_weight_help": "0 = 100% mercato sharp senza aggio; 1 = 100% modello statistico puro.",
        "sources_caption": (
            "Sorgenti attive: **ESPN Calendario Live & Quote DraftKings** (senza API key) | "
            "**The Odds API (15+ bookmaker):** {odds_status} | "
            "**API-Football (Infortuni/Formazioni):** {apif_status}"
        ),
        "status_active": "✅ attiva",
        "status_opt_odds": "⚪ opzionale (.env FQP_ODDS_API_KEY)",
        "status_opt_apif": "⚪ opzionale (.env FQP_API_FOOTBALL_KEY)",
        "fetch_avail_cb": "Scarica formazioni ufficiali / infortuni (API-Football o ESPN)",
        "load_fixtures_btn": "Carica Prossime Partite",
        "loading_fixtures": "Scaricamento calendario live, quote e contesto coppe europee...",
        "no_fixtures_info": "Nessuna partita trovata nell'orizzonte selezionato (o offline).",
        "upcoming_header": "Calendario Prossime Partite ({n} trovate)",
        "scanner_header": "Scanner Value Bet Multi-Bookmaker (Ancorato al Mercato)",
        "no_live_vb_info": (
            "Nessuna Value Bet qualificata sopra soglia con le quote live attuali "
            "(configura `FQP_ODDS_API_KEY` in `.env` per confrontare 15+ bookmaker soft vs Pinnacle)."
        ),
        "col_date": "Data",
        "col_match": "Partita",
        "col_p_1x2": "Prob. 1 / X / 2",
        "col_fair_1x2": "Quote Fair (1 / X / 2)",
        "col_o25_btts": "Over 2.5 / Goal",
        "col_true_rest": "Riposo Vero (C/T)",
        "col_alerts": "Alert Coppe / Assenze",
        "col_line_shop": "Segnale Line Shopping",
        "col_outcome": "Esito",
        "col_best_book": "Miglior Bookmaker",
        "col_best_odd": "Quota Migliore",
        "col_sharp_odd": "Quota Sharp",
        "col_anchored_fair": "Quota Fair Ancorata",
        "col_ev_pct": "EV (%)",
        "col_kelly_eur": "Puntata Kelly (€)",
        "badge_euro_home": "🏠 Coppe Midweek",
        "badge_euro_away": "✈️ Coppe Midweek",
        "badge_up_home": "🏠 UCL/UEL ≤4g",
        "badge_up_away": "✈️ UCL/UEL ≤4g",
        "badge_absences": "🏥 Assenze ({h}/{a})",
        "signal_pass": "Passa (miglior {out} EV {ev:+.1f}%)",
        "days_suffix": "g",
        # Tab 2: Match Predictor
        "pred_help_title": "ℹ️ Come funziona il Predittore & Correttore Assenze",
        "pred_help_body": (
            "Seleziona due squadre e inserisci le quote del tuo bookmaker. Se attivi lo **Shrinkage "
            "Bayesiano** e inserisci anche le quote sharp (es. Pinnacle), il sistema filtra il rumore "
            "statistico e segnala solo veri disallineamenti (**EV > soglia**). Nell'expander Assenze "
            "puoi simulare infortuni o squalifiche di giocatori chiave."
        ),
        "pred_subheader": "Selezione Partita, Assenze & Quote Multi-Bookmaker",
        "home_team": "Squadra Casa",
        "away_team": "Squadra Trasferta",
        "match_date": "Data Partita",
        "distinct_teams_warn": "Seleziona due squadre diverse.",
        "abs_expander": "🏥 Infortuni, Squalifiche & Turnover (Correttore Rosa)",
        "abs_caption": (
            "Aggiungi eventuali assenze chiave: il modello ricalcola in log-space le intensità "
            "Dixon-Coles (λ, μ), la matrice dei punteggi e le probabilità 1X2 in tempo reale."
        ),
        "abs_count_label": "{team} — N. Assenze / Infortuni",
        "player_lbl": "Giocatore",
        "role_lbl": "Ruolo",
        "weight_lbl": "Peso",
        "status_lbl": "Stato",
        "imp_star": "Top/Star",
        "imp_starter": "Titolare",
        "imp_rotation": "Riserva",
        "status_out": "Out",
        "status_questionable": "In dubbio",
        "odds_section_hdr": "**Quote 1X2 — Confronto Sharp vs Bookmaker Soft (Line Shopping)**",
        "soft_odd_1": "Quota Bookmaker 1 (Casa)",
        "soft_odd_x": "Quota Bookmaker X (Pareggio)",
        "soft_odd_2": "Quota Bookmaker 2 (Trasferta)",
        "use_sharp_cb": (
            "Usa Bayesian Market-Anchored Shrinkage (ancora il modello alle quote sharp Pinnacle)"
        ),
        "sharp_odd_1": "Quota Sharp 1 (Pinnacle)",
        "sharp_odd_x": "Quota Sharp X (Pinnacle)",
        "sharp_odd_2": "Quota Sharp 2 (Pinnacle)",
        "omega_short": "Peso Modello ω",
        "secondary_expander": "⚽ Quote Opzionali Over/Under 2.5 e Goal/NoGoal (BTTS)",
        "odd_o25": "Quota Over 2.5",
        "odd_u25": "Quota Under 2.5",
        "odd_btts_y": "Quota Goal (BTTS Sì)",
        "odd_btts_n": "Quota NoGoal (BTTS No)",
        "devig_method": "Metodo Rimozione Aggio (Devigging)",
        "min_ev_slider": "Soglia Minima EV (%)",
        "kelly_slider": "Moltiplicatore Fractional Kelly",
        "context_caption": (
            "**Contesto Pre-Match ({d}):** "
            "Riposo vero (tutte le coppe) **{h}: {hr}g** | **{a}: {ar}g** • "
            "Partite ultimi 14g: **{h14} vs {a14}** • "
            "xG EMA(5): **{hxg:.2f} vs {axg:.2f}** • "
            "Penalità Assenze (att/dif): **{hpen}** vs **{apen}**"
        ),
        "kpi_home": "Casa (1)",
        "kpi_draw": "Pareggio (X)",
        "kpi_away": "Trasferta (2)",
        "kpi_ou": "Over 2.5 / Under 2.5",
        "kpi_btts": "Goal / NoGoal (BTTS)",
        "fair_prefix": "Fair",
        "vig_prefix": "Aggio",
        "vb_anchored_banner": (
            "**VALUE BET ANCORATA AL MERCATO: {out}** @ **{odd:.2f}** "
            "(vs Sharp {sharp:.2f}) | EV: **+{ev:.2f}%** | "
            "Prob. Ancorata: **{prob:.1f}%** (Fair {fair:.2f}) | "
            "Puntata Kelly: **€{stake:.2f}** ({frac:.2f}% del bankroll)"
        ),
        "no_vb_anchored": "Nessuna Value Bet ancorata sopra la soglia +{thr:.1f}% di EV.",
        "vb_pure_banner": (
            "**SEGNALE VALUE BET: {out}** @ **{odd:.2f}** | "
            "EV: **+{ev:.2f}%** | Puntata Kelly: **€{stake:.2f}**"
        ),
        "no_vb_pure": "Nessuna Value Bet positiva sopra la soglia +{thr:.1f}% di EV.",
        "col_model_raw": "Modello Puro (%)",
        "col_sharp_fair": "Mercato Sharp (%)",
        "col_anchored_prob": "Prob. Ancorata (%)",
        "col_soft_odd": "Quota Bookie",
        "col_model_prob": "Prob. Modello (%)",
        "col_mkt_fair": "Mercato Fair (%)",
        "col_model_fair": "Fair Odd Modello",
        "col_value_bet": "Value Bet",
        "yes_lbl": "SÌ",
        "no_lbl": "NO",
        "secondary_hdr": "**Mercati Secondari (Over/Under 2.5 & Goal/NoGoal)**",
        "col_market": "Mercato",
        "hm_title": "Matrice Probabilità Risultati Esatti Dixon-Coles (%)",
        "hm_x": "Gol {away}",
        "hm_y": "Gol {home}",
        "hm_color": "Prob (%)",
        "top5_title": "Top 5 Risultati Esatti Più Probabili",
        "col_scoreline": "Risultato",
        "col_prob_pct": "Probabilità (%)",
        # Tab 3: Backtest & Calibration
        "bt_missing": "Report backtest non trovato. Esegui prima `scripts/run_backtest.py`.",
        "bt_help_title": "ℹ️ Come leggere Backtest, Calibrazione e CLV",
        "bt_help_body": (
            "Il backtest è **Walk-Forward rigoroso** (addestra solo sul passato, riaddestra ogni 28 giorni). "
            "Confronta la strategia base (*Ensemble Puro vs Pinnacle*, linea rossa) con il **Line Shopping "
            "Ancorato al Mercato** (linea verde). **Log-Loss** e **Brier** più bassi = probabilità migliori; "
            "**CLV positivo** = quote prese mediamente più alte della chiusura di Pinnacle."
        ),
        "bt_subheader": (
            "Validazione Walk-Forward — Stagioni {seasons} "
            "({n_matches} partite out-of-sample, {n_refits} riaddestramenti periodici)"
        ),
        "m_anc_ll": "Log-Loss Ancorato",
        "m_pin_ll": "Log-Loss Pinnacle Close",
        "m_ens_ll": "Log-Loss Ensemble Puro",
        "m_anc_ece": "ECE Ancorato",
        "m_shop_roi": "Line Shop ROI / Yield",
        "m_shop_clv": "Line Shop CLV (Raw/NoVig)",
        "eq_title": "Curva Equity Bankroll: Line Shopping vs Baseline Pura",
        "eq_shop_name": "Market-Anchored + Miglior Quota (Max)",
        "eq_pure_name": "Ensemble Puro vs Pinnacle Open",
        "eq_init_line": "Bankroll Iniziale",
        "eq_y": "Bankroll (€)",
        "cal_title": "Reliability Diagram (Curva di Calibrazione)",
        "cal_perfect": "Calibrazione Perfetta",
        "cal_x": "Probabilità Media Prevista",
        "cal_y": "Frequenza Reale Osservata",
        "comp_hdr": "Confronto Strategie e Calibrazione",
        "col_strategy": "Modello / Strategia",
        "season_hdr": "Dettaglio per Stagione",
        "fi_hdr": "Top 15 Feature Più Importanti in LightGBM (xG, Elo & Coppe Europee)",
        "fi_title": "Importanza Split LightGBM",
        # Tab 4: Power Ratings
        "rat_missing": "Modello non trovato. Esegui prima `scripts/run_training.py`.",
        "rat_help_title": "ℹ️ Come leggere i Power Ratings Dixon-Coles",
        "rat_help_body": (
            "Ogni squadra ha due parametri latenti stimati sui gol con decadimento temporale: "
            "**Attacco (α)** (>1 significa attacco sopra la media) e **Difesa (β)** (<1 significa "
            "subire meno gol della media). L'asse Y è invertito così le **squadre migliori sono in alto a destra**."
        ),
        "rat_subheader": (
            "Power Ratings Latenti Dixon-Coles "
            "(Vantaggio Casa γ = {gamma:.4f}, Correlazione Bassi Punteggi ρ = {rho:.4f})"
        ),
        "rat_x": "Forza d'Attacco (α — più alto = attacco migliore)",
        "rat_y": "Debolezza Difensiva (β — più basso = subisce meno gol)",
        "rat_power": "Forza Complessiva",
        "rat_title": "Quadrante Attacco vs Difesa (Alto-Destra = Attacco Forte & Difesa Solida)",
    },
    "en": {
        "app_title": "⚽ Football Quant Predictor — Serie A & UCL Quantitative Engine",
        "language_label": "🌐 Language / Lingua",
        "tab_live": "Live Fixtures & Line Shopping",
        "tab_predictor": "Match Predictor & Availability",
        "tab_backtest": "Backtest & Calibration",
        "tab_ratings": "Team Power Ratings",
        "missing_artifacts_err": (
            "Model bundle or Silver database not found. Run `scripts/run_ingestion.py` "
            "and `scripts/run_training.py` first."
        ),
        # Tab 1: Live Fixtures
        "live_help_title": "ℹ️ How to read this screen",
        "live_help_body": (
            "Automatically fetches upcoming **Serie A** or **Champions League** fixtures, scores "
            "calibrated probabilities using xG, Elo and European fatigue, and compares sharp market "
            "prices against soft bookmakers (**Line Shopping**). Weight **ω** controls the shrinkage "
            "balance between the statistical ensemble and the devigged sharp market."
        ),
        "competition": "Competition",
        "comp_serie_a": "Serie A (Live)",
        "comp_ucl": "UEFA Champions League",
        "horizon_days": "Horizon (days)",
        "bankroll": "Bankroll (€)",
        "model_weight_sharp": "Model vs Sharp Market Weight (ω)",
        "model_weight_help": "0 = 100% devigged sharp market; 1 = 100% pure statistical model.",
        "sources_caption": (
            "Active feeds: **ESPN Live Schedule & DraftKings Odds** (zero-key) | "
            "**The Odds API (15+ bookmakers):** {odds_status} | "
            "**API-Football (Injuries/Lineups):** {apif_status}"
        ),
        "status_active": "✅ active",
        "status_opt_odds": "⚪ optional (.env FQP_ODDS_API_KEY)",
        "status_opt_apif": "⚪ optional (.env FQP_API_FOOTBALL_KEY)",
        "fetch_avail_cb": "Fetch official lineups / injuries (API-Football or ESPN)",
        "load_fixtures_btn": "Load Upcoming Fixtures",
        "loading_fixtures": "Fetching live fixtures, odds, and European cup context...",
        "no_fixtures_info": "No fixtures found in the selected horizon (or offline).",
        "upcoming_header": "Upcoming Fixtures ({n} found)",
        "scanner_header": "Multi-Bookmaker Value Bet Scanner (Market-Anchored)",
        "no_live_vb_info": (
            "No qualifying Value Bet above threshold with current live odds "
            "(configure `FQP_ODDS_API_KEY` in `.env` to screen 15+ soft books vs Pinnacle)."
        ),
        "col_date": "Date",
        "col_match": "Fixture",
        "col_p_1x2": "P(1 / X / 2)",
        "col_fair_1x2": "Fair Odds (1 / X / 2)",
        "col_o25_btts": "O2.5 / BTTS",
        "col_true_rest": "True Rest (H/A)",
        "col_alerts": "Cup / Absence Alerts",
        "col_line_shop": "Line Shopping Signal",
        "col_outcome": "Outcome",
        "col_best_book": "Best Bookmaker",
        "col_best_odd": "Best Odd",
        "col_sharp_odd": "Sharp Odd",
        "col_anchored_fair": "Anchored Fair Odd",
        "col_ev_pct": "EV (%)",
        "col_kelly_eur": "Kelly Stake (€)",
        "badge_euro_home": "🏠 Euro Midweek",
        "badge_euro_away": "✈️ Euro Midweek",
        "badge_up_home": "🏠 UCL/UEL ≤4d",
        "badge_up_away": "✈️ UCL/UEL ≤4d",
        "badge_absences": "🏥 Absences ({h}/{a})",
        "signal_pass": "Pass (best {out} EV {ev:+.1f}%)",
        "days_suffix": "d",
        # Tab 2: Match Predictor
        "pred_help_title": "ℹ️ How Match Predictor & Availability works",
        "pred_help_body": (
            "Pick any matchup and enter bookmaker odds. Enabling **Bayesian Market Shrinkage** with "
            "sharp reference odds (e.g. Pinnacle) filters estimation noise and isolates genuine soft-book "
            "mispricings. Use the Absences expander to model missing star attackers or defenders."
        ),
        "pred_subheader": "Match Selection, Squad Availability & Multi-Bookmaker Odds",
        "home_team": "Home Team",
        "away_team": "Away Team",
        "match_date": "Match Date",
        "distinct_teams_warn": "Select two distinct teams.",
        "abs_expander": "🏥 Injuries, Suspensions & Rotation (Squad Availability Adjuster)",
        "abs_caption": (
            "Add key absences: the engine applies bounded log-space shifts to Dixon-Coles "
            "intensities (λ, μ), exact score matrix, and 1X2 probabilities in real time."
        ),
        "abs_count_label": "{team} — Missing / Injured Players",
        "player_lbl": "Player",
        "role_lbl": "Role",
        "weight_lbl": "Tier",
        "status_lbl": "Status",
        "imp_star": "Star",
        "imp_starter": "Starter",
        "imp_rotation": "Rotation",
        "status_out": "Out",
        "status_questionable": "Questionable",
        "odds_section_hdr": "**1X2 Odds — Sharp vs Soft Bookmaker Comparison (Line Shopping)**",
        "soft_odd_1": "Soft Bookmaker Odd 1 (Home)",
        "soft_odd_x": "Soft Bookmaker Odd X (Draw)",
        "soft_odd_2": "Soft Bookmaker Odd 2 (Away)",
        "use_sharp_cb": (
            "Use Bayesian Market-Anchored Shrinkage (anchor model to sharp Pinnacle odds)"
        ),
        "sharp_odd_1": "Sharp Reference Odd 1 (Pinnacle)",
        "sharp_odd_x": "Sharp Reference Odd X (Pinnacle)",
        "sharp_odd_2": "Sharp Reference Odd 2 (Pinnacle)",
        "omega_short": "Model Weight ω",
        "secondary_expander": "⚽ Optional Over/Under 2.5 & BTTS (Goal/NoGoal) Odds",
        "odd_o25": "Odd Over 2.5",
        "odd_u25": "Odd Under 2.5",
        "odd_btts_y": "Odd BTTS Yes",
        "odd_btts_n": "Odd BTTS No",
        "devig_method": "Devigging Method",
        "min_ev_slider": "Min EV Threshold (%)",
        "kelly_slider": "Fractional Kelly Multiplier",
        "context_caption": (
            "**Pre-Match Context ({d}):** "
            "True cross-comp rest **{h}: {hr}d** | **{a}: {ar}d** • "
            "Matches last 14d: **{h14} vs {a14}** • "
            "xG EMA(5): **{hxg:.2f} vs {axg:.2f}** • "
            "Absence Penalty (att/def): **{hpen}** vs **{apen}**"
        ),
        "kpi_home": "Home (1)",
        "kpi_draw": "Draw (X)",
        "kpi_away": "Away (2)",
        "kpi_ou": "Over 2.5 / Under 2.5",
        "kpi_btts": "BTTS (Goal / NoGoal)",
        "fair_prefix": "Fair",
        "vig_prefix": "Bookie Vig",
        "vb_anchored_banner": (
            "**MARKET-ANCHORED VALUE BET: {out}** @ **{odd:.2f}** "
            "(vs Sharp {sharp:.2f}) | EV: **+{ev:.2f}%** | "
            "Anchored Prob: **{prob:.1f}%** (Fair {fair:.2f}) | "
            "Kelly Stake: **€{stake:.2f}** ({frac:.2f}% bankroll)"
        ),
        "no_vb_anchored": "No Market-Anchored Value Bet above +{thr:.1f}% EV threshold.",
        "vb_pure_banner": (
            "**VALUE BET SIGNAL: {out}** @ **{odd:.2f}** | "
            "EV: **+{ev:.2f}%** | Kelly Stake: **€{stake:.2f}**"
        ),
        "no_vb_pure": "No positive Value Bet above +{thr:.1f}% EV threshold.",
        "col_model_raw": "Model Raw (%)",
        "col_sharp_fair": "Sharp Fair (%)",
        "col_anchored_prob": "Anchored Prob (%)",
        "col_soft_odd": "Soft Bookie Odd",
        "col_model_prob": "Model Prob (%)",
        "col_mkt_fair": "Market Fair (%)",
        "col_model_fair": "Model Fair Odd",
        "col_value_bet": "Value Bet",
        "yes_lbl": "YES",
        "no_lbl": "NO",
        "secondary_hdr": "**Secondary Markets (Over/Under 2.5 & BTTS)**",
        "col_market": "Market",
        "hm_title": "Dixon-Coles Exact Scoreline Matrix (%)",
        "hm_x": "{away} Goals",
        "hm_y": "{home} Goals",
        "hm_color": "Prob (%)",
        "top5_title": "Top 5 Most Likely Exact Scorelines",
        "col_scoreline": "Scoreline",
        "col_prob_pct": "Probability (%)",
        # Tab 3: Backtest & Calibration
        "bt_missing": "Backtest report not found. Run `scripts/run_backtest.py` first.",
        "bt_help_title": "ℹ️ How to read Backtest, Calibration & CLV",
        "bt_help_body": (
            "Strict expanding-window **Walk-Forward Validation** (refitted every 28 days on strictly "
            "past matches). Compares the pure baseline (*Pure Ensemble vs Pinnacle*, red line) against "
            "**Market-Anchored Line Shopping** (green line). Lower **Log-Loss**/**Brier** = better "
            "probabilities; positive **CLV** = consistently beating Pinnacle's closing line."
        ),
        "bt_subheader": (
            "Walk-Forward Validation — Seasons {seasons} "
            "({n_matches} OOS matches, {n_refits} periodic refits)"
        ),
        "m_anc_ll": "Anchored Log-Loss",
        "m_pin_ll": "Pinnacle Close Log-Loss",
        "m_ens_ll": "Pure Ensemble Log-Loss",
        "m_anc_ece": "Anchored ECE",
        "m_shop_roi": "Line Shop ROI / Yield",
        "m_shop_clv": "Line Shop CLV (Raw/NoVig)",
        "eq_title": "Bankroll Equity Curve: Line Shopping vs Pure Baseline",
        "eq_shop_name": "Market-Anchored + Best Line (Max)",
        "eq_pure_name": "Pure Ensemble vs Pinnacle Open",
        "eq_init_line": "Initial Bankroll",
        "eq_y": "Bankroll (€)",
        "cal_title": "Reliability Diagram (Probability Calibration)",
        "cal_perfect": "Perfect Calibration",
        "cal_x": "Mean Predicted Probability",
        "cal_y": "Observed Outcome Frequency",
        "comp_hdr": "Strategy & Calibration Comparison",
        "col_strategy": "Model / Strategy",
        "season_hdr": "Per-Season Breakdown",
        "fi_hdr": "Top 15 LightGBM Feature Importances (xG, Elo & European Fatigue)",
        "fi_title": "LightGBM Split Importance",
        # Tab 4: Power Ratings
        "rat_missing": "Model bundle not found. Run `scripts/run_training.py` first.",
        "rat_help_title": "ℹ️ How to read Dixon-Coles Power Ratings",
        "rat_help_body": (
            "Each club has two latent goal-intensity ratings estimated with exponential time-decay: "
            "**Attack (α)** (>1 = above-average attack) and **Defense (β)** (<1 = concedes fewer goals). "
            "The Y-axis is reversed so **elite teams sit in the top-right quadrant**."
        ),
        "rat_subheader": (
            "Dixon-Coles Latent Team Power Ratings "
            "(Home Advantage γ = {gamma:.4f}, Low-Score ρ = {rho:.4f})"
        ),
        "rat_x": "Attack Strength (α — higher is stronger)",
        "rat_y": "Defense Weakness (β — lower concedes fewer goals)",
        "rat_power": "Overall Power",
        "rat_title": "Attack vs Defense Quadrant (Top-Right = Strong Attack & Tight Defense)",
    },
}


def t(lang: LangCode, key: str, **kwargs: object) -> str:
    """Lookup a localized UI string and optionally format placeholders."""
    text = TRANSLATIONS[lang][key]
    return text.format(**kwargs) if kwargs else text
