"""Streamlit quantitative dashboard for Football Quant Predictor.

Run with:
    streamlit run src/football_predictor/dashboard/app.py
"""

from __future__ import annotations

import json
from datetime import date

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from football_predictor.betting.devig import devig_odds, overround
from football_predictor.betting.line_shopping import (
    evaluate_line_shopping,
    evaluate_two_way_market,
)
from football_predictor.betting.strategy import evaluate_match_bets, select_best_value_bet
from football_predictor.config import load_settings
from football_predictor.db.duckdb_manager import DuckDBManager
from football_predictor.features.feature_store import PointInTimeFeatureStore
from football_predictor.ingestion.availability import (
    PlayerAbsence,
    build_availability_report,
)
from football_predictor.ingestion.entity_resolution import TeamResolver
from football_predictor.ingestion.odds_api import LiveFixturesService

st.set_page_config(
    page_title="Football Quant Predictor | Serie A & UCL",
    page_icon="⚽",
    layout="wide",
)


@st.cache_resource
def load_resources() -> dict[str, object]:
    """Load settings, Silver + Cup data, trained Ensemble bundle, and backtest artifacts."""
    settings = load_settings()
    resolver = TeamResolver(settings.paths.team_mapping_path)
    feature_store = PointInTimeFeatureStore(config=settings.features)
    live_service = LiveFixturesService(settings=settings, resolver=resolver)

    silver_df = pd.DataFrame()
    cup_df = pd.DataFrame()
    if settings.paths.duckdb_path.exists():
        db = DuckDBManager(settings.paths.duckdb_path)
        silver_df = db.read_silver_matches(league=settings.ingestion.league_code)
        cup_df = db.read_cup_matches()

    art_dir = settings.paths.artifacts_dir
    bundle_path = art_dir / "model_bundle.joblib"
    bundle = joblib.load(bundle_path) if bundle_path.exists() else None

    report_path = art_dir / "backtest_report.json"
    backtest_report = (
        json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else None
    )

    eq_pure_path = art_dir / "backtest_equity_curve.parquet"
    equity_pure_df = pd.read_parquet(eq_pure_path) if eq_pure_path.exists() else pd.DataFrame()

    eq_shop_path = art_dir / "backtest_line_shopping_equity.parquet"
    equity_shop_df = pd.read_parquet(eq_shop_path) if eq_shop_path.exists() else pd.DataFrame()

    fi_path = art_dir / "feature_importances.parquet"
    fi_df = pd.read_parquet(fi_path) if fi_path.exists() else pd.DataFrame()

    return {
        "settings": settings,
        "resolver": resolver,
        "feature_store": feature_store,
        "live_service": live_service,
        "silver_df": silver_df,
        "cup_df": cup_df,
        "bundle": bundle,
        "backtest_report": backtest_report,
        "equity_pure_df": equity_pure_df,
        "equity_shop_df": equity_shop_df,
        "fi_df": fi_df,
    }


def _absence_builder_ui(prefix: str, team_label: str) -> list[PlayerAbsence]:
    """Compact interactive widget for adding injured/suspended/rested players."""
    count = st.number_input(
        f"{team_label} — Assenze / Infortuni",
        min_value=0,
        max_value=5,
        value=0,
        step=1,
        key=f"{prefix}_abs_count",
    )
    imp_labels = {"star": "Top/Star", "starter": "Titolare", "rotation": "Riserva"}
    absences: list[PlayerAbsence] = []
    for i in range(int(count)):
        c1, c2, c3, c4 = st.columns([1.8, 1.0, 1.1, 1.1])
        name = c1.text_input(
            "Giocatore",
            value=f"Player {i + 1}",
            key=f"{prefix}_name_{i}",
            label_visibility="collapsed",
        )
        role = c2.selectbox(
            "Ruolo",
            ["att", "mid", "def", "gk"],
            format_func=lambda r: {"att": "ATT", "mid": "MID", "def": "DEF", "gk": "GK"}[r],
            key=f"{prefix}_role_{i}",
            label_visibility="collapsed",
        )
        imp = c3.selectbox(
            "Peso",
            ["star", "starter", "rotation"],
            format_func=lambda x, lbl=imp_labels: lbl[x],
            key=f"{prefix}_imp_{i}",
            label_visibility="collapsed",
        )
        status = c4.selectbox(
            "Stato",
            ["out", "questionable"],
            format_func=lambda x: {"out": "Out", "questionable": "In dubbio"}[x],
            key=f"{prefix}_status_{i}",
            label_visibility="collapsed",
        )
        absences.append(
            PlayerAbsence(
                player_name=name or f"Player {i + 1}",
                role=role,  # type: ignore[arg-type]
                importance=imp,  # type: ignore[arg-type]
                status=status,  # type: ignore[arg-type]
            )
        )
    return absences


def render_live_fixtures_tab(res: dict[str, object]) -> None:
    """Tab 1: Automatic upcoming Serie A / UCL fixtures, fatigue flags, and live Line Shopping."""
    bundle = res["bundle"]
    silver_df: pd.DataFrame = res["silver_df"]  # type: ignore[assignment]
    cup_df: pd.DataFrame = res["cup_df"]  # type: ignore[assignment]
    feature_store: PointInTimeFeatureStore = res["feature_store"]  # type: ignore[assignment]
    live_service: LiveFixturesService = res["live_service"]  # type: ignore[assignment]
    settings = res["settings"]

    if bundle is None or silver_df.empty:
        st.error("Run `scripts/run_ingestion.py` and `scripts/run_training.py` first.")
        return

    ensemble = bundle["ensemble"]

    c_top1, c_top2, c_top3, c_top4 = st.columns([1.2, 1.0, 1.2, 1.2])
    league = c_top1.selectbox(
        "Competizione",
        ["I1", "CL"],
        format_func=lambda c: "Serie A (Live)" if c == "I1" else "UEFA Champions League",
    )
    days_ahead = c_top2.slider("Orizzonte (giorni)", 3, 14, 10)
    bankroll = c_top3.number_input(
        "Bankroll (€)",
        min_value=10.0,
        value=float(settings.betting.initial_bankroll),
        step=100.0,
        key="live_bankroll",
    )
    shrink_w = c_top4.slider(
        "Peso Modello vs Mercato Sharp (ω)",
        0.0,
        1.0,
        float(round(ensemble.market_shrinkage_w_, 2)),
        0.05,
        help="0 = 100% mercato sharp devigged; 1 = 100% modello statistico puro.",
    )

    odds_key_ok = live_service.odds_client.has_api_key
    apif_key_ok = live_service.availability_client.has_api_football_key
    odds_status = "✅ attiva" if odds_key_ok else "⚪ opzionale (.env FQP_ODDS_API_KEY)"
    apif_status = "✅ attiva" if apif_key_ok else "⚪ opzionale (.env FQP_API_FOOTBALL_KEY)"
    st.caption(
        f"Sorgenti attive: **ESPN Live Schedule & DraftKings Odds** (zero-key) | "
        f"**The Odds API (15+ bookmaker):** {odds_status} | "
        f"**API-Football (Infortuni/Formazioni):** {apif_status}"
    )

    c_btn1, c_btn2 = st.columns([1.2, 2.5])
    fetch_avail = c_btn2.checkbox(
        "Scarica formazioni ufficiali / infortuni (API-Football o ESPN)",
        value=apif_key_ok,
    )
    load_clicked = c_btn1.button("Carica Prossime Partite", type="primary")

    cache_key = f"live_fixtures_{league}_{days_ahead}_{fetch_avail}"
    if load_clicked or cache_key not in st.session_state:
        with st.spinner("Scaricamento calendario live, quote e contesto coppe europee..."):
            st.session_state[cache_key] = live_service.get_upcoming_fixtures(
                league=league,
                days_ahead=days_ahead,
                include_availability=fetch_avail,
            )

    fixtures: list[dict[str, object]] = st.session_state.get(cache_key, [])
    if not fixtures:
        st.info("Nessuna partita trovata nell'orizzonte selezionato (o offline).")
        return

    rows_summary: list[dict[str, object]] = []
    ranked_bets: list[dict[str, object]] = []
    cup_index = feature_store.build_cup_index(cup_df)
    last_silver_date = pd.to_datetime(silver_df["match_date"]).dt.date.max()
    from datetime import timedelta

    latest_states = feature_store.compute_causal_states(
        silver_df, as_of_date=last_silver_date + timedelta(days=1)
    )

    for fx in fixtures:
        h_id = str(fx["home_team_id"])
        a_id = str(fx["away_team_id"])
        m_date: date = fx["match_date"]  # type: ignore[assignment]

        feats = feature_store.build_inference_row(
            silver_df=silver_df,
            home_team_id=h_id,
            away_team_id=a_id,
            as_of_date=m_date,
            cup_matches_df=cup_df,
            precomputed_states=latest_states if m_date > last_silver_date else None,
            cup_index=cup_index,
        )

        h_avail_dict = fx.get("home_availability") or {}
        a_avail_dict = fx.get("away_availability") or {}
        h_abs = [PlayerAbsence(**p) for p in h_avail_dict.get("absences", [])]
        a_abs = [PlayerAbsence(**p) for p in a_avail_dict.get("absences", [])]
        h_rep = build_availability_report(h_id, str(fx["home_team"]), h_abs)
        a_rep = build_availability_report(a_id, str(fx["away_team"]), a_abs)

        pred = ensemble.predict_match_full(
            home_team_id=h_id,
            away_team_id=a_id,
            features_row=feats,
            home_att_penalty=h_rep.attack_log_penalty,
            home_def_penalty=h_rep.defense_log_penalty,
            away_att_penalty=a_rep.attack_log_penalty,
            away_def_penalty=a_rep.defense_log_penalty,
        )
        mk = pred["markets"]

        badges: list[str] = []
        if float(feats["played_midweek_europe_home"].iloc[0]) > 0:
            badges.append("🏠 Euro Midweek")
        if float(feats["played_midweek_europe_away"].iloc[0]) > 0:
            badges.append("✈️ Euro Midweek")
        if float(feats["upcoming_europe_4d_home"].iloc[0]) > 0:
            badges.append("🏠 UCL/UEL ≤4g")
        if float(feats["upcoming_europe_4d_away"].iloc[0]) > 0:
            badges.append("✈️ UCL/UEL ≤4g")
        if h_abs or a_abs:
            badges.append(f"🏥 Assenze ({len(h_abs)}/{len(a_abs)})")

        sharp = fx.get("sharp_odds")
        bms: dict[str, dict[str, float]] = fx.get("bookmakers") or {}  # type: ignore[assignment]
        best_signal_txt = "—"
        if isinstance(sharp, dict) and {"H", "D", "A"}.issubset(sharp.keys()):
            shop_sigs = evaluate_line_shopping(
                model_probs=[mk.p_home, mk.p_draw, mk.p_away],
                sharp_odds=[sharp["H"], sharp["D"], sharp["A"]],
                bookmakers=bms,
                bankroll=bankroll,
                config=settings.betting,
                model_weight=shrink_w,
            )
            top_sig = max(shop_sigs, key=lambda s: s.expected_value)
            if top_sig.is_value_bet:
                best_signal_txt = (
                    f"✅ {top_sig.outcome} @ {top_sig.best_odds:.2f} "
                    f"({top_sig.best_bookmaker}, EV +{top_sig.expected_value * 100:.1f}%)"
                )
            else:
                best_signal_txt = (
                    f"Pass (best {top_sig.outcome} EV {top_sig.expected_value * 100:+.1f}%)"
                )
            for s in shop_sigs:
                if s.is_value_bet:
                    ranked_bets.append(
                        {
                            "Data": str(m_date),
                            "Partita": f"{fx['home_team']} vs {fx['away_team']}",
                            "Esito": s.outcome,
                            "Best Bookmaker": s.best_bookmaker,
                            "Best Odd": round(s.best_odds, 2),
                            "Sharp Odd": round(s.sharp_odds, 2),
                            "Anchored Fair Odd": round(s.anchored_fair_odds, 2),
                            "EV (%)": round(s.expected_value * 100, 2),
                            "Kelly Stake (€)": round(s.recommended_stake, 2),
                        }
                    )

        rows_summary.append(
            {
                "Data": str(m_date),
                "Partita": f"{fx['home_team']} vs {fx['away_team']}",
                "P(1 / X / 2)": (
                    f"{mk.p_home * 100:.0f}% / {mk.p_draw * 100:.0f}% / {mk.p_away * 100:.0f}%"
                ),
                "Fair Odds (1 / X / 2)": (
                    f"{1 / mk.p_home:.2f} / {1 / mk.p_draw:.2f} / {1 / mk.p_away:.2f}"
                ),
                "O2.5 / BTTS": f"{mk.p_over_25 * 100:.0f}% / {mk.p_btts_yes * 100:.0f}%",
                "Riposo Vero (H/A)": (
                    f"{int(feats['true_rest_days_home'].iloc[0])}g / "
                    f"{int(feats['true_rest_days_away'].iloc[0])}g"
                ),
                "Alert Coppe / Assenze": " | ".join(badges) if badges else "—",
                "Line Shopping Signal": best_signal_txt,
            }
        )

    st.subheader(f"Calendario Prossime Partite ({len(rows_summary)} trovate)")
    st.dataframe(pd.DataFrame(rows_summary), use_container_width=True, hide_index=True)

    st.subheader("Scanner Value Bet Multi-Bookmaker (Market-Anchored)")
    if ranked_bets:
        rb_df = pd.DataFrame(ranked_bets).sort_values("EV (%)", ascending=False)
        st.dataframe(rb_df, use_container_width=True, hide_index=True)
    else:
        st.info(
            "Nessuna Value Bet qualificata sopra soglia con le quote live attuali "
            "(configura `FQP_ODDS_API_KEY` in `.env` per 15+ bookmaker soft vs Pinnacle)."
        )


def render_match_predictor_tab(res: dict[str, object]) -> None:
    """Tab 2: Deep Match Predictor with Squad Absences, Line Shopping, O/U 2.5, BTTS & Heatmap."""
    bundle = res["bundle"]
    silver_df: pd.DataFrame = res["silver_df"]  # type: ignore[assignment]
    cup_df: pd.DataFrame = res["cup_df"]  # type: ignore[assignment]
    feature_store: PointInTimeFeatureStore = res["feature_store"]  # type: ignore[assignment]
    settings = res["settings"]

    if bundle is None or silver_df.empty:
        st.error("Run `scripts/run_ingestion.py` and `scripts/run_training.py` first.")
        return

    ensemble = bundle["ensemble"]
    ratings_df = ensemble.dc_model.get_team_ratings()
    team_map = dict(zip(ratings_df["team"], ratings_df["team_id"], strict=True))
    team_names = sorted(team_map.keys())

    st.subheader("Match Selection, Squad Availability & Multi-Bookmaker Odds")
    c1, c2, c3 = st.columns([2, 2, 1.5])
    default_home = team_names.index("Inter") if "Inter" in team_names else 0
    default_away = team_names.index("AC Milan") if "AC Milan" in team_names else 1

    home_name = c1.selectbox("Home Team", team_names, index=default_home)
    away_name = c2.selectbox("Away Team", team_names, index=default_away)
    as_of = c3.date_input("Match Date", value=date.today())

    if home_name == away_name:
        st.warning("Select two distinct teams.")
        return

    with st.expander("🏥 Infortuni, Squalifiche & Turnover (Squad Availability Adjuster)"):
        st.caption(
            "Aggiungi eventuali assenze chiave: il modello aggiorna in log-space le intensità "
            "Dixon-Coles (λ, μ) e la matrice dei punteggi in tempo reale."
        )
        ac1, ac2 = st.columns(2)
        with ac1:
            home_absences = _absence_builder_ui("home", home_name)
        with ac2:
            away_absences = _absence_builder_ui("away", away_name)

    st.markdown("**Quote 1X2 — Confronto Sharp vs Soft Bookmaker (Line Shopping)**")
    o1, o2, o3, o4 = st.columns([1.2, 1.2, 1.2, 1.4])
    odd_h = o1.number_input("Soft Bookmaker Odd 1", min_value=1.02, value=2.05, step=0.05)
    odd_d = o2.number_input("Soft Bookmaker Odd X", min_value=1.02, value=3.55, step=0.05)
    odd_a = o3.number_input("Soft Bookmaker Odd 2", min_value=1.02, value=4.10, step=0.05)
    bankroll = o4.number_input(
        "Bankroll (€)",
        min_value=10.0,
        value=float(settings.betting.initial_bankroll),
        step=100.0,
    )

    use_sharp_anchor = st.checkbox(
        "Usa Bayesian Market-Anchored Shrinkage (ancora il modello alle quote sharp Pinnacle)",
        value=True,
    )
    sharp_h, sharp_d, sharp_a = odd_h, odd_d, odd_a
    shrink_w = float(round(ensemble.market_shrinkage_w_, 2))
    if use_sharp_anchor:
        s1, s2, s3, s4 = st.columns([1.2, 1.2, 1.2, 1.4])
        sharp_h = s1.number_input("Sharp Reference Odd 1 (Pinnacle)", 1.02, 50.0, 1.92, 0.02)
        sharp_d = s2.number_input("Sharp Reference Odd X (Pinnacle)", 1.02, 50.0, 3.50, 0.02)
        sharp_a = s3.number_input("Sharp Reference Odd 2 (Pinnacle)", 1.02, 50.0, 4.25, 0.02)
        shrink_w = s4.slider("Peso Modello ω", 0.0, 1.0, shrink_w, 0.05, key="mp_shrink_w")

    with st.expander("⚽ Quote Opzionali Over/Under 2.5 e BTTS (Goal/NoGoal)"):
        t1, t2, t3, t4 = st.columns(4)
        odd_o25 = t1.number_input("Odd Over 2.5", min_value=1.02, value=1.85, step=0.05)
        odd_u25 = t2.number_input("Odd Under 2.5", min_value=1.02, value=2.00, step=0.05)
        odd_btts_y = t3.number_input("Odd Goal (BTTS Yes)", min_value=1.02, value=1.80, step=0.05)
        odd_btts_n = t4.number_input("Odd NoGoal (BTTS No)", min_value=1.02, value=2.05, step=0.05)

    p1, p2, p3 = st.columns(3)
    devig_method = p1.selectbox("Devigging Method", ["power", "multiplicative"], index=0)
    min_ev_pct = p2.slider("Min EV Threshold (%)", 0.0, 15.0, 2.0, 0.5)
    kelly_mult = p3.slider("Fractional Kelly Multiplier", 0.05, 1.0, 0.25, 0.05)

    home_id = team_map[home_name]
    away_id = team_map[away_name]
    feats_row = feature_store.build_inference_row(
        silver_df=silver_df,
        home_team_id=home_id,
        away_team_id=away_id,
        as_of_date=as_of,
        cup_matches_df=cup_df,
    )
    h_avail = build_availability_report(home_id, home_name, home_absences)
    a_avail = build_availability_report(away_id, away_name, away_absences)

    pred = ensemble.predict_match_full(
        home_team_id=home_id,
        away_team_id=away_id,
        features_row=feats_row,
        max_goals=8,
        home_att_penalty=h_avail.attack_log_penalty,
        home_def_penalty=h_avail.defense_log_penalty,
        away_att_penalty=a_avail.attack_log_penalty,
        away_def_penalty=a_avail.defense_log_penalty,
    )
    markets = pred["markets"]
    score_mat: np.ndarray = pred["score_matrix"]

    # Show cross-competition fatigue & xG context strip
    h_rest = int(feats_row["true_rest_days_home"].iloc[0])
    a_rest = int(feats_row["true_rest_days_away"].iloc[0])
    h_14d = int(feats_row["matches_last_14d_home"].iloc[0])
    a_14d = int(feats_row["matches_last_14d_away"].iloc[0])
    h_xg5 = float(feats_row["home_xg_for_ema_5"].iloc[0])
    a_xg5 = float(feats_row["away_xg_for_ema_5"].iloc[0])
    h_pen = f"{h_avail.attack_log_penalty:.3f}/{h_avail.defense_log_penalty:.3f}"
    a_pen = f"{a_avail.attack_log_penalty:.3f}/{a_avail.defense_log_penalty:.3f}"
    st.caption(
        f"**Contesto Pre-Match ({as_of}):** "
        f"Riposo vero (tutte le coppe) **{home_name}: {h_rest}g** | **{away_name}: {a_rest}g** • "
        f"Partite ultimi 14g: **{h_14d} vs {a_14d}** • "
        f"xG EMA(5): **{h_xg5:.2f} vs {a_xg5:.2f}** • "
        f"Penalità Assenze (att/def): **{h_pen}** vs **{a_pen}**"
    )

    bet_cfg = settings.betting.model_copy(
        update={
            "devig_method": devig_method,
            "min_ev_threshold": min_ev_pct / 100.0,
            "line_shopping_min_ev": min_ev_pct / 100.0,
            "kelly_fraction": kelly_mult,
        }
    )

    st.divider()
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Home (1)",
        f"{markets.p_home * 100:.1f}%",
        f"Fair {1 / markets.p_home:.2f}",
        delta_color="off",
    )
    k2.metric(
        "Draw (X)",
        f"{markets.p_draw * 100:.1f}%",
        f"Fair {1 / markets.p_draw:.2f}",
        delta_color="off",
    )
    k3.metric(
        "Away (2)",
        f"{markets.p_away * 100:.1f}%",
        f"Fair {1 / markets.p_away:.2f}",
        delta_color="off",
    )
    k4.metric(
        "Over 2.5 / Under 2.5",
        f"{markets.p_over_25 * 100:.1f}% / {markets.p_under_25 * 100:.1f}%",
        f"xG {markets.expected_home_goals:.2f} - {markets.expected_away_goals:.2f}",
        delta_color="off",
    )
    vig_pct = overround([odd_h, odd_d, odd_a]) * 100.0
    k5.metric(
        "BTTS (Goal / NoGoal)",
        f"{markets.p_btts_yes * 100:.1f}% / {markets.p_btts_no * 100:.1f}%",
        f"Bookie Vig {vig_pct:.2f}%",
        delta_color="off",
    )

    if use_sharp_anchor:
        shop_sigs = evaluate_line_shopping(
            model_probs=[markets.p_home, markets.p_draw, markets.p_away],
            sharp_odds=[sharp_h, sharp_d, sharp_a],
            bookmakers={"Soft Bookmaker": {"H": odd_h, "D": odd_d, "A": odd_a}},
            bankroll=bankroll,
            config=bet_cfg,
            model_weight=shrink_w,
        )
        qual = [s for s in shop_sigs if s.is_value_bet]
        if qual:
            top = max(qual, key=lambda s: s.expected_value)
            st.success(
                f"**MARKET-ANCHORED VALUE BET: {top.outcome}** @ **{top.best_odds:.2f}** "
                f"(vs Sharp {top.sharp_odds:.2f}) | EV: **+{top.expected_value * 100:.2f}%** | "
                f"Anchored Prob: **{top.anchored_fair_prob * 100:.1f}%** "
                f"(Fair {top.anchored_fair_odds:.2f}) | "
                f"Kelly Stake: **€{top.recommended_stake:.2f}** "
                f"({top.stake_fraction * 100:.2f}% bankroll)"
            )
        else:
            st.info(
                f"No Market-Anchored Value Bet above +{min_ev_pct:.1f}% EV threshold."
            )

        sig_df = pd.DataFrame(
            [
                {
                    "Outcome": s.outcome,
                    "Model Raw (%)": round(s.model_raw_prob * 100, 2),
                    "Sharp Fair (%)": round(s.sharp_fair_prob * 100, 2),
                    "Anchored Prob (%)": round(s.anchored_fair_prob * 100, 2),
                    "Anchored Fair Odd": round(s.anchored_fair_odds, 2),
                    "Soft Bookie Odd": round(s.best_odds, 2),
                    "EV (%)": round(s.expected_value * 100, 2),
                    "Kelly Stake (€)": round(s.recommended_stake, 2),
                    "Value Bet": "YES" if s.is_value_bet else "NO",
                }
                for s in shop_sigs
            ]
        )
    else:
        signals = evaluate_match_bets(
            model_probs=[markets.p_home, markets.p_draw, markets.p_away],
            bookmaker_odds=[odd_h, odd_d, odd_a],
            bankroll=bankroll,
            config=bet_cfg,
        )
        best_bet = select_best_value_bet(signals)
        fair_mkt = devig_odds([odd_h, odd_d, odd_a], method=devig_method)
        if best_bet is not None:
            st.success(
                f"**VALUE BET SIGNAL: {best_bet.outcome}** @ **{best_bet.bookmaker_odds:.2f}** | "
                f"EV: **+{best_bet.expected_value * 100:.2f}%** | "
                f"Kelly Stake: **€{best_bet.recommended_stake:.2f}**"
            )
        else:
            st.info(f"No positive Value Bet above +{min_ev_pct:.1f}% EV threshold.")
        sig_df = pd.DataFrame(
            [
                {
                    "Outcome": s.outcome,
                    "Model Prob (%)": round(s.model_prob * 100, 2),
                    "Market Fair (%)": round(fair_mkt[idx] * 100, 2),
                    "Bookmaker Odd": round(s.bookmaker_odds, 2),
                    "Model Fair Odd": round(s.fair_odds, 2),
                    "EV (%)": round(s.expected_value * 100, 2),
                    "Kelly Stake (€)": round(s.recommended_stake, 2),
                    "Value Bet": "YES" if s.is_value_bet else "NO",
                }
                for idx, s in enumerate(signals)
            ]
        )
    st.dataframe(sig_df, use_container_width=True, hide_index=True)

    # Secondary markets: Over/Under 2.5 & BTTS EV table
    ou_sigs = evaluate_two_way_market(
        markets.p_over_25,
        markets.p_under_25,
        odd_o25,
        odd_u25,
        bankroll,
        bet_cfg,
        ("Over 2.5", "Under 2.5"),
    )
    btts_sigs = evaluate_two_way_market(
        markets.p_btts_yes,
        markets.p_btts_no,
        odd_btts_y,
        odd_btts_n,
        bankroll,
        bet_cfg,
        ("BTTS Yes", "BTTS No"),
    )
    sec_df = pd.DataFrame(
        [
            {
                "Market": s.outcome,
                "Model Prob (%)": round(s.model_prob * 100, 2),
                "Fair Odd": round(s.fair_odds, 2),
                "Bookmaker Odd": round(s.bookmaker_odds, 2),
                "EV (%)": round(s.expected_value * 100, 2),
                "Kelly Stake (€)": round(s.recommended_stake, 2),
                "Value Bet": "YES" if s.is_value_bet else "NO",
            }
            for s in (*ou_sigs, *btts_sigs)
        ]
    )
    st.markdown("**Mercati Secondari (Over/Under 2.5 & BTTS)**")
    st.dataframe(sec_df, use_container_width=True, hide_index=True)

    col_left, col_right = st.columns([1.4, 1.0])
    with col_left:
        max_show = 6
        sub_mat = score_mat[: max_show + 1, : max_show + 1] * 100.0
        fig_hm = px.imshow(
            sub_mat,
            x=[str(g) for g in range(max_show + 1)],
            y=[str(g) for g in range(max_show + 1)],
            text_auto=".1f",
            color_continuous_scale="YlGnBu",
            labels={"x": f"{away_name} Goals", "y": f"{home_name} Goals", "color": "Prob (%)"},
            title="Dixon-Coles Exact Scoreline Matrix (%)",
        )
        fig_hm.update_layout(height=440)
        st.plotly_chart(fig_hm, use_container_width=True)

    with col_right:
        top_df = pd.DataFrame(
            [
                {"Scoreline": s.score, "Probability (%)": round(s.probability * 100, 2)}
                for s in markets.top_scorelines
            ]
        )
        fig_bar = px.bar(
            top_df,
            x="Scoreline",
            y="Probability (%)",
            text="Probability (%)",
            title="Top 5 Most Likely Exact Scorelines",
            color="Probability (%)",
            color_continuous_scale="Teal",
        )
        fig_bar.update_layout(height=440, showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)


def render_backtest_tab(res: dict[str, object]) -> None:
    """Tab 3: Walk-Forward Backtest comparing Pure Ensemble vs Market-Anchored Line Shopping."""
    report = res["backtest_report"]
    eq_pure: pd.DataFrame = res["equity_pure_df"]  # type: ignore[assignment]
    eq_shop: pd.DataFrame = res["equity_shop_df"]  # type: ignore[assignment]
    fi_df: pd.DataFrame = res["fi_df"]  # type: ignore[assignment]

    if report is None:
        st.warning("Backtest report not found. Run `scripts/run_backtest.py` first.")
        return

    cal = report["calibration_metrics"]
    bet_pure = report["betting_metrics"]
    bet_shop = report.get("line_shopping_metrics") or {}

    st.subheader(
        f"Walk-Forward Validation — Seasons {', '.join(report['test_seasons'])} "
        f"({report['n_matches']} OOS matches, {report['n_refits']} periodic refits)"
    )

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Anchored Log-Loss", f"{cal.get('log_loss_anchored', cal['log_loss_ensemble']):.4f}")
    m2.metric("Pinnacle Close Log-Loss", f"{cal['log_loss_pinnacle_close']:.4f}")
    m3.metric("Pure Ensemble Log-Loss", f"{cal['log_loss_ensemble']:.4f}")
    m4.metric("Anchored ECE", f"{cal.get('ece_anchored', cal['ece_ensemble']):.4f}")
    m5.metric(
        "Line Shopping ROI / Yield",
        f"{bet_shop.get('roi_pct', 0.0):+.1f}% / {bet_shop.get('yield_pct', 0.0):+.1f}%",
    )
    clv_raw = bet_shop.get("avg_clv_raw_pct", 0.0)
    clv_nv = bet_shop.get("avg_clv_novig_pct", 0.0)
    clv_shop = f"{clv_raw:+.2f}% / {clv_nv:+.2f}%"
    m6.metric("Line Shop CLV (Raw/NoVig)", clv_shop)

    c_left, c_right = st.columns(2)
    with c_left:
        fig_eq = go.Figure()
        if not eq_shop.empty:
            fig_eq.add_trace(
                go.Scatter(
                    x=eq_shop["date"],
                    y=eq_shop["bankroll"],
                    mode="lines",
                    name="Market-Anchored + Best Line (Max)",
                    line={"color": "#00a86b", "width": 2.8},
                )
            )
        if not eq_pure.empty:
            fig_eq.add_trace(
                go.Scatter(
                    x=eq_pure["date"],
                    y=eq_pure["bankroll"],
                    mode="lines",
                    name="Pure Ensemble vs Pinnacle Open",
                    line={"color": "#d62728", "width": 1.8, "dash": "dot"},
                )
            )
        fig_eq.add_hline(
            y=bet_pure["initial_bankroll"],
            line_dash="dash",
            line_color="gray",
            annotation_text="Initial Bankroll",
        )
        fig_eq.update_layout(
            title="Bankroll Equity Curve: Line Shopping vs Pure Baseline",
            xaxis_title="Date",
            yaxis_title="Bankroll (€)",
            height=420,
        )
        st.plotly_chart(fig_eq, use_container_width=True)

    with c_right:
        rel_anc = pd.DataFrame(report.get("reliability_diagram_anchored") or [])
        rel_ens = pd.DataFrame(report["reliability_diagram_ensemble"])
        rel_mkt = pd.DataFrame(report["reliability_diagram_market"])
        fig_cal = go.Figure()
        fig_cal.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Perfect Calibration",
                line={"dash": "dash", "color": "gray"},
            )
        )
        if not rel_anc.empty:
            fig_cal.add_trace(
                go.Scatter(
                    x=rel_anc["mean_predicted"],
                    y=rel_anc["empirical_frequency"],
                    mode="lines+markers",
                    name=f"Market-Anchored (ECE={cal.get('ece_anchored', 0):.4f})",
                    line={"color": "#00a86b", "width": 2.5},
                )
            )
        if not rel_ens.empty:
            fig_cal.add_trace(
                go.Scatter(
                    x=rel_ens["mean_predicted"],
                    y=rel_ens["empirical_frequency"],
                    mode="lines+markers",
                    name=f"Pure Ensemble (ECE={cal['ece_ensemble']:.4f})",
                    line={"color": "#1f77b4", "width": 2.0},
                )
            )
        if not rel_mkt.empty:
            fig_cal.add_trace(
                go.Scatter(
                    x=rel_mkt["mean_predicted"],
                    y=rel_mkt["empirical_frequency"],
                    mode="lines+markers",
                    name=f"Market Open (ECE={cal['ece_market_open']:.4f})",
                    line={"color": "#ff7f0e", "width": 1.8, "dash": "dot"},
                )
            )
        fig_cal.update_layout(
            title="Reliability Diagram (Probability Calibration)",
            xaxis_title="Mean Predicted Probability",
            yaxis_title="Observed Outcome Frequency",
            height=420,
        )
        st.plotly_chart(fig_cal, use_container_width=True)

    st.subheader("Strategy & Calibration Comparison")
    comp_df = pd.DataFrame(
        [
            {
                "Model / Strategy": "Market-Anchored Bayesian Ensemble (Line Shop Max)",
                "Log-Loss (↓)": cal.get("log_loss_anchored"),
                "Brier Score (↓)": cal.get("brier_anchored"),
                "Bets": bet_shop.get("n_bets"),
                "Yield (%)": bet_shop.get("yield_pct"),
                "ROI (%)": bet_shop.get("roi_pct"),
                "Max DD (%)": bet_shop.get("max_drawdown_pct"),
                "CLV Raw / No-Vig (%)": clv_shop,
            },
            {
                "Model / Strategy": "Pure Statistical Ensemble (vs Pinnacle Open)",
                "Log-Loss (↓)": cal["log_loss_ensemble"],
                "Brier Score (↓)": cal["brier_ensemble"],
                "Bets": bet_pure["n_bets"],
                "Yield (%)": bet_pure["yield_pct"],
                "ROI (%)": bet_pure["roi_pct"],
                "Max DD (%)": bet_pure["max_drawdown_pct"],
                "CLV Raw / No-Vig (%)": (
                    f"{bet_pure['avg_clv_raw_pct']:+.2f}% / {bet_pure['avg_clv_novig_pct']:+.2f}%"
                ),
            },
            {
                "Model / Strategy": "Dixon-Coles (Time-Decayed MLE)",
                "Log-Loss (↓)": cal["log_loss_dixon_coles"],
                "Brier Score (↓)": cal["brier_dixon_coles"],
                "Bets": None,
                "Yield (%)": None,
                "ROI (%)": None,
                "Max DD (%)": None,
                "CLV Raw / No-Vig (%)": "—",
            },
            {
                "Model / Strategy": "Calibrated LightGBM (91 Gold Features: xG + Europe + Elo)",
                "Log-Loss (↓)": cal["log_loss_gbm"],
                "Brier Score (↓)": cal["brier_gbm"],
                "Bets": None,
                "Yield (%)": None,
                "ROI (%)": None,
                "Max DD (%)": None,
                "CLV Raw / No-Vig (%)": "—",
            },
            {
                "Model / Strategy": "Pinnacle Closing Line (Power Devigged)",
                "Log-Loss (↓)": cal["log_loss_pinnacle_close"],
                "Brier Score (↓)": cal["brier_pinnacle_close"],
                "Bets": None,
                "Yield (%)": None,
                "ROI (%)": None,
                "Max DD (%)": None,
                "CLV Raw / No-Vig (%)": "Benchmark",
            },
        ]
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.subheader("Per-Season Breakdown")
    st.dataframe(pd.DataFrame(report["per_season"]), use_container_width=True, hide_index=True)

    if not fi_df.empty:
        st.subheader("Top 15 LightGBM Feature Importances (xG, Elo & European Fatigue)")
        top_fi = fi_df.head(15).iloc[::-1]
        fig_fi = px.bar(
            top_fi,
            x="importance",
            y="feature",
            orientation="h",
            color="importance",
            color_continuous_scale="Teal",
            title="LightGBM Split Importance",
        )
        fig_fi.update_layout(height=420, showlegend=False)
        st.plotly_chart(fig_fi, use_container_width=True)


def render_power_ratings_tab(res: dict[str, object]) -> None:
    """Tab 4: Dixon-Coles latent Attack (alpha) and Defense (beta) team power ratings."""
    bundle = res["bundle"]
    if bundle is None:
        st.warning("Model bundle not found. Run `scripts/run_training.py` first.")
        return

    dc = bundle["ensemble"].dc_model
    ratings_df = dc.get_team_ratings()

    st.subheader(
        f"Dixon-Coles Latent Team Power Ratings "
        f"(Home Advantage γ = {dc.home_adv_:.4f}, Low-Score ρ = {dc.rho_:.4f})"
    )

    fig_quad = px.scatter(
        ratings_df,
        x="attack_alpha",
        y="defense_beta",
        text="team",
        color="overall_power",
        color_continuous_scale="RdYlGn",
        labels={
            "attack_alpha": "Attack Strength (α — higher is stronger)",
            "defense_beta": "Defense Weakness (β — lower concedes fewer goals)",
            "overall_power": "Overall Power",
        },
        title="Attack vs Defense Quadrant (Top-Right = Strong Attack & Tight Defense)",
    )
    fig_quad.update_traces(textposition="top center", marker={"size": 11})
    fig_quad.update_yaxes(autorange="reversed")
    fig_quad.add_vline(x=1.0, line_dash="dash", line_color="gray")
    med_def = float(ratings_df["defense_beta"].median())
    fig_quad.add_hline(y=med_def, line_dash="dash", line_color="gray")
    fig_quad.update_layout(height=520)
    st.plotly_chart(fig_quad, use_container_width=True)

    st.dataframe(
        ratings_df.style.format(
            {
                "attack_alpha": "{:.3f}",
                "defense_beta": "{:.3f}",
                "log_attack": "{:+.3f}",
                "log_defense": "{:+.3f}",
                "overall_power": "{:+.3f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )


def main() -> None:
    st.title("⚽ Football Quant Predictor — Serie A & UCL Quantitative Engine")
    res = load_resources()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Live Fixtures & Line Shopping",
            "Match Predictor & Availability",
            "Backtest & Calibration",
            "Team Power Ratings",
        ]
    )
    with tab1:
        render_live_fixtures_tab(res)
    with tab2:
        render_match_predictor_tab(res)
    with tab3:
        render_backtest_tab(res)
    with tab4:
        render_power_ratings_tab(res)


if __name__ == "__main__":
    main()
