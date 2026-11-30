"""Bilingual (IT / EN) Streamlit quantitative dashboard for Football Quant Predictor.

Run with:
    streamlit run src/football_predictor/dashboard/app.py
"""

from __future__ import annotations

import json
from datetime import date, timedelta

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
from football_predictor.dashboard.i18n import LangCode, t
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


def _absence_builder_ui(prefix: str, team_label: str, lang: LangCode) -> list[PlayerAbsence]:
    """Compact interactive widget for adding injured/suspended/rested players."""
    count = st.number_input(
        t(lang, "abs_count_label", team=team_label),
        min_value=0,
        max_value=5,
        value=0,
        step=1,
        key=f"{prefix}_abs_count",
    )
    role_labels = {"att": "ATT", "mid": "MID", "def": "DEF", "gk": "GK"}
    imp_labels = {
        "star": t(lang, "imp_star"),
        "starter": t(lang, "imp_starter"),
        "rotation": t(lang, "imp_rotation"),
    }
    status_labels = {
        "out": t(lang, "status_out"),
        "questionable": t(lang, "status_questionable"),
    }
    absences: list[PlayerAbsence] = []
    for i in range(int(count)):
        c1, c2, c3, c4 = st.columns([1.8, 1.0, 1.1, 1.1])
        name = c1.text_input(
            t(lang, "player_lbl"),
            value=f"Player {i + 1}",
            key=f"{prefix}_name_{i}",
            label_visibility="collapsed",
        )
        role = c2.selectbox(
            t(lang, "role_lbl"),
            ["att", "mid", "def", "gk"],
            format_func=lambda r, lbl=role_labels: lbl[r],
            key=f"{prefix}_role_{i}",
            label_visibility="collapsed",
        )
        imp = c3.selectbox(
            t(lang, "weight_lbl"),
            ["star", "starter", "rotation"],
            format_func=lambda x, lbl=imp_labels: lbl[x],
            key=f"{prefix}_imp_{i}",
            label_visibility="collapsed",
        )
        status = c4.selectbox(
            t(lang, "status_lbl"),
            ["out", "questionable"],
            format_func=lambda x, lbl=status_labels: lbl[x],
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


def render_live_fixtures_tab(res: dict[str, object], lang: LangCode) -> None:
    """Tab 1: Automatic upcoming Serie A / UCL fixtures, fatigue flags, and live Line Shopping."""
    bundle = res["bundle"]
    silver_df: pd.DataFrame = res["silver_df"]  # type: ignore[assignment]
    cup_df: pd.DataFrame = res["cup_df"]  # type: ignore[assignment]
    feature_store: PointInTimeFeatureStore = res["feature_store"]  # type: ignore[assignment]
    live_service: LiveFixturesService = res["live_service"]  # type: ignore[assignment]
    settings = res["settings"]

    if bundle is None or silver_df.empty:
        st.error(t(lang, "missing_artifacts_err"))
        return

    with st.expander(t(lang, "live_help_title"), expanded=False):
        st.markdown(t(lang, "live_help_body"))

    ensemble = bundle["ensemble"]

    c_top1, c_top2, c_top3, c_top4 = st.columns([1.2, 1.0, 1.2, 1.2])
    comp_labels = {"I1": t(lang, "comp_serie_a"), "CL": t(lang, "comp_ucl")}
    league = c_top1.selectbox(
        t(lang, "competition"),
        ["I1", "CL"],
        format_func=lambda c: comp_labels[c],
    )
    days_ahead = c_top2.slider(t(lang, "horizon_days"), 3, 14, 10)
    bankroll = c_top3.number_input(
        t(lang, "bankroll"),
        min_value=10.0,
        value=float(settings.betting.initial_bankroll),
        step=100.0,
        key="live_bankroll",
    )
    shrink_w = c_top4.slider(
        t(lang, "model_weight_sharp"),
        0.0,
        1.0,
        float(round(ensemble.market_shrinkage_w_, 2)),
        0.05,
        help=t(lang, "model_weight_help"),
    )

    odds_key_ok = live_service.odds_client.has_api_key
    apif_key_ok = live_service.availability_client.has_api_football_key
    odds_status = t(lang, "status_active") if odds_key_ok else t(lang, "status_opt_odds")
    apif_status = t(lang, "status_active") if apif_key_ok else t(lang, "status_opt_apif")
    st.caption(t(lang, "sources_caption", odds_status=odds_status, apif_status=apif_status))

    c_btn1, c_btn2 = st.columns([1.2, 2.5])
    fetch_avail = c_btn2.checkbox(t(lang, "fetch_avail_cb"), value=apif_key_ok)
    load_clicked = c_btn1.button(t(lang, "load_fixtures_btn"), type="primary")

    cache_key = f"live_fixtures_{league}_{days_ahead}_{fetch_avail}"
    if load_clicked or cache_key not in st.session_state:
        with st.spinner(t(lang, "loading_fixtures")):
            st.session_state[cache_key] = live_service.get_upcoming_fixtures(
                league=league,
                days_ahead=days_ahead,
                include_availability=fetch_avail,
            )

    fixtures: list[dict[str, object]] = st.session_state.get(cache_key, [])
    if not fixtures:
        st.info(t(lang, "no_fixtures_info"))
        return

    rows_summary: list[dict[str, object]] = []
    ranked_bets: list[dict[str, object]] = []
    cup_index = feature_store.build_cup_index(cup_df)
    last_silver_date = pd.to_datetime(silver_df["match_date"]).dt.date.max()
    latest_states = feature_store.compute_causal_states(
        silver_df, as_of_date=last_silver_date + timedelta(days=1)
    )
    ds = t(lang, "days_suffix")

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
            badges.append(t(lang, "badge_euro_home"))
        if float(feats["played_midweek_europe_away"].iloc[0]) > 0:
            badges.append(t(lang, "badge_euro_away"))
        if float(feats["upcoming_europe_4d_home"].iloc[0]) > 0:
            badges.append(t(lang, "badge_up_home"))
        if float(feats["upcoming_europe_4d_away"].iloc[0]) > 0:
            badges.append(t(lang, "badge_up_away"))
        if h_abs or a_abs:
            badges.append(t(lang, "badge_absences", h=len(h_abs), a=len(a_abs)))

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
                best_signal_txt = t(
                    lang,
                    "signal_pass",
                    out=top_sig.outcome,
                    ev=top_sig.expected_value * 100,
                )
            for s in shop_sigs:
                if s.is_value_bet:
                    ranked_bets.append(
                        {
                            t(lang, "col_date"): str(m_date),
                            t(lang, "col_match"): f"{fx['home_team']} vs {fx['away_team']}",
                            t(lang, "col_outcome"): s.outcome,
                            t(lang, "col_best_book"): s.best_bookmaker,
                            t(lang, "col_best_odd"): round(s.best_odds, 2),
                            t(lang, "col_sharp_odd"): round(s.sharp_odds, 2),
                            t(lang, "col_anchored_fair"): round(s.anchored_fair_odds, 2),
                            t(lang, "col_ev_pct"): round(s.expected_value * 100, 2),
                            t(lang, "col_kelly_eur"): round(s.recommended_stake, 2),
                        }
                    )

        rows_summary.append(
            {
                t(lang, "col_date"): str(m_date),
                t(lang, "col_match"): f"{fx['home_team']} vs {fx['away_team']}",
                t(lang, "col_p_1x2"): (
                    f"{mk.p_home * 100:.0f}% / {mk.p_draw * 100:.0f}% / {mk.p_away * 100:.0f}%"
                ),
                t(lang, "col_fair_1x2"): (
                    f"{1 / mk.p_home:.2f} / {1 / mk.p_draw:.2f} / {1 / mk.p_away:.2f}"
                ),
                t(lang, "col_o25_btts"): f"{mk.p_over_25 * 100:.0f}% / {mk.p_btts_yes * 100:.0f}%",
                t(lang, "col_true_rest"): (
                    f"{int(feats['true_rest_days_home'].iloc[0])}{ds} / "
                    f"{int(feats['true_rest_days_away'].iloc[0])}{ds}"
                ),
                t(lang, "col_alerts"): " | ".join(badges) if badges else "—",
                t(lang, "col_line_shop"): best_signal_txt,
            }
        )

    st.subheader(t(lang, "upcoming_header", n=len(rows_summary)))
    st.dataframe(pd.DataFrame(rows_summary), use_container_width=True, hide_index=True)

    st.subheader(t(lang, "scanner_header"))
    if ranked_bets:
        ev_col = t(lang, "col_ev_pct")
        rb_df = pd.DataFrame(ranked_bets).sort_values(ev_col, ascending=False)
        st.dataframe(rb_df, use_container_width=True, hide_index=True)
    else:
        st.info(t(lang, "no_live_vb_info"))


def render_match_predictor_tab(res: dict[str, object], lang: LangCode) -> None:
    """Tab 2: Deep Match Predictor with Squad Absences, Line Shopping, O/U 2.5, BTTS & Heatmap."""
    bundle = res["bundle"]
    silver_df: pd.DataFrame = res["silver_df"]  # type: ignore[assignment]
    cup_df: pd.DataFrame = res["cup_df"]  # type: ignore[assignment]
    feature_store: PointInTimeFeatureStore = res["feature_store"]  # type: ignore[assignment]
    settings = res["settings"]

    if bundle is None or silver_df.empty:
        st.error(t(lang, "missing_artifacts_err"))
        return

    with st.expander(t(lang, "pred_help_title"), expanded=False):
        st.markdown(t(lang, "pred_help_body"))

    ensemble = bundle["ensemble"]
    ratings_df = ensemble.dc_model.get_team_ratings()
    team_map = dict(zip(ratings_df["team"], ratings_df["team_id"], strict=True))
    team_names = sorted(team_map.keys())

    st.subheader(t(lang, "pred_subheader"))
    c1, c2, c3 = st.columns([2, 2, 1.5])
    default_home = team_names.index("Inter") if "Inter" in team_names else 0
    default_away = team_names.index("AC Milan") if "AC Milan" in team_names else 1

    home_name = c1.selectbox(t(lang, "home_team"), team_names, index=default_home)
    away_name = c2.selectbox(t(lang, "away_team"), team_names, index=default_away)
    as_of = c3.date_input(t(lang, "match_date"), value=date.today())

    if home_name == away_name:
        st.warning(t(lang, "distinct_teams_warn"))
        return

    with st.expander(t(lang, "abs_expander")):
        st.caption(t(lang, "abs_caption"))
        ac1, ac2 = st.columns(2)
        with ac1:
            home_absences = _absence_builder_ui("home", home_name, lang)
        with ac2:
            away_absences = _absence_builder_ui("away", away_name, lang)

    st.markdown(t(lang, "odds_section_hdr"))
    o1, o2, o3, o4 = st.columns([1.2, 1.2, 1.2, 1.4])
    odd_h = o1.number_input(t(lang, "soft_odd_1"), min_value=1.02, value=2.05, step=0.05)
    odd_d = o2.number_input(t(lang, "soft_odd_x"), min_value=1.02, value=3.55, step=0.05)
    odd_a = o3.number_input(t(lang, "soft_odd_2"), min_value=1.02, value=4.10, step=0.05)
    bankroll = o4.number_input(
        t(lang, "bankroll"),
        min_value=10.0,
        value=float(settings.betting.initial_bankroll),
        step=100.0,
        key="mp_bankroll",
    )

    use_sharp_anchor = st.checkbox(t(lang, "use_sharp_cb"), value=True)
    sharp_h, sharp_d, sharp_a = odd_h, odd_d, odd_a
    shrink_w = float(round(ensemble.market_shrinkage_w_, 2))
    if use_sharp_anchor:
        s1, s2, s3, s4 = st.columns([1.2, 1.2, 1.2, 1.4])
        sharp_h = s1.number_input(t(lang, "sharp_odd_1"), 1.02, 50.0, 1.92, 0.02)
        sharp_d = s2.number_input(t(lang, "sharp_odd_x"), 1.02, 50.0, 3.50, 0.02)
        sharp_a = s3.number_input(t(lang, "sharp_odd_2"), 1.02, 50.0, 4.25, 0.02)
        shrink_w = s4.slider(t(lang, "omega_short"), 0.0, 1.0, shrink_w, 0.05, key="mp_shrink_w")

    with st.expander(t(lang, "secondary_expander")):
        t1, t2, t3, t4 = st.columns(4)
        odd_o25 = t1.number_input(t(lang, "odd_o25"), min_value=1.02, value=1.85, step=0.05)
        odd_u25 = t2.number_input(t(lang, "odd_u25"), min_value=1.02, value=2.00, step=0.05)
        odd_btts_y = t3.number_input(t(lang, "odd_btts_y"), min_value=1.02, value=1.80, step=0.05)
        odd_btts_n = t4.number_input(t(lang, "odd_btts_n"), min_value=1.02, value=2.05, step=0.05)

    p1, p2, p3 = st.columns(3)
    devig_method = p1.selectbox(t(lang, "devig_method"), ["power", "multiplicative"], index=0)
    min_ev_pct = p2.slider(t(lang, "min_ev_slider"), 0.0, 15.0, 2.0, 0.5)
    kelly_mult = p3.slider(t(lang, "kelly_slider"), 0.05, 1.0, 0.25, 0.05)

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

    st.caption(
        t(
            lang,
            "context_caption",
            d=as_of,
            h=home_name,
            hr=int(feats_row["true_rest_days_home"].iloc[0]),
            a=away_name,
            ar=int(feats_row["true_rest_days_away"].iloc[0]),
            h14=int(feats_row["matches_last_14d_home"].iloc[0]),
            a14=int(feats_row["matches_last_14d_away"].iloc[0]),
            hxg=float(feats_row["home_xg_for_ema_5"].iloc[0]),
            axg=float(feats_row["away_xg_for_ema_5"].iloc[0]),
            hpen=f"{h_avail.attack_log_penalty:.3f}/{h_avail.defense_log_penalty:.3f}",
            apen=f"{a_avail.attack_log_penalty:.3f}/{a_avail.defense_log_penalty:.3f}",
        )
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
    fair_pfx = t(lang, "fair_prefix")
    vig_pfx = t(lang, "vig_prefix")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        t(lang, "kpi_home"),
        f"{markets.p_home * 100:.1f}%",
        f"{fair_pfx} {1 / markets.p_home:.2f}",
        delta_color="off",
    )
    k2.metric(
        t(lang, "kpi_draw"),
        f"{markets.p_draw * 100:.1f}%",
        f"{fair_pfx} {1 / markets.p_draw:.2f}",
        delta_color="off",
    )
    k3.metric(
        t(lang, "kpi_away"),
        f"{markets.p_away * 100:.1f}%",
        f"{fair_pfx} {1 / markets.p_away:.2f}",
        delta_color="off",
    )
    k4.metric(
        t(lang, "kpi_ou"),
        f"{markets.p_over_25 * 100:.1f}% / {markets.p_under_25 * 100:.1f}%",
        f"xG {markets.expected_home_goals:.2f} - {markets.expected_away_goals:.2f}",
        delta_color="off",
    )
    vig_pct = overround([odd_h, odd_d, odd_a]) * 100.0
    k5.metric(
        t(lang, "kpi_btts"),
        f"{markets.p_btts_yes * 100:.1f}% / {markets.p_btts_no * 100:.1f}%",
        f"{vig_pfx} {vig_pct:.2f}%",
        delta_color="off",
    )

    yes_txt = t(lang, "yes_lbl")
    no_txt = t(lang, "no_lbl")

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
                t(
                    lang,
                    "vb_anchored_banner",
                    out=top.outcome,
                    odd=top.best_odds,
                    sharp=top.sharp_odds,
                    ev=top.expected_value * 100,
                    prob=top.anchored_fair_prob * 100,
                    fair=top.anchored_fair_odds,
                    stake=top.recommended_stake,
                    frac=top.stake_fraction * 100,
                )
            )
        else:
            st.info(t(lang, "no_vb_anchored", thr=min_ev_pct))

        sig_df = pd.DataFrame(
            [
                {
                    t(lang, "col_outcome"): s.outcome,
                    t(lang, "col_model_raw"): round(s.model_raw_prob * 100, 2),
                    t(lang, "col_sharp_fair"): round(s.sharp_fair_prob * 100, 2),
                    t(lang, "col_anchored_prob"): round(s.anchored_fair_prob * 100, 2),
                    t(lang, "col_anchored_fair"): round(s.anchored_fair_odds, 2),
                    t(lang, "col_soft_odd"): round(s.best_odds, 2),
                    t(lang, "col_ev_pct"): round(s.expected_value * 100, 2),
                    t(lang, "col_kelly_eur"): round(s.recommended_stake, 2),
                    t(lang, "col_value_bet"): yes_txt if s.is_value_bet else no_txt,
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
                t(
                    lang,
                    "vb_pure_banner",
                    out=best_bet.outcome,
                    odd=best_bet.bookmaker_odds,
                    ev=best_bet.expected_value * 100,
                    stake=best_bet.recommended_stake,
                )
            )
        else:
            st.info(t(lang, "no_vb_pure", thr=min_ev_pct))
        sig_df = pd.DataFrame(
            [
                {
                    t(lang, "col_outcome"): s.outcome,
                    t(lang, "col_model_prob"): round(s.model_prob * 100, 2),
                    t(lang, "col_mkt_fair"): round(fair_mkt[idx] * 100, 2),
                    t(lang, "col_soft_odd"): round(s.bookmaker_odds, 2),
                    t(lang, "col_model_fair"): round(s.fair_odds, 2),
                    t(lang, "col_ev_pct"): round(s.expected_value * 100, 2),
                    t(lang, "col_kelly_eur"): round(s.recommended_stake, 2),
                    t(lang, "col_value_bet"): yes_txt if s.is_value_bet else no_txt,
                }
                for idx, s in enumerate(signals)
            ]
        )
    st.dataframe(sig_df, use_container_width=True, hide_index=True)

    ou_sigs = evaluate_two_way_market(
        markets.p_over_25,
        markets.p_under_25,
        odd_o25,
        odd_u25,
        bankroll,
        bet_cfg,
        ("Over 2.5", "Under 2.5"),
    )
    btts_labels = (
        ("Goal (BTTS Sì)", "NoGoal (BTTS No)") if lang == "it" else ("BTTS Yes", "BTTS No")
    )
    btts_sigs = evaluate_two_way_market(
        markets.p_btts_yes,
        markets.p_btts_no,
        odd_btts_y,
        odd_btts_n,
        bankroll,
        bet_cfg,
        btts_labels,
    )
    sec_df = pd.DataFrame(
        [
            {
                t(lang, "col_market"): s.outcome,
                t(lang, "col_model_prob"): round(s.model_prob * 100, 2),
                t(lang, "col_model_fair"): round(s.fair_odds, 2),
                t(lang, "col_soft_odd"): round(s.bookmaker_odds, 2),
                t(lang, "col_ev_pct"): round(s.expected_value * 100, 2),
                t(lang, "col_kelly_eur"): round(s.recommended_stake, 2),
                t(lang, "col_value_bet"): yes_txt if s.is_value_bet else no_txt,
            }
            for s in (*ou_sigs, *btts_sigs)
        ]
    )
    st.markdown(t(lang, "secondary_hdr"))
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
            labels={
                "x": t(lang, "hm_x", away=away_name),
                "y": t(lang, "hm_y", home=home_name),
                "color": t(lang, "hm_color"),
            },
            title=t(lang, "hm_title"),
        )
        fig_hm.update_layout(height=440)
        st.plotly_chart(fig_hm, use_container_width=True)

    with col_right:
        sc_col = t(lang, "col_scoreline")
        pr_col = t(lang, "col_prob_pct")
        top_df = pd.DataFrame(
            [
                {sc_col: s.score, pr_col: round(s.probability * 100, 2)}
                for s in markets.top_scorelines
            ]
        )
        fig_bar = px.bar(
            top_df,
            x=sc_col,
            y=pr_col,
            text=pr_col,
            title=t(lang, "top5_title"),
            color=pr_col,
            color_continuous_scale="Teal",
        )
        fig_bar.update_layout(height=440, showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)


def render_backtest_tab(res: dict[str, object], lang: LangCode) -> None:
    """Tab 3: Walk-Forward Backtest comparing Pure Ensemble vs Market-Anchored Line Shopping."""
    report = res["backtest_report"]
    eq_pure: pd.DataFrame = res["equity_pure_df"]  # type: ignore[assignment]
    eq_shop: pd.DataFrame = res["equity_shop_df"]  # type: ignore[assignment]
    fi_df: pd.DataFrame = res["fi_df"]  # type: ignore[assignment]

    if report is None:
        st.warning(t(lang, "bt_missing"))
        return

    with st.expander(t(lang, "bt_help_title"), expanded=False):
        st.markdown(t(lang, "bt_help_body"))

    cal = report["calibration_metrics"]
    bet_pure = report["betting_metrics"]
    bet_shop = report.get("line_shopping_metrics") or {}

    st.subheader(
        t(
            lang,
            "bt_subheader",
            seasons=", ".join(report["test_seasons"]),
            n_matches=report["n_matches"],
            n_refits=report["n_refits"],
        )
    )

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric(
        t(lang, "m_anc_ll"),
        f"{cal.get('log_loss_anchored', cal['log_loss_ensemble']):.4f}",
    )
    m2.metric(t(lang, "m_pin_ll"), f"{cal['log_loss_pinnacle_close']:.4f}")
    m3.metric(t(lang, "m_ens_ll"), f"{cal['log_loss_ensemble']:.4f}")
    m4.metric(t(lang, "m_anc_ece"), f"{cal.get('ece_anchored', cal['ece_ensemble']):.4f}")
    m5.metric(
        t(lang, "m_shop_roi"),
        f"{bet_shop.get('roi_pct', 0.0):+.1f}% / {bet_shop.get('yield_pct', 0.0):+.1f}%",
    )
    clv_raw = bet_shop.get("avg_clv_raw_pct", 0.0)
    clv_nv = bet_shop.get("avg_clv_novig_pct", 0.0)
    clv_shop = f"{clv_raw:+.2f}% / {clv_nv:+.2f}%"
    m6.metric(t(lang, "m_shop_clv"), clv_shop)

    c_left, c_right = st.columns(2)
    with c_left:
        fig_eq = go.Figure()
        if not eq_shop.empty:
            fig_eq.add_trace(
                go.Scatter(
                    x=eq_shop["date"],
                    y=eq_shop["bankroll"],
                    mode="lines",
                    name=t(lang, "eq_shop_name"),
                    line={"color": "#00a86b", "width": 2.8},
                )
            )
        if not eq_pure.empty:
            fig_eq.add_trace(
                go.Scatter(
                    x=eq_pure["date"],
                    y=eq_pure["bankroll"],
                    mode="lines",
                    name=t(lang, "eq_pure_name"),
                    line={"color": "#d62728", "width": 1.8, "dash": "dot"},
                )
            )
        fig_eq.add_hline(
            y=bet_pure["initial_bankroll"],
            line_dash="dash",
            line_color="gray",
            annotation_text=t(lang, "eq_init_line"),
        )
        fig_eq.update_layout(
            title=t(lang, "eq_title"),
            xaxis_title=t(lang, "col_date"),
            yaxis_title=t(lang, "eq_y"),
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
                name=t(lang, "cal_perfect"),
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
                    name=f"Ensemble (ECE={cal['ece_ensemble']:.4f})",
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
            title=t(lang, "cal_title"),
            xaxis_title=t(lang, "cal_x"),
            yaxis_title=t(lang, "cal_y"),
            height=420,
        )
        st.plotly_chart(fig_cal, use_container_width=True)

    st.subheader(t(lang, "comp_hdr"))
    strat_col = t(lang, "col_strategy")
    comp_df = pd.DataFrame(
        [
            {
                strat_col: t(lang, "eq_shop_name"),
                "Log-Loss (↓)": cal.get("log_loss_anchored"),
                "Brier Score (↓)": cal.get("brier_anchored"),
                "Bet": bet_shop.get("n_bets"),
                "Yield (%)": bet_shop.get("yield_pct"),
                "ROI (%)": bet_shop.get("roi_pct"),
                "Max DD (%)": bet_shop.get("max_drawdown_pct"),
                "CLV Raw / No-Vig (%)": clv_shop,
            },
            {
                strat_col: t(lang, "eq_pure_name"),
                "Log-Loss (↓)": cal["log_loss_ensemble"],
                "Brier Score (↓)": cal["brier_ensemble"],
                "Bet": bet_pure["n_bets"],
                "Yield (%)": bet_pure["yield_pct"],
                "ROI (%)": bet_pure["roi_pct"],
                "Max DD (%)": bet_pure["max_drawdown_pct"],
                "CLV Raw / No-Vig (%)": (
                    f"{bet_pure['avg_clv_raw_pct']:+.2f}% / {bet_pure['avg_clv_novig_pct']:+.2f}%"
                ),
            },
            {
                strat_col: "Dixon-Coles (Time-Decayed MLE)",
                "Log-Loss (↓)": cal["log_loss_dixon_coles"],
                "Brier Score (↓)": cal["brier_dixon_coles"],
                "Bet": None,
                "Yield (%)": None,
                "ROI (%)": None,
                "Max DD (%)": None,
                "CLV Raw / No-Vig (%)": "—",
            },
            {
                strat_col: "Calibrated LightGBM (91 Gold Features: xG + Europe + Elo)",
                "Log-Loss (↓)": cal["log_loss_gbm"],
                "Brier Score (↓)": cal["brier_gbm"],
                "Bet": None,
                "Yield (%)": None,
                "ROI (%)": None,
                "Max DD (%)": None,
                "CLV Raw / No-Vig (%)": "—",
            },
            {
                strat_col: "Pinnacle Closing Line (Power Devigged)",
                "Log-Loss (↓)": cal["log_loss_pinnacle_close"],
                "Brier Score (↓)": cal["brier_pinnacle_close"],
                "Bet": None,
                "Yield (%)": None,
                "ROI (%)": None,
                "Max DD (%)": None,
                "CLV Raw / No-Vig (%)": "Benchmark",
            },
        ]
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.subheader(t(lang, "season_hdr"))
    st.dataframe(pd.DataFrame(report["per_season"]), use_container_width=True, hide_index=True)

    if not fi_df.empty:
        st.subheader(t(lang, "fi_hdr"))
        top_fi = fi_df.head(15).iloc[::-1]
        fig_fi = px.bar(
            top_fi,
            x="importance",
            y="feature",
            orientation="h",
            color="importance",
            color_continuous_scale="Teal",
            title=t(lang, "fi_title"),
        )
        fig_fi.update_layout(height=420, showlegend=False)
        st.plotly_chart(fig_fi, use_container_width=True)


def render_power_ratings_tab(res: dict[str, object], lang: LangCode) -> None:
    """Tab 4: Dixon-Coles latent Attack (alpha) and Defense (beta) team power ratings."""
    bundle = res["bundle"]
    if bundle is None:
        st.warning(t(lang, "rat_missing"))
        return

    with st.expander(t(lang, "rat_help_title"), expanded=False):
        st.markdown(t(lang, "rat_help_body"))

    dc = bundle["ensemble"].dc_model
    ratings_df = dc.get_team_ratings()

    st.subheader(t(lang, "rat_subheader", gamma=dc.home_adv_, rho=dc.rho_))

    fig_quad = px.scatter(
        ratings_df,
        x="attack_alpha",
        y="defense_beta",
        text="team",
        color="overall_power",
        color_continuous_scale="RdYlGn",
        labels={
            "attack_alpha": t(lang, "rat_x"),
            "defense_beta": t(lang, "rat_y"),
            "overall_power": t(lang, "rat_power"),
        },
        title=t(lang, "rat_title"),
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
    hdr_col, lang_col = st.columns([4.2, 1.0])
    with lang_col:
        lang_choice = st.radio(
            "🌐 Lingua / Language",
            options=["it", "en"],
            format_func=lambda code: "🇮🇹 Italiano" if code == "it" else "🇬🇧 English",
            horizontal=True,
            index=0,
            key="ui_lang",
        )
    lang: LangCode = lang_choice  # type: ignore[assignment]
    with hdr_col:
        st.title(t(lang, "app_title"))

    res = load_resources()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            t(lang, "tab_live"),
            t(lang, "tab_predictor"),
            t(lang, "tab_backtest"),
            t(lang, "tab_ratings"),
        ]
    )
    with tab1:
        render_live_fixtures_tab(res, lang)
    with tab2:
        render_match_predictor_tab(res, lang)
    with tab3:
        render_backtest_tab(res, lang)
    with tab4:
        render_power_ratings_tab(res, lang)


if __name__ == "__main__":
    main()
