"""Tests for competitive upgrades: xG proxy, European fatigue, squad absences, and line shopping."""

from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from football_predictor.betting.line_shopping import (
    bayesian_market_shrinkage,
    evaluate_line_shopping,
    evaluate_two_way_market,
    optimize_shrinkage_weight,
)
from football_predictor.config import BettingConfig, FeaturesConfig, load_settings
from football_predictor.features.feature_store import PointInTimeFeatureStore
from football_predictor.ingestion.availability import (
    PlayerAbsence,
    build_availability_report,
    compute_availability_penalties,
)
from football_predictor.ingestion.european_schedule import american_to_decimal
from football_predictor.ingestion.football_data import estimate_shots_xg_proxy


def test_american_to_decimal_odds_conversion() -> None:
    assert american_to_decimal("+225") == pytest.approx(3.25, abs=1e-4)
    assert american_to_decimal("-110") == pytest.approx(1.9091, abs=1e-4)
    assert american_to_decimal("EVEN") == pytest.approx(2.0, abs=1e-4)
    assert american_to_decimal(None) is None


def test_shots_xg_proxy_bounds_and_monotonicity() -> None:
    shots = pd.Series([0.0, 10.0, 25.0])
    sot = pd.Series([0.0, 4.0, 15.0])
    xg = estimate_shots_xg_proxy(shots, sot)
    assert float(xg.iloc[0]) == pytest.approx(0.05)
    assert float(xg.iloc[1]) == pytest.approx(0.29 * 4 + 0.055 * 6)
    assert float(xg.iloc[2]) <= 5.50
    assert xg.iloc[0] < xg.iloc[1] < xg.iloc[2]


def test_european_schedule_fatigue_and_turnover_features() -> None:
    """Verify true cross-competition rest days, midweek Europe, 14d congestion & upcoming UCL."""
    silver = pd.DataFrame(
        [
            {
                "match_id": "M1",
                "league": "I1",
                "season": "2627",
                "match_date": date(2026, 11, 22),
                "match_timestamp": datetime(2026, 11, 22, 18, 0),
                "home_team_id": "inter",
                "away_team_id": "napoli",
                "home_team": "Inter",
                "away_team": "Napoli",
                "fthg": 2,
                "ftag": 1,
                "xg_home": 2.1,
                "xg_away": 0.9,
                "ftr": "H",
                "hs": 14.0,
                "as_": 8.0,
                "hst": 6.0,
                "ast": 3.0,
            },
            {
                "match_id": "M2",
                "league": "I1",
                "season": "2627",
                "match_date": date(2026, 11, 29),
                "match_timestamp": datetime(2026, 11, 29, 18, 0),
                "home_team_id": "inter",
                "away_team_id": "napoli",
                "home_team": "Inter",
                "away_team": "Napoli",
                "fthg": 1,
                "ftag": 1,
                "xg_home": 1.3,
                "xg_away": 1.1,
                "ftr": "D",
                "hs": 11.0,
                "as_": 10.0,
                "hst": 4.0,
                "ast": 4.0,
            },
        ]
    )
    # Inter played UCL on Nov 25 (4d before Nov 29); Napoli plays UCL Dec 2 (3d after)
    cups = pd.DataFrame(
        [
            {
                "event_id": "ucl_1",
                "competition": "uefa.champions",
                "season": "2026",
                "match_date": date(2026, 11, 25),
                "home_team_id": "inter",
                "away_team_id": "real_madrid",
                "home_team": "Inter",
                "away_team": "Real Madrid",
                "is_european": True,
                "is_domestic_cup": False,
                "status": "post",
            },
            {
                "event_id": "ucl_2",
                "competition": "uefa.champions",
                "season": "2026",
                "match_date": date(2026, 12, 2),
                "home_team_id": "napoli",
                "away_team_id": "arsenal",
                "home_team": "Napoli",
                "away_team": "Arsenal",
                "is_european": True,
                "is_domestic_cup": False,
                "status": "pre",
            },
        ]
    )

    store = PointInTimeFeatureStore(FeaturesConfig(ema_spans=[5]))
    gold = store.build_features(silver, cup_matches_df=cups)
    m2 = gold.loc[gold["match_id"] == "M2"].iloc[0]

    # League-only rest is 7 days for both; true cross-comp rest is 4 days for Inter, 7 for Napoli
    assert m2["rest_days_home"] == pytest.approx(7.0)
    assert m2["true_rest_days_home"] == pytest.approx(4.0)
    assert m2["true_rest_days_away"] == pytest.approx(7.0)
    assert m2["played_midweek_europe_home"] == pytest.approx(1.0)
    assert m2["played_midweek_europe_away"] == pytest.approx(0.0)
    assert m2["matches_last_14d_home"] == pytest.approx(2.0)  # Nov 22 Serie A + Nov 25 UCL
    assert m2["matches_last_14d_away"] == pytest.approx(1.0)  # Nov 22 Serie A only
    assert m2["upcoming_europe_4d_home"] == pytest.approx(0.0)
    assert m2["upcoming_europe_4d_away"] == pytest.approx(1.0)  # Dec 2 UCL is 3 days after Nov 29
    # xG EMA(5) strictly from M1
    assert m2["home_xg_for_ema_5"] == pytest.approx(2.1)
    assert m2["away_xg_for_ema_5"] == pytest.approx(0.9)


def test_squad_availability_penalties_and_model_directionality() -> None:
    """Missing star striker must reduce Home xG & P(H); missing star defender boosts Away xG."""
    att_pen, def_pen = compute_availability_penalties(
        [PlayerAbsence(player_name="Lautaro Martinez", role="att", importance="star", status="out")]
    )
    assert att_pen > 0.08
    assert def_pen < 0.02

    # Questionable player has strictly smaller penalty than confirmed out
    att_q, _ = compute_availability_penalties(
        [
            PlayerAbsence(
                player_name="Lautaro Martinez", role="att", importance="star", status="questionable"
            )
        ]
    )
    assert 0.0 < att_q < att_pen

    # Saturation cap prevents extreme runaway values even with 10 missing players
    many = [
        PlayerAbsence(player_name=f"P{i}", role="att", importance="star", status="out")
        for i in range(10)
    ]
    att_many, _ = compute_availability_penalties(many)
    assert att_many < 0.35

    # Verify directionality on trained bundle if present
    settings = load_settings()
    bundle_path = settings.paths.artifacts_dir / "model_bundle.joblib"
    if not bundle_path.exists():
        pytest.skip("Model bundle not trained yet.")
    import joblib

    dc = joblib.load(bundle_path)["ensemble"].dc_model
    lam0, mu0 = dc.expected_goals("inter", "ac_milan")
    rep_att = build_availability_report(
        "inter",
        "Inter",
        [PlayerAbsence(player_name="Star Forward", role="att", importance="star", status="out")],
    )
    lam1, mu1 = dc.expected_goals(
        "inter",
        "ac_milan",
        home_att_penalty=rep_att.attack_log_penalty,
        home_def_penalty=rep_att.defense_log_penalty,
    )
    assert lam1 < lam0

    rep_def = build_availability_report(
        "inter",
        "Inter",
        [PlayerAbsence(player_name="Star CB", role="def", importance="star", status="out")],
    )
    _, mu2 = dc.expected_goals(
        "inter",
        "ac_milan",
        home_att_penalty=rep_def.attack_log_penalty,
        home_def_penalty=rep_def.defense_log_penalty,
    )
    assert mu2 > mu0


def test_bayesian_market_shrinkage_and_line_shopping() -> None:
    p_model = np.array([0.60, 0.22, 0.18])
    p_sharp = np.array([0.50, 0.26, 0.24])

    p_0 = bayesian_market_shrinkage(p_model, p_sharp, model_weight=0.0)
    p_1 = bayesian_market_shrinkage(p_model, p_sharp, model_weight=1.0)
    p_mid = bayesian_market_shrinkage(p_model, p_sharp, model_weight=0.25)

    np.testing.assert_allclose(p_0, p_sharp, atol=1e-9)
    np.testing.assert_allclose(p_1, p_model, atol=1e-9)
    assert float(p_mid.sum()) == pytest.approx(1.0, abs=1e-12)
    assert p_sharp[0] < p_mid[0] < p_model[0]

    # Line shopping picks best bookmaker per outcome and detects soft-line EV
    cfg = BettingConfig(line_shopping_min_ev=0.02, kelly_fraction=0.25, max_stake_fraction=0.03)
    signals = evaluate_line_shopping(
        model_probs=[0.56, 0.24, 0.20],
        sharp_odds=[1.92, 3.55, 4.30],
        bookmakers={
            "Bet365": {"H": 1.90, "D": 3.50, "A": 4.20},
            "SoftBook": {"H": 2.15, "D": 3.40, "A": 4.10},
        },
        bankroll=1000.0,
        config=cfg,
        model_weight=0.25,
    )
    h_sig = signals[0]
    assert h_sig.best_bookmaker == "SoftBook"
    assert h_sig.best_odds == pytest.approx(2.15)
    assert h_sig.is_value_bet is True
    assert 0.0 < h_sig.recommended_stake <= 30.0

    # Two-way market (Over/Under 2.5) evaluation
    ou = evaluate_two_way_market(0.60, 0.40, 1.90, 1.95, 1000.0, cfg, ("Over 2.5", "Under 2.5"))
    assert ou[0].outcome == "Over 2.5"
    assert ou[0].expected_value == pytest.approx(0.60 * 1.90 - 1.0, abs=1e-9)
    assert ou[0].is_value_bet is True
    assert ou[1].is_value_bet is False

    # Shrinkage weight optimizer returns valid weight in [0, 1]
    rng = np.random.default_rng(7)
    y = rng.integers(0, 3, size=60)
    ps = np.full((60, 3), 1 / 3)
    pm = np.full((60, 3), 1 / 3)
    w, _ = optimize_shrinkage_weight(y, pm, ps)
    assert 0.0 <= w <= 1.0


def test_dashboard_i18n_it_en_key_parity() -> None:
    from football_predictor.dashboard.i18n import TRANSLATIONS, t

    it_keys = set(TRANSLATIONS["it"].keys())
    en_keys = set(TRANSLATIONS["en"].keys())
    assert it_keys == en_keys, f"Mismatched i18n keys: {it_keys ^ en_keys}"
    assert "Serie A" in t("it", "app_title")
    assert "Serie A" in t("en", "app_title")
