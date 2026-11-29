"""FastAPI serving layer: /predict, /fixtures/upcoming, /line-shop, /value-bets, /metrics."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, model_validator

from football_predictor.betting.devig import devig_odds, overround
from football_predictor.betting.line_shopping import (
    LineShoppingSignal,
    evaluate_line_shopping,
    evaluate_two_way_market,
)
from football_predictor.betting.strategy import (
    ValueBetSignal,
    evaluate_match_bets,
    select_best_value_bet,
)
from football_predictor.config import AppSettings, load_settings, setup_logging
from football_predictor.db.duckdb_manager import DuckDBManager
from football_predictor.features.feature_store import PointInTimeFeatureStore
from football_predictor.ingestion.availability import (
    PlayerAbsence,
    TeamAvailabilityReport,
    build_availability_report,
)
from football_predictor.ingestion.entity_resolution import TeamResolver
from football_predictor.ingestion.odds_api import LiveFixturesService
from football_predictor.models.base import MarketProbabilities
from football_predictor.models.ensemble import LogLossEnsembleModel

logger = logging.getLogger(__name__)


@dataclass
class _AppState:
    settings: AppSettings
    resolver: TeamResolver
    feature_store: PointInTimeFeatureStore
    live_service: LiveFixturesService
    silver_df: pd.DataFrame
    cup_df: pd.DataFrame
    latest_silver_date: date | None = None
    latest_causal_states: dict[str, object] | None = None
    cup_index: object | None = None
    ensemble: LogLossEnsembleModel | None = None
    trained_at: str | None = None
    last_match_date: str | None = None


_STATE: _AppState | None = None


def _load_runtime_state() -> _AppState:
    settings = load_settings()
    setup_logging(settings.log_level)

    resolver = TeamResolver(settings.paths.team_mapping_path)
    feature_store = PointInTimeFeatureStore(config=settings.features)
    live_service = LiveFixturesService(settings=settings, resolver=resolver)

    silver_df = pd.DataFrame()
    cup_df = pd.DataFrame()
    if settings.paths.duckdb_path.exists():
        db = DuckDBManager(settings.paths.duckdb_path)
        silver_df = db.read_silver_matches(league=settings.ingestion.league_code)
        cup_df = db.read_cup_matches()

    ensemble: LogLossEnsembleModel | None = None
    trained_at: str | None = None
    last_match_date: str | None = None

    bundle_path = settings.paths.artifacts_dir / "model_bundle.joblib"
    if bundle_path.exists():
        payload = joblib.load(bundle_path)
        ensemble = payload["ensemble"]
        trained_at = payload.get("trained_at")
        last_match_date = payload.get("last_match_date")
        logger.info("Loaded trained model bundle from %s", bundle_path)
    else:
        logger.warning("Model bundle not found at %s; run scripts/run_training.py.", bundle_path)

    latest_silver_date: date | None = None
    latest_states = None
    if not silver_df.empty:
        latest_silver_date = pd.to_datetime(silver_df["match_date"]).dt.date.max()
        # Precompute causal states after the last historical match for fast live inference
        from datetime import timedelta

        latest_states = feature_store.compute_causal_states(
            silver_df, as_of_date=latest_silver_date + timedelta(days=1)
        )
    cup_index = feature_store.build_cup_index(cup_df)

    return _AppState(
        settings=settings,
        resolver=resolver,
        feature_store=feature_store,
        live_service=live_service,
        silver_df=silver_df,
        cup_df=cup_df,
        latest_silver_date=latest_silver_date,
        latest_causal_states=latest_states,
        cup_index=cup_index,
        ensemble=ensemble,
        trained_at=trained_at,
        last_match_date=last_match_date,
    )


def _get_state() -> _AppState:
    global _STATE
    if _STATE is None:
        _STATE = _load_runtime_state()
    return _STATE


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _STATE
    _STATE = _load_runtime_state()
    yield


app = FastAPI(
    title="Football Quant Predictor API",
    version="0.2.0",
    description=(
        "Quantitative Serie A & Champions League probability calibration, xG & European fatigue "
        "modeling, squad availability adjustment, and multi-bookmaker line shopping API."
    ),
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    """Input schema for single-match prediction, squad absences, and line shopping."""

    home_team: str = Field(..., min_length=1, examples=["Inter"])
    away_team: str = Field(..., min_length=1, examples=["AC Milan"])
    match_date: date | None = Field(
        default=None,
        description="Target match date (defaults to today; strictly uses matches < match_date).",
    )
    odds_home: float | None = Field(default=None, gt=1.0, examples=[1.95])
    odds_draw: float | None = Field(default=None, gt=1.0, examples=[3.60])
    odds_away: float | None = Field(default=None, gt=1.0, examples=[4.10])
    sharp_odds_home: float | None = Field(default=None, gt=1.0)
    sharp_odds_draw: float | None = Field(default=None, gt=1.0)
    sharp_odds_away: float | None = Field(default=None, gt=1.0)
    soft_bookmakers: dict[str, dict[str, float]] = Field(default_factory=dict)
    odds_over_25: float | None = Field(default=None, gt=1.0)
    odds_under_25: float | None = Field(default=None, gt=1.0)
    odds_btts_yes: float | None = Field(default=None, gt=1.0)
    odds_btts_no: float | None = Field(default=None, gt=1.0)
    home_absences: list[PlayerAbsence] = Field(default_factory=list)
    away_absences: list[PlayerAbsence] = Field(default_factory=list)
    bankroll: float | None = Field(default=None, gt=0.0, examples=[1000.0])
    market_shrinkage_model_weight: float | None = Field(default=None, ge=0.0, le=1.0)
    devig_method: Literal["multiplicative", "power"] | None = None
    max_goals: int = Field(default=8, ge=4, le=12)

    @model_validator(mode="after")
    def _validate_odds_groups(self) -> PredictRequest:
        odds = [self.odds_home, self.odds_draw, self.odds_away]
        if any(o is not None for o in odds) and not all(o is not None for o in odds):
            raise ValueError("Provide all three odds (odds_home, odds_draw, odds_away) or none.")
        sharp = [self.sharp_odds_home, self.sharp_odds_draw, self.sharp_odds_away]
        if any(o is not None for o in sharp) and not all(o is not None for o in sharp):
            raise ValueError(
                "Provide all three sharp odds (sharp_odds_home, sharp_odds_draw, sharp_odds_away)."
            )
        if (self.odds_over_25 is None) != (self.odds_under_25 is None):
            raise ValueError("Provide both odds_over_25 and odds_under_25 together.")
        if (self.odds_btts_yes is None) != (self.odds_btts_no is None):
            raise ValueError("Provide both odds_btts_yes and odds_btts_no together.")
        return self


class PredictResponse(BaseModel):
    """Output schema for /predict."""

    home_team: str
    away_team: str
    home_team_id: str
    away_team_id: str
    as_of_date: date
    markets: MarketProbabilities
    fair_odds: dict[str, float]
    model_components: dict[str, object]
    schedule_context: dict[str, float]
    availability: dict[str, TeamAvailabilityReport]
    score_matrix: list[list[float]]
    market_overround_pct: float | None = None
    market_fair_probs: dict[str, float] | None = None
    betting_signals: list[ValueBetSignal] = Field(default_factory=list)
    best_value_bet: ValueBetSignal | None = None
    line_shopping_signals: list[LineShoppingSignal] = Field(default_factory=list)
    totals_signals: list[ValueBetSignal] = Field(default_factory=list)
    btts_signals: list[ValueBetSignal] = Field(default_factory=list)


class ValueBetsBatchRequest(BaseModel):
    """Batch fixture request for /value-bets."""

    fixtures: list[PredictRequest] = Field(..., min_length=1)


class ValueBetMatchItem(BaseModel):
    """Qualified value bet attached to a fixture."""

    home_team: str
    away_team: str
    as_of_date: date
    signal: ValueBetSignal


class LineShopRequest(BaseModel):
    """Input schema for dedicated multi-bookmaker /line-shop screening."""

    home_team: str = Field(..., min_length=1)
    away_team: str = Field(..., min_length=1)
    match_date: date | None = None
    sharp_odds: dict[Literal["H", "D", "A"], float]
    bookmakers: dict[str, dict[str, float]] = Field(..., min_length=1)
    home_absences: list[PlayerAbsence] = Field(default_factory=list)
    away_absences: list[PlayerAbsence] = Field(default_factory=list)
    bankroll: float | None = Field(default=None, gt=0.0)
    model_weight: float | None = Field(default=None, ge=0.0, le=1.0)


def _predict_single(req: PredictRequest, state: _AppState) -> PredictResponse:
    if state.ensemble is None:
        raise HTTPException(
            status_code=503,
            detail="Model bundle not loaded. Run scripts/run_training.py first.",
        )

    home_res = state.resolver.resolve(req.home_team)
    away_res = state.resolver.resolve(req.away_team)
    if home_res.team_id == away_res.team_id:
        raise HTTPException(status_code=400, detail="home_team and away_team must be different.")

    as_of = req.match_date or date.today()
    if state.silver_df.empty:
        raise HTTPException(
            status_code=503,
            detail="Silver match history not loaded. Run scripts/run_ingestion.py first.",
        )

    use_cached_states = (
        state.latest_silver_date is not None
        and state.latest_causal_states is not None
        and as_of > state.latest_silver_date
    )
    feats_row = state.feature_store.build_inference_row(
        silver_df=state.silver_df,
        home_team_id=home_res.team_id,
        away_team_id=away_res.team_id,
        as_of_date=as_of,
        cup_matches_df=state.cup_df,
        precomputed_states=state.latest_causal_states if use_cached_states else None,  # type: ignore[arg-type]
        cup_index=state.cup_index,  # type: ignore[arg-type]
    )

    home_avail = build_availability_report(
        team_id=home_res.team_id,
        team_name=home_res.canonical_name,
        absences=req.home_absences,
        source="manual" if req.home_absences else "none",
    )
    away_avail = build_availability_report(
        team_id=away_res.team_id,
        team_name=away_res.canonical_name,
        absences=req.away_absences,
        source="manual" if req.away_absences else "none",
    )

    bundle = state.ensemble.predict_match_full(
        home_team_id=home_res.team_id,
        away_team_id=away_res.team_id,
        features_row=feats_row,
        max_goals=req.max_goals,
        home_att_penalty=home_avail.attack_log_penalty,
        home_def_penalty=home_avail.defense_log_penalty,
        away_att_penalty=away_avail.attack_log_penalty,
        away_def_penalty=away_avail.defense_log_penalty,
    )

    markets: MarketProbabilities = bundle["markets"]  # type: ignore[assignment]
    score_matrix = bundle["score_matrix"]
    p_ens = bundle["p_ensemble"]
    p_dc = bundle["p_dixon_coles"]
    p_gbm = bundle["p_gbm"]

    fair_odds = {
        "H": round(1.0 / max(markets.p_home, 1e-6), 4),
        "D": round(1.0 / max(markets.p_draw, 1e-6), 4),
        "A": round(1.0 / max(markets.p_away, 1e-6), 4),
    }

    schedule_context = {
        "true_rest_days_home": float(feats_row["true_rest_days_home"].iloc[0]),
        "true_rest_days_away": float(feats_row["true_rest_days_away"].iloc[0]),
        "played_midweek_europe_home": float(feats_row["played_midweek_europe_home"].iloc[0]),
        "played_midweek_europe_away": float(feats_row["played_midweek_europe_away"].iloc[0]),
        "matches_last_14d_home": float(feats_row["matches_last_14d_home"].iloc[0]),
        "matches_last_14d_away": float(feats_row["matches_last_14d_away"].iloc[0]),
        "upcoming_europe_4d_home": float(feats_row["upcoming_europe_4d_home"].iloc[0]),
        "upcoming_europe_4d_away": float(feats_row["upcoming_europe_4d_away"].iloc[0]),
    }

    bet_cfg = state.settings.betting.model_copy(
        update={"devig_method": req.devig_method or state.settings.betting.devig_method}
    )
    bankroll = req.bankroll or bet_cfg.initial_bankroll

    betting_signals: list[ValueBetSignal] = []
    best_bet: ValueBetSignal | None = None
    overround_pct: float | None = None
    market_fair_probs: dict[str, float] | None = None
    line_shop_signals: list[LineShoppingSignal] = []

    if req.odds_home is not None and req.odds_draw is not None and req.odds_away is not None:
        odds_triplet = [req.odds_home, req.odds_draw, req.odds_away]
        betting_signals = evaluate_match_bets(
            model_probs=[markets.p_home, markets.p_draw, markets.p_away],
            bookmaker_odds=odds_triplet,
            bankroll=bankroll,
            config=bet_cfg,
        )
        best_bet = select_best_value_bet(betting_signals)
        overround_pct = round(overround(odds_triplet) * 100.0, 3)
        fair_mkt = devig_odds(odds_triplet, method=bet_cfg.devig_method)
        market_fair_probs = {
            "H": round(float(fair_mkt[0]), 5),
            "D": round(float(fair_mkt[1]), 5),
            "A": round(float(fair_mkt[2]), 5),
        }

    # Market-Anchored Bayesian Line Shopping whenever sharp odds or soft bookmakers are supplied
    sharp_triplet: list[float] | None = None
    if (
        req.sharp_odds_home is not None
        and req.sharp_odds_draw is not None
        and req.sharp_odds_away is not None
    ):
        sharp_triplet = [req.sharp_odds_home, req.sharp_odds_draw, req.sharp_odds_away]
    elif req.soft_bookmakers and req.odds_home is not None:
        sharp_triplet = [req.odds_home, req.odds_draw or 3.5, req.odds_away or 3.5]

    if sharp_triplet is not None:
        books_map = dict(req.soft_bookmakers)
        if not books_map and req.odds_home is not None:
            books_map["Bookmaker"] = {
                "H": req.odds_home,
                "D": float(req.odds_draw or 3.5),
                "A": float(req.odds_away or 3.5),
            }
        w_shrink = (
            req.market_shrinkage_model_weight
            if req.market_shrinkage_model_weight is not None
            else state.ensemble.market_shrinkage_w_
        )
        line_shop_signals = evaluate_line_shopping(
            model_probs=[markets.p_home, markets.p_draw, markets.p_away],
            sharp_odds=sharp_triplet,
            bookmakers=books_map,
            bankroll=bankroll,
            config=bet_cfg,
            model_weight=w_shrink,
        )

    totals_signals: list[ValueBetSignal] = []
    if (
        req.odds_over_25 is not None
        and req.odds_under_25 is not None
        and markets.p_over_25 is not None
        and markets.p_under_25 is not None
    ):
        totals_signals = evaluate_two_way_market(
            p_yes=markets.p_over_25,
            p_no=markets.p_under_25,
            odd_yes=req.odds_over_25,
            odd_no=req.odds_under_25,
            bankroll=bankroll,
            config=bet_cfg,
            labels=("Over 2.5", "Under 2.5"),
        )

    btts_signals: list[ValueBetSignal] = []
    if (
        req.odds_btts_yes is not None
        and req.odds_btts_no is not None
        and markets.p_btts_yes is not None
        and markets.p_btts_no is not None
    ):
        btts_signals = evaluate_two_way_market(
            p_yes=markets.p_btts_yes,
            p_no=markets.p_btts_no,
            odd_yes=req.odds_btts_yes,
            odd_no=req.odds_btts_no,
            bankroll=bankroll,
            config=bet_cfg,
            labels=("BTTS Yes", "BTTS No"),
        )

    return PredictResponse(
        home_team=home_res.canonical_name,
        away_team=away_res.canonical_name,
        home_team_id=home_res.team_id,
        away_team_id=away_res.team_id,
        as_of_date=as_of,
        markets=markets,
        fair_odds=fair_odds,
        model_components={
            "weight_dc": round(float(bundle["weight_dc"]), 4),
            "market_shrinkage_w": round(float(state.ensemble.market_shrinkage_w_), 4),
            "availability_adjusted": bool(bundle["availability_adjusted"]),
            "ensemble": [round(float(x), 5) for x in p_ens],
            "dixon_coles": [round(float(x), 5) for x in p_dc],
            "gbm": [round(float(x), 5) for x in p_gbm],
        },
        schedule_context=schedule_context,
        availability={"home": home_avail, "away": away_avail},
        score_matrix=[[round(float(v), 6) for v in row] for row in score_matrix],
        market_overround_pct=overround_pct,
        market_fair_probs=market_fair_probs,
        betting_signals=betting_signals,
        best_value_bet=best_bet,
        line_shopping_signals=line_shop_signals,
        totals_signals=totals_signals,
        btts_signals=btts_signals,
    )


@app.get("/health")
def health() -> dict[str, object]:
    """Liveness, model readiness, and external integration status."""
    state = _get_state()
    return {
        "status": "ok",
        "model_loaded": state.ensemble is not None,
        "n_silver_matches": int(len(state.silver_df)),
        "n_cup_matches": int(len(state.cup_df)),
        "trained_at": state.trained_at,
        "last_match_date": state.last_match_date,
        "integrations": {
            "the_odds_api_key_configured": state.live_service.odds_client.has_api_key,
            "api_football_key_configured": (
                state.live_service.availability_client.has_api_football_key
            ),
            "espn_live_fallback": True,
        },
    }


@app.get("/teams")
def list_teams() -> dict[str, object]:
    """Return available teams and current Dixon-Coles attack/defense ratings."""
    state = _get_state()
    if state.ensemble is None:
        raise HTTPException(status_code=503, detail="Model bundle not loaded.")
    ratings = state.ensemble.dc_model.get_team_ratings()
    return {
        "n_teams": int(len(ratings)),
        "home_advantage": round(state.ensemble.dc_model.home_adv_, 4),
        "rho": round(state.ensemble.dc_model.rho_, 4),
        "teams": ratings.to_dict(orient="records"),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    """Predict calibrated probabilities, score matrix, availability impact, and Value Bets."""
    state = _get_state()
    return _predict_single(req, state)


@app.post("/line-shop")
def line_shop(req: LineShopRequest) -> dict[str, object]:
    """Screen multiple soft bookmakers against market-anchored Bayesian fair odds."""
    state = _get_state()
    pred_req = PredictRequest(
        home_team=req.home_team,
        away_team=req.away_team,
        match_date=req.match_date,
        sharp_odds_home=req.sharp_odds["H"],
        sharp_odds_draw=req.sharp_odds["D"],
        sharp_odds_away=req.sharp_odds["A"],
        soft_bookmakers=req.bookmakers,
        home_absences=req.home_absences,
        away_absences=req.away_absences,
        bankroll=req.bankroll,
        market_shrinkage_model_weight=req.model_weight,
    )
    resp = _predict_single(pred_req, state)
    return {
        "home_team": resp.home_team,
        "away_team": resp.away_team,
        "as_of_date": resp.as_of_date,
        "schedule_context": resp.schedule_context,
        "signals": resp.line_shopping_signals,
    }


@app.get("/fixtures/upcoming")
def upcoming_fixtures(
    league: Literal["I1", "CL"] = Query(default="I1"),
    days_ahead: int = Query(default=10, ge=1, le=21),
    include_availability: bool = Query(default=False),
    bankroll: float = Query(default=1000.0, gt=0.0),
) -> dict[str, object]:
    """Fetch upcoming Serie A / Champions League fixtures and score them automatically."""
    state = _get_state()
    if state.ensemble is None:
        raise HTTPException(status_code=503, detail="Model bundle not loaded.")

    raw_fixtures = state.live_service.get_upcoming_fixtures(
        league=league,
        days_ahead=days_ahead,
        include_availability=include_availability,
    )
    scored: list[dict[str, object]] = []
    for fx in raw_fixtures:
        sharp = fx.get("sharp_odds")
        bms = fx.get("bookmakers") or {}
        totals = fx.get("totals_odds") or {}
        h_abs = [
            PlayerAbsence(**p)
            for p in (fx.get("home_availability") or {}).get("absences", [])
        ]
        a_abs = [
            PlayerAbsence(**p)
            for p in (fx.get("away_availability") or {}).get("absences", [])
        ]
        pred_req = PredictRequest(
            home_team=str(fx["home_team"]),
            away_team=str(fx["away_team"]),
            match_date=fx["match_date"],  # type: ignore[arg-type]
            odds_home=sharp["H"] if isinstance(sharp, dict) else None,
            odds_draw=sharp["D"] if isinstance(sharp, dict) else None,
            odds_away=sharp["A"] if isinstance(sharp, dict) else None,
            sharp_odds_home=sharp["H"] if isinstance(sharp, dict) else None,
            sharp_odds_draw=sharp["D"] if isinstance(sharp, dict) else None,
            sharp_odds_away=sharp["A"] if isinstance(sharp, dict) else None,
            soft_bookmakers=bms if isinstance(bms, dict) else {},
            odds_over_25=totals.get("over_25") if isinstance(totals, dict) else None,
            odds_under_25=totals.get("under_25") if isinstance(totals, dict) else None,
            home_absences=h_abs,
            away_absences=a_abs,
            bankroll=bankroll,
        )
        pred = _predict_single(pred_req, state)
        scored.append(
            {
                "kickoff_utc": fx.get("kickoff_utc"),
                "match_date": str(fx["match_date"]),
                "home_team": pred.home_team,
                "away_team": pred.away_team,
                "odds_source": fx.get("odds_source"),
                "n_bookmakers": len(bms) if isinstance(bms, dict) else 0,
                "markets": pred.markets.model_dump(),
                "fair_odds": pred.fair_odds,
                "schedule_context": pred.schedule_context,
                "line_shopping_signals": [s.model_dump() for s in pred.line_shopping_signals],
                "totals_signals": [s.model_dump() for s in pred.totals_signals],
            }
        )

    return {"league": league, "n_fixtures": len(scored), "fixtures": scored}


@app.post("/value-bets")
def value_bets(req: ValueBetsBatchRequest) -> dict[str, object]:
    """Screen a slate of fixtures with bookmaker odds and return ranked positive-EV bets."""
    state = _get_state()
    found: list[ValueBetMatchItem] = []
    for fixture in req.fixtures:
        pred = _predict_single(fixture, state)
        for sig in pred.betting_signals:
            if sig.is_value_bet and sig.stake_fraction > 0.0:
                found.append(
                    ValueBetMatchItem(
                        home_team=pred.home_team,
                        away_team=pred.away_team,
                        as_of_date=pred.as_of_date,
                        signal=sig,
                    )
                )
    found.sort(key=lambda item: item.signal.expected_value, reverse=True)
    return {"n_fixtures": len(req.fixtures), "n_value_bets": len(found), "value_bets": found}


@app.get("/backtest/summary")
def backtest_summary() -> dict[str, object]:
    """Return the persisted Walk-Forward Backtest report."""
    state = _get_state()
    report_path = state.settings.paths.artifacts_dir / "backtest_report.json"
    if not report_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Backtest report not found. Run scripts/run_backtest.py first.",
        )
    return json.loads(report_path.read_text(encoding="utf-8"))


@app.get("/metrics")
def metrics() -> dict[str, object]:
    """Return calibration, line shopping, and training metrics summary."""
    state = _get_state()
    artifacts = state.settings.paths.artifacts_dir
    out: dict[str, object] = {}

    train_path = artifacts / "training_summary.json"
    if train_path.exists():
        out["training"] = json.loads(train_path.read_text(encoding="utf-8"))

    bt_path = artifacts / "backtest_report.json"
    if bt_path.exists():
        report = json.loads(bt_path.read_text(encoding="utf-8"))
        out["backtest"] = {
            "test_seasons": report.get("test_seasons"),
            "n_matches": report.get("n_matches"),
            "calibration_metrics": report.get("calibration_metrics"),
            "betting_metrics": report.get("betting_metrics"),
            "line_shopping_metrics": report.get("line_shopping_metrics"),
        }
    if not out:
        raise HTTPException(status_code=404, detail="No training or backtest metrics found.")
    return out
