"""Bayesian market-prior shrinkage, multi-bookmaker line shopping, and 2-way market EV."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss

from football_predictor.betting.devig import devig_odds
from football_predictor.betting.strategy import (
    ValueBetSignal,
    expected_value,
    fractional_kelly_stake,
    kelly_full_fraction,
)
from football_predictor.config import BettingConfig
from football_predictor.models.base import OUTCOME_LABELS, normalize_probabilities


class LineShoppingSignal(BaseModel):
    """Best-available soft bookmaker opportunity against market-anchored fair probabilities."""

    outcome: str
    best_bookmaker: str
    best_odds: float
    sharp_odds: float
    sharp_fair_prob: float
    model_raw_prob: float
    anchored_fair_prob: float
    anchored_fair_odds: float
    expected_value: float
    edge: float
    kelly_full_fraction: float
    stake_fraction: float
    recommended_stake: float
    is_value_bet: bool


def bayesian_market_shrinkage(
    model_probs: Sequence[float] | np.ndarray,
    sharp_market_probs: Sequence[float] | np.ndarray,
    model_weight: float = 0.20,
) -> np.ndarray:
    """Combine model and sharp-market probabilities via log-linear (geometric) opinion pool.

    p_anchored_i proportional to (p_sharp_i ** (1 - w)) * (p_model_i ** w)

    Works for both 1D (3,) and 2D (N, 3) arrays.
    """
    w = float(np.clip(model_weight, 0.0, 1.0))
    p_m = np.clip(np.asarray(model_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    p_s = np.clip(np.asarray(sharp_market_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)

    log_pool = (1.0 - w) * np.log(p_s) + w * np.log(p_m)
    # Shift by row-max for numerical stability before exponentiating
    if log_pool.ndim == 1:
        shifted = log_pool - float(np.max(log_pool))
        unnorm = np.exp(shifted)
        return unnorm / float(np.sum(unnorm))

    shifted = log_pool - np.max(log_pool, axis=1, keepdims=True)
    unnorm = np.exp(shifted)
    return normalize_probabilities(unnorm)


def optimize_shrinkage_weight(
    y_true: np.ndarray,
    p_model: np.ndarray,
    p_sharp: np.ndarray,
) -> tuple[float, float]:
    """Find chronological Log-Loss optimal model weight w in [0, 1] for Bayesian shrinkage."""
    y = np.asarray(y_true, dtype=np.int64)
    valid = np.all(np.isfinite(p_model), axis=1) & np.all(np.isfinite(p_sharp), axis=1)
    if int(np.sum(valid)) < 30:
        return 0.20, float("nan")

    y_v = y[valid]
    pm_v = p_model[valid]
    ps_v = p_sharp[valid]

    def _obj(w: float) -> float:
        p_anc = bayesian_market_shrinkage(pm_v, ps_v, model_weight=w)
        return float(log_loss(y_v, p_anc, labels=[0, 1, 2]))

    opt = minimize_scalar(_obj, bounds=(0.0, 1.0), method="bounded")
    return float(np.clip(opt.x, 0.0, 1.0)), float(opt.fun)


def evaluate_line_shopping(
    model_probs: Sequence[float],
    sharp_odds: Sequence[float],
    bookmakers: dict[str, dict[str, float]],
    bankroll: float,
    config: BettingConfig | None = None,
    model_weight: float | None = None,
) -> list[LineShoppingSignal]:
    """Anchor model probabilities to devigged sharp odds and shop the best soft bookmaker line.

    Args:
        model_probs: Raw model [P(H), P(D), P(A)].
        sharp_odds: Sharp reference [odd_H, odd_D, odd_A] (e.g., Pinnacle or Betfair Exchange).
        bookmakers: Mapping `{bookmaker_name: {"H": odd, "D": odd, "A": odd}}`.
        bankroll: Active bankroll for Fractional Kelly sizing.
        config: Betting configuration.
        model_weight: Optional override for Bayesian shrinkage weight `w` on the model.
    """
    cfg = config or BettingConfig()
    w = cfg.market_shrinkage_model_weight if model_weight is None else float(model_weight)

    p_model = normalize_probabilities(np.asarray(model_probs, dtype=np.float64))
    sharp_arr = np.asarray(sharp_odds, dtype=np.float64)
    p_sharp = devig_odds(sharp_arr, method=cfg.devig_method)
    p_anchored = bayesian_market_shrinkage(p_model, p_sharp, model_weight=w)

    # Always include the sharp reference as fallback if `bookmakers` is empty
    all_books = dict(bookmakers)
    if not all_books:
        all_books["Sharp Reference"] = {
            "H": float(sharp_arr[0]),
            "D": float(sharp_arr[1]),
            "A": float(sharp_arr[2]),
        }

    signals: list[LineShoppingSignal] = []
    min_ev = cfg.line_shopping_min_ev

    for idx, label in enumerate(OUTCOME_LABELS):
        best_bm = ""
        best_odd = 0.0
        for bm_name, odds_map in all_books.items():
            o = float(odds_map.get(label, 0.0))
            if o > best_odd:
                best_odd = o
                best_bm = bm_name
        if best_odd <= 1.0:
            best_bm = "Sharp Reference"
            best_odd = float(sharp_arr[idx])

        p_anc = float(p_anchored[idx])
        ev = expected_value(p_anc, best_odd)
        f_full = kelly_full_fraction(p_anc, best_odd)
        in_range = cfg.min_odds <= best_odd <= cfg.max_odds
        is_val = (ev > min_ev) and in_range

        if is_val:
            stake_frac, stake_amt = fractional_kelly_stake(
                model_prob=p_anc,
                decimal_odds=best_odd,
                bankroll=bankroll,
                kelly_fraction=cfg.kelly_fraction,
                max_stake_fraction=cfg.max_stake_fraction,
            )
        else:
            stake_frac, stake_amt = 0.0, 0.0

        signals.append(
            LineShoppingSignal(
                outcome=label,
                best_bookmaker=best_bm,
                best_odds=best_odd,
                sharp_odds=float(sharp_arr[idx]),
                sharp_fair_prob=float(p_sharp[idx]),
                model_raw_prob=float(p_model[idx]),
                anchored_fair_prob=p_anc,
                anchored_fair_odds=float(1.0 / max(p_anc, 1e-6)),
                expected_value=ev,
                edge=p_anc - float(p_sharp[idx]),
                kelly_full_fraction=f_full,
                stake_fraction=stake_frac,
                recommended_stake=stake_amt,
                is_value_bet=is_val,
            )
        )
    return signals


def evaluate_two_way_market(
    p_yes: float,
    p_no: float,
    odd_yes: float,
    odd_no: float,
    bankroll: float,
    config: BettingConfig | None = None,
    labels: tuple[str, str] = ("Over 2.5", "Under 2.5"),
) -> list[ValueBetSignal]:
    """Evaluate a 2-way football market (Over/Under 2.5 or BTTS Goal/NoGoal)."""
    cfg = config or BettingConfig()
    probs = np.array([p_yes, p_no], dtype=np.float64)
    probs = probs / float(np.sum(probs))
    odds = [float(odd_yes), float(odd_no)]
    fair_mkt = devig_odds(odds, method=cfg.devig_method)

    signals: list[ValueBetSignal] = []
    for idx, label in enumerate(labels):
        p = float(probs[idx])
        o = odds[idx]
        p_mkt = float(fair_mkt[idx])
        ev = expected_value(p, o)
        f_full = kelly_full_fraction(p, o)
        is_val = (ev > cfg.min_ev_threshold) and (cfg.min_odds <= o <= cfg.max_odds)
        if is_val:
            stake_frac, stake_amt = fractional_kelly_stake(
                model_prob=p,
                decimal_odds=o,
                bankroll=bankroll,
                kelly_fraction=cfg.kelly_fraction,
                max_stake_fraction=cfg.max_stake_fraction,
            )
        else:
            stake_frac, stake_amt = 0.0, 0.0

        signals.append(
            ValueBetSignal(
                outcome=label,
                model_prob=p,
                market_fair_prob=p_mkt,
                bookmaker_odds=o,
                fair_odds=float(1.0 / max(p, 1e-6)),
                expected_value=ev,
                edge=p - p_mkt,
                kelly_full_fraction=f_full,
                stake_fraction=stake_frac,
                recommended_stake=stake_amt,
                is_value_bet=is_val,
            )
        )
    return signals
