"""End-to-end API smoke tests for FastAPI endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from football_predictor.api.main import app


def test_api_endpoints_end_to_end() -> None:
    with TestClient(app) as client:
        # 1. Health check
        resp_health = client.get("/health")
        assert resp_health.status_code == 200
        health = resp_health.json()
        assert health["status"] == "ok"
        assert health["model_loaded"] is True
        assert health["n_silver_matches"] >= 2000

        # 2. Teams & power ratings
        resp_teams = client.get("/teams")
        assert resp_teams.status_code == 200
        teams_data = resp_teams.json()
        assert teams_data["n_teams"] >= 20

        # 3. Single match prediction with absences, sharp/soft line shopping & secondary markets
        resp_pred = client.post(
            "/predict",
            json={
                "home_team": "Inter",
                "away_team": "Milan",
                "odds_home": 2.05,
                "odds_draw": 3.55,
                "odds_away": 4.10,
                "sharp_odds_home": 1.92,
                "sharp_odds_draw": 3.50,
                "sharp_odds_away": 4.25,
                "soft_bookmakers": {
                    "SoftBook": {"H": 2.15, "D": 3.50, "A": 4.10},
                },
                "odds_over_25": 1.90,
                "odds_under_25": 1.95,
                "odds_btts_yes": 1.85,
                "odds_btts_no": 2.00,
                "home_absences": [
                    {
                        "player_name": "Lautaro Martinez",
                        "role": "att",
                        "importance": "star",
                        "status": "out",
                    }
                ],
                "bankroll": 1000.0,
            },
        )
        assert resp_pred.status_code == 200
        pred = resp_pred.json()
        assert pred["home_team"] == "Inter"
        assert pred["away_team"] == "AC Milan"
        assert pred["model_components"]["availability_adjusted"] is True
        assert pred["availability"]["home"]["attack_log_penalty"] > 0.0
        assert "true_rest_days_home" in pred["schedule_context"]
        mk = pred["markets"]
        assert abs(mk["p_home"] + mk["p_draw"] + mk["p_away"] - 1.0) < 1e-5
        assert len(pred["score_matrix"]) == 9
        assert len(mk["top_scorelines"]) == 5
        assert len(pred["betting_signals"]) == 3
        assert len(pred["line_shopping_signals"]) == 3
        assert len(pred["totals_signals"]) == 2
        assert len(pred["btts_signals"]) == 2

        # 3b. Dedicated /line-shop endpoint
        resp_ls = client.post(
            "/line-shop",
            json={
                "home_team": "Inter",
                "away_team": "Hellas Verona",
                "sharp_odds": {"H": 1.40, "D": 4.80, "A": 8.00},
                "bookmakers": {
                    "Bet365": {"H": 1.42, "D": 4.75, "A": 7.50},
                    "SoftA": {"H": 1.55, "D": 4.50, "A": 7.00},
                },
                "bankroll": 1000.0,
            },
        )
        assert resp_ls.status_code == 200
        ls = resp_ls.json()
        assert ls["signals"][0]["best_bookmaker"] == "SoftA"

        # 4. Batch value-bets screener
        resp_vb = client.post(
            "/value-bets",
            json={
                "fixtures": [
                    {
                        "home_team": "Inter",
                        "away_team": "Hellas Verona",
                        "odds_home": 2.50,  # artificially generous odd to trigger value bet
                        "odds_draw": 3.80,
                        "odds_away": 4.50,
                    }
                ]
            },
        )
        assert resp_vb.status_code == 200
        vb = resp_vb.json()
        assert vb["n_fixtures"] == 1
        assert vb["n_value_bets"] >= 1

        # 5. Backtest summary & metrics
        resp_bt = client.get("/backtest/summary")
        assert resp_bt.status_code == 200
        bt = resp_bt.json()
        assert "calibration_metrics" in bt and "betting_metrics" in bt

        resp_metrics = client.get("/metrics")
        assert resp_metrics.status_code == 200
        assert "backtest" in resp_metrics.json()
