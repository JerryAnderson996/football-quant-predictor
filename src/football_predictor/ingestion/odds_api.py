"""Multi-bookmaker live odds client (The Odds API v4) + unified live fixtures service."""

from __future__ import annotations

import json
import logging
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pandas as pd

from football_predictor.config import AppSettings, OddsAPIConfig
from football_predictor.ingestion.availability import AvailabilityClient
from football_predictor.ingestion.entity_resolution import TeamResolver
from football_predictor.ingestion.european_schedule import EuropeanScheduleClient

logger = logging.getLogger(__name__)


class TheOddsAPIClient:
    """Fetches multi-bookmaker live 1X2 & Over/Under 2.5 odds from The Odds API v4."""

    def __init__(self, config: OddsAPIConfig, resolver: TeamResolver) -> None:
        self.config = config
        self.resolver = resolver
        self.cache_dir = Path(config.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def has_api_key(self) -> bool:
        return bool(self.config.api_key)

    def fetch_live_odds(self, league: str = "I1") -> list[dict[str, object]]:
        """Fetch live multi-bookmaker odds with TTL disk caching to conserve quota."""
        if not self.config.api_key:
            return []

        sport_key = (
            self.config.cl_sport_key if league.upper() == "CL" else self.config.sport_key
        )
        cache_path = self.cache_dir / f"odds_{sport_key}.json"
        payload: list[dict] | None = None

        if cache_path.exists():
            age_sec = datetime.now(UTC).timestamp() - cache_path.stat().st_mtime
            if age_sec < self.config.cache_ttl_minutes * 60:
                try:
                    payload = json.loads(cache_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    payload = None

        if payload is None:
            url = f"{self.config.base_url.rstrip('/')}/sports/{sport_key}/odds"
            params = {
                "apiKey": self.config.api_key,
                "regions": self.config.regions,
                "markets": self.config.markets,
                "oddsFormat": "decimal",
            }
            try:
                with httpx.Client(timeout=self.config.timeout_seconds) as client:
                    resp = client.get(url, params=params)
                    if resp.status_code in {401, 403, 429}:
                        logger.warning("The Odds API status %d", resp.status_code)
                        return []
                    resp.raise_for_status()
                    payload = resp.json()
                    cache_path.write_text(json.dumps(payload), encoding="utf-8")
            except (httpx.HTTPError, httpx.TimeoutException, ValueError) as exc:
                logger.warning("The Odds API request failed: %s", exc)
                return []

        if not isinstance(payload, list):
            return []

        fixtures: list[dict[str, object]] = []
        sharp_key = self.config.sharp_bookmaker.lower()

        for ev in payload:
            raw_home = str(ev.get("home_team", "")).strip()
            raw_away = str(ev.get("away_team", "")).strip()
            if not raw_home or not raw_away:
                continue

            h_res = self.resolver.resolve(raw_home)
            a_res = self.resolver.resolve(raw_away)
            commence = str(ev.get("commence_time", ""))
            m_date = pd.to_datetime(commence, utc=True).date() if commence else date.today()

            bookmakers_h2h: dict[str, dict[str, float]] = {}
            totals_by_book: dict[str, dict[str, float]] = {}
            sharp_odds: dict[str, float] | None = None

            for bm in ev.get("bookmakers", []):
                bm_key = str(bm.get("key", "")).lower()
                bm_title = str(bm.get("title", bm_key))
                for mkt in bm.get("markets", []):
                    mkt_key = str(mkt.get("key", ""))
                    if mkt_key == "h2h":
                        parsed: dict[str, float] = {}
                        for out in mkt.get("outcomes", []):
                            name = str(out.get("name", ""))
                            price = float(out.get("price", 0.0))
                            if price <= 1.0:
                                continue
                            if name.lower() == "draw":
                                parsed["D"] = price
                            elif self.resolver.resolve_id(name) == h_res.team_id:
                                parsed["H"] = price
                            elif self.resolver.resolve_id(name) == a_res.team_id:
                                parsed["A"] = price
                        if set(parsed.keys()) == {"H", "D", "A"}:
                            bookmakers_h2h[bm_title] = parsed
                            if bm_key == sharp_key:
                                sharp_odds = parsed

                    elif mkt_key == "totals":
                        ov = un = None
                        for out in mkt.get("outcomes", []):
                            if out.get("point") != 2.5:
                                continue
                            price = float(out.get("price", 0.0))
                            if price <= 1.0:
                                continue
                            if str(out.get("name", "")).lower() == "over":
                                ov = price
                            elif str(out.get("name", "")).lower() == "under":
                                un = price
                        if ov and un:
                            totals_by_book[bm_title] = {"over_25": ov, "under_25": un}

            # Consensus sharp fallback if Pinnacle is not in response
            if sharp_odds is None and bookmakers_h2h:
                h_med = float(pd.Series([b["H"] for b in bookmakers_h2h.values()]).median())
                d_med = float(pd.Series([b["D"] for b in bookmakers_h2h.values()]).median())
                a_med = float(pd.Series([b["A"] for b in bookmakers_h2h.values()]).median())
                sharp_odds = {"H": round(h_med, 4), "D": round(d_med, 4), "A": round(a_med, 4)}

            best_totals: dict[str, float] = {}
            if totals_by_book:
                best_totals = {
                    "over_25": max(v["over_25"] for v in totals_by_book.values()),
                    "under_25": max(v["under_25"] for v in totals_by_book.values()),
                }

            fixtures.append(
                {
                    "event_id": str(ev.get("id", "")),
                    "kickoff_utc": commence,
                    "match_date": m_date,
                    "home_team_id": h_res.team_id,
                    "away_team_id": a_res.team_id,
                    "home_team": h_res.canonical_name,
                    "away_team": a_res.canonical_name,
                    "sharp_odds": sharp_odds,
                    "bookmakers": bookmakers_h2h,
                    "totals_odds": best_totals,
                    "odds_source": "the_odds_api",
                }
            )

        fixtures.sort(key=lambda f: (f["match_date"], str(f["kickoff_utc"])))
        return fixtures


class LiveFixturesService:
    """Combines The Odds API, ESPN live schedule/odds, and API-Football availability."""

    def __init__(self, settings: AppSettings, resolver: TeamResolver | None = None) -> None:
        self.settings = settings
        self.resolver = resolver or TeamResolver(settings.paths.team_mapping_path)
        self.odds_client = TheOddsAPIClient(settings.ingestion.odds_api, self.resolver)
        self.espn_client = EuropeanScheduleClient(
            settings.ingestion.european_schedule, self.resolver
        )
        self.availability_client = AvailabilityClient(
            settings.ingestion.availability, self.resolver
        )

    def get_upcoming_fixtures(
        self,
        league: str = "I1",
        days_ahead: int = 10,
        include_availability: bool = False,
    ) -> list[dict[str, object]]:
        """Return upcoming fixtures enriched with multi-bookmaker odds and optional availability."""
        odds_fixtures = self.odds_client.fetch_live_odds(league=league)
        espn_slug = "uefa.champions" if league.upper() == "CL" else "ita.1"
        espn_fixtures = self.espn_client.fetch_upcoming_league_fixtures(
            espn_league=espn_slug, days_ahead=days_ahead
        )

        # Merge ESPN fixtures with The Odds API (preferring The Odds API multi-bookmaker lines)
        merged: dict[tuple[str, str], dict[str, object]] = {}
        for f in espn_fixtures:
            key = (str(f["home_team_id"]), str(f["away_team_id"]))
            bms: dict[str, dict[str, float]] = dict(f.get("bookmakers", {}))  # type: ignore[arg-type]
            sharp = next(iter(bms.values()), None)
            merged[key] = {
                **f,
                "espn_event_id": f.get("event_id"),
                "sharp_odds": sharp,
                "bookmakers": bms,
            }

        for f in odds_fixtures:
            key = (str(f["home_team_id"]), str(f["away_team_id"]))
            if key in merged:
                existing_bms: dict[str, dict[str, float]] = dict(merged[key].get("bookmakers", {}))  # type: ignore[arg-type]
                existing_bms.update(f.get("bookmakers", {}))  # type: ignore[arg-type]
                merged[key].update(
                    {
                        "sharp_odds": f.get("sharp_odds") or merged[key].get("sharp_odds"),
                        "bookmakers": existing_bms,
                        "totals_odds": f.get("totals_odds") or merged[key].get("totals_odds"),
                        "odds_source": "the_odds_api+espn",
                    }
                )
            else:
                merged[key] = {**f, "espn_event_id": None}

        result = sorted(
            merged.values(),
            key=lambda item: (item["match_date"], str(item.get("kickoff_utc", ""))),
        )

        if include_availability:
            for item in result:
                h_rep, a_rep = self.availability_client.get_match_availability(
                    home_team_id=str(item["home_team_id"]),
                    away_team_id=str(item["away_team_id"]),
                    home_name=str(item["home_team"]),
                    away_name=str(item["away_team"]),
                    match_date=item["match_date"],  # type: ignore[arg-type]
                    espn_event_id=(
                        str(item["espn_event_id"]) if item.get("espn_event_id") else None
                    ),
                    espn_league=espn_slug,
                )
                item["home_availability"] = h_rep.model_dump()
                item["away_availability"] = a_rep.model_dump()

        return result
