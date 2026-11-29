"""Multi-competition European & Coppa Italia schedule client + live Serie A fixtures (ESPN).

Zero-API-key public ESPN JSON client with permanent local disk caching for historical
seasons and clean offline fallback. Tracks UEFA Champions League, Europa League,
Conference League, Coppa Italia, and Supercoppa matches for Italian clubs so the
feature store computes true cross-competition rest days and European turnover risk.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import pandas as pd

from football_predictor.config import EuropeanScheduleConfig
from football_predictor.ingestion.entity_resolution import TeamResolver

logger = logging.getLogger(__name__)

EUROPEAN_LEAGUE_SLUGS: frozenset[str] = frozenset(
    {
        "uefa.champions",
        "uefa.europa",
        "uefa.europa.conf",
        "uefa.super_cup",
        "fifa.cwc",
    }
)
DOMESTIC_CUP_SLUGS: frozenset[str] = frozenset({"ita.coppa_italia", "ita.super_cup"})
TRACKED_CUP_SLUGS: frozenset[str] = EUROPEAN_LEAGUE_SLUGS | DOMESTIC_CUP_SLUGS


def american_to_decimal(odds_str: str | int | float | None) -> float | None:
    """Convert American odds (e.g. '+225', '-110', 'EVEN') to decimal odds."""
    if odds_str is None:
        return None
    raw = str(odds_str).strip().upper()
    if not raw:
        return None
    if raw in {"EVEN", "EV"}:
        return 2.0
    try:
        val = float(raw.replace("+", ""))
    except ValueError:
        return None
    if val >= 100.0:
        return round(1.0 + val / 100.0, 4)
    if val <= -100.0:
        return round(1.0 + 100.0 / abs(val), 4)
    return None


class EuropeanScheduleClient:
    """Fetches real cross-competition schedules and upcoming Serie A fixtures from ESPN."""

    def __init__(self, config: EuropeanScheduleConfig, resolver: TeamResolver) -> None:
        self.config = config
        self.resolver = resolver
        self.cache_dir = Path(config.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._offline_tripped = False

    def _get_json(
        self,
        url: str,
        cache_path: Path | None = None,
        ttl_minutes: int | None = None,
    ) -> dict | None:
        """Fetch JSON with optional disk cache (permanent if ttl_minutes is None)."""
        if cache_path is not None and cache_path.exists():
            if ttl_minutes is None:
                try:
                    return json.loads(cache_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    pass
            else:
                age_sec = datetime.now(UTC).timestamp() - cache_path.stat().st_mtime
                if age_sec < ttl_minutes * 60:
                    try:
                        return json.loads(cache_path.read_text(encoding="utf-8"))
                    except json.JSONDecodeError:
                        pass

        if self._offline_tripped:
            return None

        try:
            with httpx.Client(
                timeout=self.config.timeout_seconds,
                follow_redirects=True,
                headers={"User-Agent": "football-quant-predictor/0.2"},
            ) as client:
                resp = client.get(url)
                if resp.status_code == 429:
                    logger.warning("ESPN API rate-limited; using cached/offline data.")
                    self._offline_tripped = True
                    return None
                resp.raise_for_status()
                payload = resp.json()
        except (httpx.HTTPError, httpx.TimeoutException, ValueError) as exc:
            logger.warning("ESPN API request failed (%s): %s", url, exc)
            return None

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(payload), encoding="utf-8")
        return payload

    def _get_serie_a_espn_teams(self) -> list[tuple[str, str]]:
        """Discover ESPN numeric team IDs for current & recent Serie A clubs."""
        base = self.config.base_url.rstrip("/")
        cache_path = self.cache_dir / "espn_ita1_teams.json"
        payload = self._get_json(f"{base}/ita.1/teams", cache_path=cache_path, ttl_minutes=24 * 60)
        if not payload:
            return []

        results: list[tuple[str, str]] = []
        try:
            teams = payload["sports"][0]["leagues"][0]["teams"]
            for entry in teams:
                t = entry.get("team", {})
                espn_id = str(t.get("id", "")).strip()
                name = str(t.get("displayName", "")).strip()
                if espn_id and name:
                    results.append((espn_id, name))
        except (KeyError, IndexError, TypeError):
            return []
        return results

    def _parse_schedule_events(
        self,
        events: list[dict],
        season_year: int,
    ) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for ev in events:
            slug = str(ev.get("league", {}).get("slug", "")).strip().lower()
            if slug not in TRACKED_CUP_SLUGS:
                continue

            ev_id = str(ev.get("id", "")).strip()
            raw_date = str(ev.get("date", "")).strip()
            if not ev_id or not raw_date:
                continue
            try:
                dt = pd.to_datetime(raw_date, utc=True)
                m_date = dt.date()
            except Exception:
                continue

            comps = ev.get("competitions", [])
            if not comps:
                continue
            competitors = comps[0].get("competitors", [])
            home_name = away_name = ""
            for comp in competitors:
                team_name = str(comp.get("team", {}).get("displayName", "")).strip()
                if comp.get("homeAway") == "home":
                    home_name = team_name
                elif comp.get("homeAway") == "away":
                    away_name = team_name
            if not home_name or not away_name:
                continue

            h_res = self.resolver.resolve(home_name)
            a_res = self.resolver.resolve(away_name)
            status_state = str(
                comps[0].get("status", {}).get("type", {}).get("state", "pre")
            ).lower()

            rows.append(
                {
                    "event_id": f"espn_{ev_id}",
                    "competition": slug,
                    "season": str(season_year),
                    "match_date": m_date,
                    "home_team_id": h_res.team_id,
                    "away_team_id": a_res.team_id,
                    "home_team": h_res.canonical_name,
                    "away_team": a_res.canonical_name,
                    "is_european": slug in EUROPEAN_LEAGUE_SLUGS,
                    "is_domestic_cup": slug in DOMESTIC_CUP_SLUGS,
                    "status": status_state,
                }
            )
        return rows

    def fetch_italian_cup_schedules(self, force: bool = False) -> pd.DataFrame:
        """Download & cache European + Coppa Italia schedules for Serie A clubs."""
        empty_cols = [
            "event_id",
            "competition",
            "season",
            "match_date",
            "home_team_id",
            "away_team_id",
            "home_team",
            "away_team",
            "is_european",
            "is_domestic_cup",
            "status",
        ]
        if not self.config.enabled:
            return pd.DataFrame(columns=empty_cols)

        teams = self._get_serie_a_espn_teams()
        if not teams:
            logger.warning("Could not fetch ESPN Serie A team list; cup schedule empty.")
            return pd.DataFrame(columns=empty_cols)

        base = self.config.base_url.rstrip("/")
        current_season = max(self.config.seasons)
        all_rows: list[dict[str, object]] = []

        for espn_id, _team_name in teams:
            for yr in self.config.seasons:
                is_current = yr == current_season
                ttl = 60 if is_current else None
                cache_played = self.cache_dir / f"team_{espn_id}_{yr}_played.json"
                if force and cache_played.exists():
                    cache_played.unlink(missing_ok=True)
                url_played = f"{base}/all/teams/{espn_id}/schedule?season={yr}"
                payload = self._get_json(url_played, cache_path=cache_played, ttl_minutes=ttl)
                if payload and isinstance(payload.get("events"), list):
                    all_rows.extend(self._parse_schedule_events(payload["events"], yr))

                # For current season, also fetch scheduled upcoming European/Coppa fixtures
                if is_current:
                    cache_up = self.cache_dir / f"team_{espn_id}_{yr}_upcoming.json"
                    if force and cache_up.exists():
                        cache_up.unlink(missing_ok=True)
                    url_up = f"{base}/all/teams/{espn_id}/schedule?season={yr}&fixture=true"
                    up_payload = self._get_json(url_up, cache_path=cache_up, ttl_minutes=60)
                    if up_payload and isinstance(up_payload.get("events"), list):
                        all_rows.extend(self._parse_schedule_events(up_payload["events"], yr))

        if not all_rows:
            return pd.DataFrame(columns=empty_cols)

        df = (
            pd.DataFrame(all_rows)
            .drop_duplicates(subset=["event_id"], keep="last")
            .sort_values(["match_date", "event_id"])
            .reset_index(drop=True)
        )
        logger.info(
            "Loaded %d cross-competition cup/European fixtures (%d European, %d Coppa/Supercoppa)",
            len(df),
            int(df["is_european"].sum()),
            int(df["is_domestic_cup"].sum()),
        )
        return df

    def fetch_upcoming_league_fixtures(
        self,
        espn_league: str = "ita.1",
        days_ahead: int = 10,
    ) -> list[dict[str, object]]:
        """Fetch upcoming fixtures for Serie A ('ita.1') or Champions League ('uefa.champions')."""
        base = self.config.base_url.rstrip("/")
        today = date.today()
        seen_ids: set[str] = set()
        fixtures: list[dict[str, object]] = []

        for offset in range(days_ahead + 1):
            d = today + timedelta(days=offset)
            d_str = d.strftime("%Y%m%d")
            cache_path = self.cache_dir / f"scoreboard_{espn_league}_{d_str}.json"
            url = f"{base}/{espn_league}/scoreboard?dates={d_str}"
            payload = self._get_json(url, cache_path=cache_path, ttl_minutes=15)
            if not payload:
                continue

            for ev in payload.get("events", []):
                ev_id = str(ev.get("id", ""))
                if not ev_id or ev_id in seen_ids:
                    continue
                comps = ev.get("competitions", [])
                if not comps:
                    continue
                comp = comps[0]
                state = str(comp.get("status", {}).get("type", {}).get("state", "pre")).lower()
                if state == "post":
                    continue

                home_name = away_name = ""
                for c_team in comp.get("competitors", []):
                    name = str(c_team.get("team", {}).get("displayName", "")).strip()
                    if c_team.get("homeAway") == "home":
                        home_name = name
                    elif c_team.get("homeAway") == "away":
                        away_name = name
                if not home_name or not away_name:
                    continue

                h_res = self.resolver.resolve(home_name)
                a_res = self.resolver.resolve(away_name)
                kickoff_iso = str(ev.get("date", ""))
                m_date = pd.to_datetime(kickoff_iso, utc=True).date() if kickoff_iso else d

                # Parse live DraftKings/ESPN odds when present
                bookmakers: dict[str, dict[str, float]] = {}
                totals_odds: dict[str, float] = {}
                odds_list = comp.get("odds", [])
                if odds_list:
                    o0 = odds_list[0]
                    provider = str(o0.get("provider", {}).get("name", "DraftKings"))
                    ml = o0.get("moneyline", {})
                    h_dec = american_to_decimal(
                        ml.get("home", {}).get("close", {}).get("odds")
                        or ml.get("home", {}).get("open", {}).get("odds")
                    )
                    d_dec = american_to_decimal(
                        ml.get("draw", {}).get("close", {}).get("odds")
                        or ml.get("draw", {}).get("open", {}).get("odds")
                        or o0.get("drawOdds", {}).get("moneyLine")
                    )
                    a_dec = american_to_decimal(
                        ml.get("away", {}).get("close", {}).get("odds")
                        or ml.get("away", {}).get("open", {}).get("odds")
                    )
                    if h_dec and d_dec and a_dec:
                        bookmakers[provider] = {"H": h_dec, "D": d_dec, "A": a_dec}

                    tot = o0.get("total", {})
                    ov_dec = american_to_decimal(
                        tot.get("over", {}).get("close", {}).get("odds")
                        or tot.get("over", {}).get("open", {}).get("odds")
                    )
                    un_dec = american_to_decimal(
                        tot.get("under", {}).get("close", {}).get("odds")
                        or tot.get("under", {}).get("open", {}).get("odds")
                    )
                    if ov_dec and un_dec:
                        totals_odds = {"over_25": ov_dec, "under_25": un_dec}

                seen_ids.add(ev_id)
                fixtures.append(
                    {
                        "event_id": ev_id,
                        "espn_league": espn_league,
                        "kickoff_utc": kickoff_iso,
                        "match_date": m_date,
                        "home_team_id": h_res.team_id,
                        "away_team_id": a_res.team_id,
                        "home_team": h_res.canonical_name,
                        "away_team": a_res.canonical_name,
                        "bookmakers": bookmakers,
                        "totals_odds": totals_odds,
                        "odds_source": "espn_draftkings" if bookmakers else "none",
                    }
                )

        fixtures.sort(key=lambda f: (f["match_date"], str(f["kickoff_utc"])))
        return fixtures
