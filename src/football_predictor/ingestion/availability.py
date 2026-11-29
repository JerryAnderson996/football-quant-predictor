"""Squad availability, injuries, suspensions, and official lineups adjustment engine.

Supports:
1. API-Football v3 (free tier: 100 req/day via FQP_API_FOOTBALL_KEY) with local caching.
2. ESPN public match summary fallback (rosters/starting XI ~60m before kickoff, zero key).
3. Structured manual absences/injuries overrides in FastAPI & Streamlit.
4. Principled log-space Dixon-Coles intensity adjustments (lambda, mu) & Bayesian shift.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal

import httpx
import numpy as np
from pydantic import BaseModel, Field

from football_predictor.config import AvailabilityConfig
from football_predictor.ingestion.entity_resolution import TeamResolver

logger = logging.getLogger(__name__)


class PlayerAbsence(BaseModel):
    """Single injured, suspended, or rested player entry."""

    player_name: str = Field(..., min_length=1)
    role: Literal["att", "mid", "def", "gk"] = "att"
    importance: Literal["star", "starter", "rotation"] = "starter"
    status: Literal["out", "questionable"] = "out"
    reason: str = "Injury / Suspension"


class TeamAvailabilityReport(BaseModel):
    """Aggregated pre-match availability impact for a single club."""

    team_id: str
    team_name: str
    absences: list[PlayerAbsence] = Field(default_factory=list)
    attack_log_penalty: float = 0.0
    defense_log_penalty: float = 0.0
    lineup_confirmed: bool = False
    formation: str | None = None
    starters: list[str] = Field(default_factory=list)
    source: str = "none"


# Calibrated log-space intensity impact per absent player: (attack_drop, defense_leakage)
# E.g., losing a star striker reduces team log-attack by ~0.11 (~10.5% fewer expected goals).
_ROLE_IMPACT: dict[str, tuple[float, float]] = {
    "att": (0.11, 0.01),
    "mid": (0.06, 0.05),
    "def": (0.015, 0.09),
    "gk": (0.00, 0.10),
}
_IMPORTANCE_MULT: dict[str, float] = {
    "star": 1.00,
    "starter": 0.60,
    "rotation": 0.25,
}
_STATUS_MULT: dict[str, float] = {
    "out": 1.00,
    "questionable": 0.45,
}

# Hard safety caps preventing runaway probabilities when many players are flagged
_MAX_ATTACK_LOG_PENALTY = 0.35
_MAX_DEFENSE_LOG_PENALTY = 0.35


def compute_availability_penalties(
    absences: list[PlayerAbsence],
) -> tuple[float, float]:
    """Convert a list of missing players into bounded (attack_log_penalty, defense_log_penalty).

    Both penalties are >= 0:
    - `attack_log_penalty` is subtracted from the team's own log-expected-goals.
    - `defense_log_penalty` is added to the opponent's log-expected-goals (conceding more).
    Diminishing returns (sub-linear saturation) prevent unrealistic extreme shifts.
    """
    if not absences:
        return 0.0, 0.0

    raw_att = 0.0
    raw_def = 0.0
    for player in absences:
        base_att, base_def = _ROLE_IMPACT[player.role]
        scale = _IMPORTANCE_MULT[player.importance] * _STATUS_MULT[player.status]
        raw_att += base_att * scale
        raw_def += base_def * scale

    # Smooth concave cap: _MAX * tanh(raw / _MAX)
    att_pen = float(_MAX_ATTACK_LOG_PENALTY * np.tanh(raw_att / _MAX_ATTACK_LOG_PENALTY))
    def_pen = float(_MAX_DEFENSE_LOG_PENALTY * np.tanh(raw_def / _MAX_DEFENSE_LOG_PENALTY))
    return round(att_pen, 5), round(def_pen, 5)


def build_availability_report(
    team_id: str,
    team_name: str,
    absences: list[PlayerAbsence],
    source: str = "manual",
    lineup_confirmed: bool = False,
    formation: str | None = None,
    starters: list[str] | None = None,
) -> TeamAvailabilityReport:
    """Create a validated TeamAvailabilityReport with computed log-space penalties."""
    att_pen, def_pen = compute_availability_penalties(absences)
    return TeamAvailabilityReport(
        team_id=team_id,
        team_name=team_name,
        absences=absences,
        attack_log_penalty=att_pen,
        defense_log_penalty=def_pen,
        lineup_confirmed=lineup_confirmed,
        formation=formation,
        starters=starters or [],
        source=source,
    )


def _infer_role_from_text(position: str | None) -> Literal["att", "mid", "def", "gk"]:
    pos = (position or "").lower()
    if any(k in pos for k in ("goal", "gk", "portier")):
        return "gk"
    if any(k in pos for k in ("def", "back", "cb", "lb", "rb")):
        return "def"
    if any(k in pos for k in ("mid", "cm", "dm", "am")):
        return "mid"
    return "att"


class AvailabilityClient:
    """Fetches injuries, suspensions, and official lineups from API-Football v3 + ESPN fallback."""

    def __init__(self, config: AvailabilityConfig, resolver: TeamResolver) -> None:
        self.config = config
        self.resolver = resolver
        self.cache_dir = Path(config.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def has_api_football_key(self) -> bool:
        return bool(self.config.api_football_key)

    def _cached_get(
        self,
        url: str,
        headers: dict[str, str],
        params: dict[str, object],
        cache_name: str,
    ) -> dict | None:
        cache_path = self.cache_dir / f"{cache_name}.json"
        if cache_path.exists():
            age_sec = datetime.now(UTC).timestamp() - cache_path.stat().st_mtime
            if age_sec < self.config.cache_ttl_minutes * 60:
                try:
                    return json.loads(cache_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    pass

        try:
            with httpx.Client(timeout=self.config.timeout_seconds, follow_redirects=True) as client:
                resp = client.get(url, headers=headers, params=params)
                if resp.status_code in {401, 403, 429}:
                    logger.warning("Availability API status %d for %s", resp.status_code, url)
                    return None
                resp.raise_for_status()
                payload = resp.json()
        except (httpx.HTTPError, httpx.TimeoutException, ValueError) as exc:
            logger.warning("Availability API request failed (%s): %s", url, exc)
            return None

        cache_path.write_text(json.dumps(payload), encoding="utf-8")
        return payload

    def _fetch_api_football_match(
        self,
        home_team_id: str,
        away_team_id: str,
        match_date: date,
    ) -> tuple[TeamAvailabilityReport, TeamAvailabilityReport] | None:
        if not self.config.api_football_key:
            return None

        base = self.config.api_football_base_url.rstrip("/")
        headers = {"x-apisports-key": self.config.api_football_key}
        season_yr = match_date.year if match_date.month >= 7 else match_date.year - 1

        # 1. Lookup fixture ID on match_date
        fixtures_json = self._cached_get(
            f"{base}/fixtures",
            headers=headers,
            params={
                "league": self.config.api_football_league_id,
                "season": season_yr,
                "date": match_date.isoformat(),
            },
            cache_name=f"apif_fixtures_{match_date.isoformat()}",
        )
        if not fixtures_json:
            return None

        fixture_id: int | None = None
        home_name = home_team_id
        away_name = away_team_id
        for item in fixtures_json.get("response", []):
            teams = item.get("teams", {})
            h_res = self.resolver.resolve(str(teams.get("home", {}).get("name", "")))
            a_res = self.resolver.resolve(str(teams.get("away", {}).get("name", "")))
            if h_res.team_id == home_team_id and a_res.team_id == away_team_id:
                fixture_id = int(item["fixture"]["id"])
                home_name = h_res.canonical_name
                away_name = a_res.canonical_name
                break

        if fixture_id is None:
            return None

        # 2. Fetch injuries & suspensions for this fixture
        inj_json = self._cached_get(
            f"{base}/injuries",
            headers=headers,
            params={"fixture": fixture_id},
            cache_name=f"apif_injuries_{fixture_id}",
        )
        absences_by_team: dict[str, list[PlayerAbsence]] = {home_team_id: [], away_team_id: []}
        if inj_json:
            for row in inj_json.get("response", []):
                t_name = str(row.get("team", {}).get("name", ""))
                if not t_name:
                    continue
                tid = self.resolver.resolve_id(t_name)
                if tid not in absences_by_team:
                    continue
                player = row.get("player", {})
                p_name = str(player.get("name", "Unknown")).strip()
                reason = str(player.get("reason", "Injury")).strip()
                p_type = str(player.get("type", "Missing Fixture")).lower()
                status: Literal["out", "questionable"] = (
                    "questionable" if "question" in p_type or "doubt" in p_type else "out"
                )
                absences_by_team[tid].append(
                    PlayerAbsence(
                        player_name=p_name,
                        role=_infer_role_from_text(player.get("position")),
                        importance="starter",
                        status=status,
                        reason=reason,
                    )
                )

        # 3. Fetch official lineups (~60 min before kickoff)
        lineup_json = self._cached_get(
            f"{base}/fixtures/lineups",
            headers=headers,
            params={"fixture": fixture_id},
            cache_name=f"apif_lineups_{fixture_id}",
        )
        lineups_by_team: dict[str, tuple[bool, str | None, list[str]]] = {}
        if lineup_json:
            for item in lineup_json.get("response", []):
                t_name = str(item.get("team", {}).get("name", ""))
                if not t_name:
                    continue
                tid = self.resolver.resolve_id(t_name)
                formation = item.get("formation")
                starters = [
                    str(p.get("player", {}).get("name", ""))
                    for p in item.get("startXI", [])
                    if p.get("player", {}).get("name")
                ]
                if starters:
                    lineups_by_team[tid] = (True, str(formation) if formation else None, starters)

        h_lu = lineups_by_team.get(home_team_id, (False, None, []))
        a_lu = lineups_by_team.get(away_team_id, (False, None, []))
        return (
            build_availability_report(
                team_id=home_team_id,
                team_name=home_name,
                absences=absences_by_team[home_team_id],
                source="api_football",
                lineup_confirmed=h_lu[0],
                formation=h_lu[1],
                starters=h_lu[2],
            ),
            build_availability_report(
                team_id=away_team_id,
                team_name=away_name,
                absences=absences_by_team[away_team_id],
                source="api_football",
                lineup_confirmed=a_lu[0],
                formation=a_lu[1],
                starters=a_lu[2],
            ),
        )

    def _fetch_espn_lineups(
        self,
        espn_event_id: str,
        espn_league: str,
        home_team_id: str,
        away_team_id: str,
        home_name: str,
        away_name: str,
    ) -> tuple[TeamAvailabilityReport, TeamAvailabilityReport]:
        """Zero-key fallback reading ESPN match summary rosters/lineups when available."""
        url = (
            f"https://site.api.espn.com/apis/site/v2/sports/soccer/{espn_league}"
            f"/summary?event={espn_event_id}"
        )
        payload = self._cached_get(
            url,
            headers={"User-Agent": "football-quant-predictor/0.2"},
            params={},
            cache_name=f"espn_summary_{espn_event_id}",
        )
        lineups: dict[str, tuple[bool, str | None, list[str]]] = {}
        if payload:
            for roster_block in payload.get("rosters", []):
                t_name = str(roster_block.get("team", {}).get("displayName", ""))
                if not t_name:
                    continue
                tid = self.resolver.resolve_id(t_name)
                formation = roster_block.get("formation")
                starters = [
                    str(entry.get("athlete", {}).get("displayName", ""))
                    for entry in roster_block.get("roster", [])
                    if entry.get("starter") and entry.get("athlete", {}).get("displayName")
                ]
                if starters:
                    lineups[tid] = (True, str(formation) if formation else None, starters)

        h_lu = lineups.get(home_team_id, (False, None, []))
        a_lu = lineups.get(away_team_id, (False, None, []))
        return (
            build_availability_report(
                team_id=home_team_id,
                team_name=home_name,
                absences=[],
                source="espn_summary" if h_lu[0] else "none",
                lineup_confirmed=h_lu[0],
                formation=h_lu[1],
                starters=h_lu[2],
            ),
            build_availability_report(
                team_id=away_team_id,
                team_name=away_name,
                absences=[],
                source="espn_summary" if a_lu[0] else "none",
                lineup_confirmed=a_lu[0],
                formation=a_lu[1],
                starters=a_lu[2],
            ),
        )

    def get_match_availability(
        self,
        home_team_id: str,
        away_team_id: str,
        home_name: str,
        away_name: str,
        match_date: date,
        espn_event_id: str | None = None,
        espn_league: str = "ita.1",
    ) -> tuple[TeamAvailabilityReport, TeamAvailabilityReport]:
        """Fetch live availability from API-Football if keyed, else ESPN summary fallback."""
        api_res = self._fetch_api_football_match(home_team_id, away_team_id, match_date)
        if api_res is not None:
            return api_res
        if espn_event_id:
            return self._fetch_espn_lineups(
                espn_event_id=espn_event_id,
                espn_league=espn_league,
                home_team_id=home_team_id,
                away_team_id=away_team_id,
                home_name=home_name,
                away_name=away_name,
            )
        return (
            build_availability_report(home_team_id, home_name, [], source="none"),
            build_availability_report(away_team_id, away_name, [], source="none"),
        )
