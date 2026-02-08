from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

from sports_types import EventData


@dataclass
class ModelResult:
    win_prob_home: float
    win_prob_away: float
    expected_margin: float
    expected_total: float
    confidence: float
    margin_std: float
    total_std: float


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _logit(p: float) -> float:
    p = max(1e-4, min(1 - 1e-4, p))
    return math.log(p / (1 - p))


def _norm_team(name: str) -> str:
    s = (name or "").lower()
    s = s.replace("&", "and")
    s = s.replace(".", " ")
    s = s.replace("-", " ")
    s = s.replace("'", "")
    for token in ("the", "city", "state", "university", "college"):
        s = s.replace(f" {token} ", " ")
    s = " ".join(s.split())
    return s


def _match_team_key(team: str, keys: List[str]) -> Optional[str]:
    if not keys:
        return None
    target = _norm_team(team)
    normalized = {_norm_team(k): k for k in keys}
    if target in normalized:
        return normalized[target]
    for nk, orig in normalized.items():
        if target in nk or nk in target:
            return orig
    return None


def _safe(v: Optional[float], default: float) -> float:
    return default if v is None else float(v)


def _nba_expected(event: EventData) -> Tuple[float, float, float, float]:
    # Possession-based expected points using ORtg/DRtg and pace.
    home = event.home
    away = event.away
    pace = (_safe(home.pace, 100) + _safe(away.pace, 100)) / 2
    home_off = _safe(home.offense_rating, 112)
    away_off = _safe(away.offense_rating, 112)
    home_def = _safe(home.defense_rating, 112)
    away_def = _safe(away.defense_rating, 112)
    home_pts = ((home_off + away_def) / 2) * (pace / 100.0)
    away_pts = ((away_off + home_def) / 2) * (pace / 100.0)
    return home_pts, away_pts, 11.5, 18.0


def _ncaab_expected(event: EventData) -> Tuple[float, float, float, float]:
    # KenPom-style: AdjO/AdjD per 100 possessions and tempo.
    home = event.home
    away = event.away
    tempo = (_safe(home.pace, 67) + _safe(away.pace, 67)) / 2
    home_off = _safe(home.offense_rating, 105)
    away_off = _safe(away.offense_rating, 105)
    home_def = _safe(home.defense_rating, 105)
    away_def = _safe(away.defense_rating, 105)
    home_pts = ((home_off + away_def) / 2) * (tempo / 100.0)
    away_pts = ((away_off + home_def) / 2) * (tempo / 100.0)
    return home_pts, away_pts, 10.0, 14.5


def _nfl_expected(event: EventData) -> Tuple[float, float, float, float]:
    # EPA per play blended with pace (seconds per play).
    home = event.home
    away = event.away
    home_off = _safe(home.offense_rating, 0.05)
    away_off = _safe(away.offense_rating, 0.05)
    home_def = _safe(home.defense_rating, 0.05)
    away_def = _safe(away.defense_rating, 0.05)

    # If ratings look like points per game, use a points-based blend.
    if max(home_off, away_off, home_def, away_def) > 3.0:
        home_pts = (home_off + away_def) / 2.0
        away_pts = (away_off + home_def) / 2.0
        return home_pts, away_pts, 10.0, 14.0

    home_epa = home_off - away_def
    away_epa = away_off - home_def
    pace_sec = (_safe(home.pace, 28.0) + _safe(away.pace, 28.0)) / 2
    plays = 3600 / max(20.0, pace_sec)
    home_pts = 22 + home_epa * plays
    away_pts = 22 + away_epa * plays
    return home_pts, away_pts, 9.5, 13.0


def _nhl_expected(event: EventData) -> Tuple[float, float, float, float]:
    # xGF/xGA per 60 to goals estimate.
    home = event.home
    away = event.away
    home_xgf = _safe(home.offense_rating, 2.8)
    away_xgf = _safe(away.offense_rating, 2.8)
    home_xga = _safe(home.defense_rating, 2.8)
    away_xga = _safe(away.defense_rating, 2.8)
    home_goals = (home_xgf + away_xga) / 2
    away_goals = (away_xgf + home_xga) / 2
    return home_goals, away_goals, 1.8, 2.4


def _mlb_expected(event: EventData) -> Tuple[float, float, float, float]:
    # wRC+ offense and pitcher FIP (lower is better).
    home = event.home
    away = event.away
    home_wrc = _safe(home.offense_rating, 100)
    away_wrc = _safe(away.offense_rating, 100)
    home_fip = _safe(home.defense_rating, 4.2)
    away_fip = _safe(away.defense_rating, 4.2)
    if max(home_wrc, away_wrc) < 20 and max(home_fip, away_fip) < 20:
        home_runs = (home_wrc + away_fip) / 2.0
        away_runs = (away_wrc + home_fip) / 2.0
        return home_runs, away_runs, 2.3, 3.1
    home_runs = 4.4 * (home_wrc / 100) * (4.2 / max(3.0, away_fip))
    away_runs = 4.4 * (away_wrc / 100) * (4.2 / max(3.0, home_fip))
    return home_runs, away_runs, 2.1, 3.0


def _ufc_expected(event: EventData) -> Tuple[float, float, float, float]:
    # Striking and grappling composite. Expected total is rounds.
    home = event.home
    away = event.away
    home_str = _safe(home.offense_rating, 3.5) - _safe(home.defense_rating, 3.0)
    away_str = _safe(away.offense_rating, 3.5) - _safe(away.defense_rating, 3.0)
    home_grap = _safe(home.pace, 1.2)
    away_grap = _safe(away.pace, 1.2)
    home_score = home_str + home_grap
    away_score = away_str + away_grap
    home_rounds = 1.2 + (home_score / max(0.5, away_score)) * 0.6
    away_rounds = 1.2 + (away_score / max(0.5, home_score)) * 0.6
    return home_rounds, away_rounds, 0.9, 1.2


def _wta_expected(event: EventData) -> Tuple[float, float, float, float]:
    # Hold/return strength approximation. Expected total is games.
    home = event.home
    away = event.away
    home_hold = _safe(home.offense_rating, 0.68)
    away_hold = _safe(away.offense_rating, 0.68)
    home_ret = _safe(home.defense_rating, 0.38)
    away_ret = _safe(away.defense_rating, 0.38)
    home_score = (home_hold - away_ret)
    away_score = (away_hold - home_ret)
    home_games = 11 + home_score * 6
    away_games = 11 + away_score * 6
    return home_games, away_games, 4.5, 6.5


def run_league_model(event: EventData) -> ModelResult:
    league = event.league
    if league == "NBA":
        home_val, away_val, margin_std, total_std = _nba_expected(event)
    elif league == "NCAAB":
        home_val, away_val, margin_std, total_std = _ncaab_expected(event)
    elif league == "NFL":
        home_val, away_val, margin_std, total_std = _nfl_expected(event)
    elif league == "NHL":
        home_val, away_val, margin_std, total_std = _nhl_expected(event)
    elif league == "MLB":
        home_val, away_val, margin_std, total_std = _mlb_expected(event)
    elif league == "UFC":
        home_val, away_val, margin_std, total_std = _ufc_expected(event)
    elif league == "WTA":
        home_val, away_val, margin_std, total_std = _wta_expected(event)
    else:
        home_val, away_val, margin_std, total_std = 0.0, 0.0, 10.0, 15.0

    expected_margin = home_val - away_val
    expected_total = home_val + away_val

    # Inflate variance when inputs are thin.
    key_fields = ["offense_rating", "defense_rating"]
    if league in ("NBA", "NCAAB", "NFL", "UFC"):
        key_fields.append("pace")
    present = 0
    for field in key_fields:
        if getattr(event.home, field, None) is not None:
            present += 1
        if getattr(event.away, field, None) is not None:
            present += 1
    missing_ratio = 1.0 - (present / max(1, len(key_fields) * 2))
    margin_std = margin_std * (1.0 + 0.75 * missing_ratio)
    total_std = total_std * (1.0 + 0.75 * missing_ratio)

    # Fallbacks to avoid 0.5/0.5 when inputs are missing.
    win_prob_home = _sigmoid(expected_margin / max(1.0, margin_std))

    # If key metrics are missing, use win_pct differential if present.
    if (event.home.offense_rating is None and event.away.offense_rating is None) and (
        event.home.win_pct is not None and event.away.win_pct is not None
    ):
        diff = (event.home.win_pct - event.away.win_pct) * 10.0
        expected_margin = diff
        win_prob_home = _sigmoid(diff / max(1.0, margin_std))

    def _market_prob() -> Optional[float]:
        if event.odds.moneyline:
            home_key = _match_team_key(event.home.name, list(event.odds.moneyline.keys()))
            away_key = _match_team_key(event.away.name, list(event.odds.moneyline.keys()))
            home_ml = event.odds.moneyline.get(home_key) if home_key else None
            away_ml = event.odds.moneyline.get(away_key) if away_key else None
            if home_ml is not None and away_ml is not None:
                def _implied(odds: int) -> float:
                    return 100 / (odds + 100) if odds > 0 else -odds / (-odds + 100)

                p_home = _implied(home_ml)
                p_away = _implied(away_ml)
                s = p_home + p_away
                if s > 0:
                    return p_home / s
        if event.odds.spread:
            home_key = _match_team_key(event.home.name, list(event.odds.spread.keys()))
            away_key = _match_team_key(event.away.name, list(event.odds.spread.keys()))
            home_spread = event.odds.spread.get(home_key) if home_key else None
            away_spread = event.odds.spread.get(away_key) if away_key else None
            if home_spread is not None:
                return _sigmoid((-home_spread) / max(1.0, margin_std))
            if away_spread is not None:
                return _sigmoid((away_spread) / max(1.0, margin_std))
        return None

    market_prob = _market_prob()
    if market_prob is not None:
        # Blend toward market when inputs are thin or model diverges materially.
        divergence = abs(win_prob_home - market_prob)
        weight_model = max(0.2, 1.0 - 0.9 * missing_ratio)
        if missing_ratio >= 0.4 or divergence >= 0.12:
            win_prob_home = weight_model * win_prob_home + (1.0 - weight_model) * market_prob
            expected_margin = _logit(win_prob_home) * max(1.0, margin_std)

    if event.odds.total is not None and (event.home.offense_rating is None and event.away.offense_rating is None):
        expected_total = event.odds.total

    win_prob_away = 1.0 - win_prob_home
    confidence = max(0.05, min(0.95, 1 - (win_prob_home * win_prob_away)))
    return ModelResult(
        win_prob_home=win_prob_home,
        win_prob_away=win_prob_away,
        expected_margin=expected_margin,
        expected_total=expected_total,
        confidence=confidence,
        margin_std=margin_std,
        total_std=total_std,
    )
