from __future__ import annotations

import re
from typing import List, Optional, Tuple

from sports_types import EventOdds

try:
    import requests
    from bs4 import BeautifulSoup
except Exception:  # pragma: no cover
    requests = None
    BeautifulSoup = None


REQUEST_TIMEOUT_S = 20
COVERS_BASE = "https://www.covers.com"

TOTAL_TOKEN_RE = re.compile(
    r"^(?P<ou>(?:[ouOU]|OVER|UNDER))\s*(?P<total>\d+(?:\.\d+)?)\s*(?P<odds>[-+]\d+|EVEN)$",
    re.IGNORECASE,
)
SPREAD_TOKEN_RE = re.compile(
    r"^(?P<line>(?:PK|[+-]?\d+(?:\.\d+)?))\s*(?P<odds>[-+]\d+|EVEN)$",
    re.IGNORECASE,
)
ML_TOKEN_RE = re.compile(r"^(?P<odds>[-+]\d+|EVEN)$", re.IGNORECASE)
HEADER_AWAY_HOME_RE = re.compile(r"^(?P<away>.+?)\s+@\s+(?P<home>.+?)\s+Odds\b", re.IGNORECASE)
TITLE_VS_RE = re.compile(r"^(?P<a>.+?)\s+vs\s+(?P<b>.+?)\s+Odds\b", re.IGNORECASE)


def _clean(text: str) -> str:
    s = (text or "").replace("\xa0", " ")
    s = s.replace("â’", "-")
    s = s.replace("−", "-").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", s).strip()


def _safe_get(url: str) -> Optional[str]:
    if requests is None:
        return None
    try:
        r = requests.get(url, timeout=REQUEST_TIMEOUT_S, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code != 200:
            return None
        return r.text
    except Exception:
        return None


def _parse_american(token: str) -> Optional[int]:
    t = (token or "").strip().upper()
    if t == "EVEN":
        return 100
    t = t.replace("−", "-").replace("–", "-").replace("—", "-")
    try:
        return int(t)
    except Exception:
        return None


def _extract_text_tokens(container) -> List[str]:
    tokens: List[str] = []
    if container is None:
        return tokens
    for node in container.descendants:
        if not hasattr(node, "get_text"):
            continue
        text = node.get_text(" ", strip=True)
        text = _clean(text)
        if not text:
            continue
        if len(text) <= 20:
            tokens.append(text)
    return tokens


def _parse_game_teams(soup: "BeautifulSoup") -> Tuple[Optional[str], Optional[str]]:
    h1 = soup.find("h1")
    if h1:
        m = HEADER_AWAY_HOME_RE.match(_clean(h1.get_text(" ", strip=True)))
        if m:
            return _clean(m.group("away")), _clean(m.group("home"))
    t = soup.title.get_text(" ", strip=True) if soup.title else ""
    t = _clean(t)
    m2 = TITLE_VS_RE.match(t)
    if m2:
        return _clean(m2.group("a")), _clean(m2.group("b"))
    return None, None


def scrape_covers_matchup(url: str) -> Tuple[Optional[str], Optional[str], EventOdds]:
    odds = EventOdds()
    html = _safe_get(url)
    if not html or BeautifulSoup is None:
        return None, None, odds

    soup = BeautifulSoup(html, "html.parser")
    away, home = _parse_game_teams(soup)

    text_tokens = _extract_text_tokens(soup.body)
    total_candidates = []
    spread_candidates = []
    ml_candidates = []

    for token in text_tokens:
        t = token.replace("O ", "O").replace("U ", "U")
        m = TOTAL_TOKEN_RE.match(t)
        if m:
            total_candidates.append((m.group("ou").upper(), float(m.group("total")), _parse_american(m.group("odds"))))
            continue
        m = SPREAD_TOKEN_RE.match(t)
        if m:
            line_raw = m.group("line").upper()
            line = 0.0 if line_raw == "PK" else float(line_raw)
            spread_candidates.append((line, _parse_american(m.group("odds"))))
            continue
        m = ML_TOKEN_RE.match(t)
        if m:
            ml_candidates.append(_parse_american(m.group("odds")))

    # Totals
    if total_candidates:
        over = next((x for x in total_candidates if x[0].startswith("O") and x[2] is not None), None)
        under = next((x for x in total_candidates if x[0].startswith("U") and x[2] is not None), None)
        if over and under and over[1] == under[1]:
            odds.total = over[1]
            odds.total_over_odds = int(over[2])
            odds.total_under_odds = int(under[2])

    # Spread
    if len(spread_candidates) >= 2:
        away_line, away_odds = spread_candidates[0]
        home_line, home_odds = spread_candidates[1]
        if away and away_odds is not None:
            odds.spread[away] = away_line
        if home and home_odds is not None:
            odds.spread[home] = home_line

    # Moneyline
    ml = [m for m in ml_candidates if m is not None]
    if len(ml) >= 2 and away and home:
        odds.moneyline[away] = int(ml[0])
        odds.moneyline[home] = int(ml[1])

    return away, home, odds


def discover_covers_matchups(league: str, max_games: int = 50) -> List[dict]:
    out: List[dict] = []
    if league not in LEAGUE_ODDS_INDEX:
        return out
    html = _safe_get(LEAGUE_ODDS_INDEX[league])
    if not html or BeautifulSoup is None:
        return out
    soup = BeautifulSoup(html, "html.parser")
    seen = set()
    m_re = LEAGUE_MATCHUP_RE.get(league)
    for link in soup.find_all("a", href=True):
        href = link["href"]
        if not m_re or not m_re.search(href):
            continue
        base = m_re.search(href).group(0)
        odds_url = f"{COVERS_BASE}{base}/odds"
        if odds_url in seen:
            continue
        seen.add(odds_url)
        away, home, _ = scrape_covers_matchup(odds_url)
        if away and home:
            out.append({"away": away, "home": home, "url": odds_url})
        if len(out) >= max_games:
            break
    return out
LEAGUE_ODDS_INDEX = {
    "NBA": "https://www.covers.com/sport/basketball/nba/odds",
    "NCAAB": "https://www.covers.com/sport/basketball/ncaab/odds",
    "NFL": "https://www.covers.com/sport/football/nfl/odds",
    "NHL": "https://www.covers.com/sport/hockey/nhl/odds",
    "MLB": "https://www.covers.com/sport/baseball/mlb/odds",
    "UFC": "https://www.covers.com/sport/mma/ufc/odds",
}

LEAGUE_MATCHUP_RE = {
    "NBA": re.compile(r"/sport/basketball/nba/matchup/\d+"),
    "NCAAB": re.compile(r"/sport/basketball/ncaab/matchup/\d+"),
    "NFL": re.compile(r"/sport/football/nfl/matchup/\d+"),
    "NHL": re.compile(r"/sport/hockey/nhl/matchup/\d+"),
    "MLB": re.compile(r"/sport/baseball/mlb/matchup/\d+"),
    "UFC": re.compile(r"/sport/mma/ufc/matchup/\d+"),
}
