#!/usr/bin/env python3
"""smb_streamlit_app_v1.py

Sports Model Bot (SMB) - Streamlit App (V1)

Design goals (V1)
- One entrypoint (this file) that replaces the many one-off scripts.
- Covers as the sole odds ingest.
- Leagues: NFL, NBA, NCAAB, NCAAF, NHL
- Markets: moneyline, spread, total (full game)
- p_true source: (1) your uploaded model predictions OR (2) market no-vig consensus.
- Manual overrides only (adjust p_true or skip markets).
- Canonical output + compatibility outputs.

Run:
  python -m pip install -U streamlit requests beautifulsoup4 pandas python-dateutil
  streamlit run smb_streamlit_app_v1.py

Notes
- Scraping depends on public HTML and can break if sites change.
- Streamlit typically requires Python >= 3.8 (depends on Streamlit version).

Author: consolidated from your attached scrapers (Covers/TeamRankings/Kalshi) into a single UI.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, List, Optional, Tuple

import streamlit as st

# --- deps that may not be installed in a fresh env ---
try:
    import requests
except Exception as e:
    raise RuntimeError("Missing dependency 'requests'. Install with: python -m pip install requests") from e

try:
    from bs4 import BeautifulSoup
except Exception as e:
    raise RuntimeError("Missing dependency 'beautifulsoup4'. Install with: python -m pip install beautifulsoup4") from e

try:
    import pandas as pd
except Exception as e:
    raise RuntimeError("Missing dependency 'pandas'. Install with: python -m pip install pandas") from e

try:
    from dateutil import parser as dtparser
except Exception as e:
    raise RuntimeError("Missing dependency 'python-dateutil'. Install with: python -m pip install python-dateutil") from e


# =====================================================
# Timezone (America/Chicago) helpers (Py3.7+ compatible)
# =====================================================

def _get_chicago_tz():
    try:
        from zoneinfo import ZoneInfo  # type: ignore

        return ("zoneinfo", ZoneInfo("America/Chicago"))
    except Exception:
        pass

    try:
        from backports.zoneinfo import ZoneInfo  # type: ignore

        return ("backports.zoneinfo", ZoneInfo("America/Chicago"))
    except Exception:
        pass

    try:
        import pytz  # type: ignore

        return ("pytz", pytz.timezone("America/Chicago"))
    except Exception:
        return ("naive", None)


TZ_MODE, CHICAGO_TZ = _get_chicago_tz()


def now_local_iso() -> str:
    if CHICAGO_TZ is None:
        return datetime.now().replace(microsecond=0).isoformat()
    try:
        return datetime.now(CHICAGO_TZ).replace(microsecond=0).isoformat()
    except Exception:
        try:
            dt = datetime.now()
            dt = CHICAGO_TZ.localize(dt)  # type: ignore[attr-defined]
            return dt.replace(microsecond=0).isoformat()
        except Exception:
            return datetime.now().replace(microsecond=0).isoformat()


def parse_iso_datetime(s: str) -> Optional[datetime]:
    if not s:
        return None
    try:
        return dtparser.isoparse(s)
    except Exception:
        try:
            return dtparser.parse(s)
        except Exception:
            return None


# =====================================================
# Odds math
# =====================================================


def american_to_decimal(odds_american: float) -> float:
    if odds_american == 0:
        raise ValueError("American odds cannot be 0")
    if odds_american > 0:
        return 1.0 + (odds_american / 100.0)
    return 1.0 + (100.0 / abs(odds_american))


def american_to_implied_prob(odds_american: float) -> float:
    if odds_american == 0:
        raise ValueError("American odds cannot be 0")
    if odds_american > 0:
        return 100.0 / (odds_american + 100.0)
    a = abs(odds_american)
    return a / (a + 100.0)


def compute_clv_metrics(entry_odds_american: float, close_odds_american: float) -> Dict[str, float]:
    """Compute CLV diagnostics.
    - clv_american = entry - close (positive = better entry)
    - clv_pp = (p_close - p_entry) * 100, using implied probabilities from American odds
    - clv_score_pct = alias of clv_pp (requested field)
    """
    clv_am = float(entry_odds_american) - float(close_odds_american)
    p_entry = american_to_implied_prob(float(entry_odds_american))
    p_close = american_to_implied_prob(float(close_odds_american))
    clv_pp = 100.0 * (p_close - p_entry)
    return {
        "clv_american": clv_am,
        "clv_pp": clv_pp,
        "clv_score_pct": clv_pp,
    }



def devig_two_way(p_a: float, p_b: float) -> Tuple[float, float, float]:
    """Return (p_a_novig, p_b_novig, hold)."""
    s = p_a + p_b
    if s <= 0:
        return (0.5, 0.5, 0.0)
    p_an = p_a / s
    p_bn = p_b / s
    hold = max(0.0, s - 1.0)
    return (p_an, p_bn, hold)


def ev_pct(p_true: float, odds_american: float) -> float:
    dec = american_to_decimal(odds_american)
    return 100.0 * (p_true * dec - 1.0)


def kelly_fraction(p_true: float, odds_american: float) -> float:
    dec = american_to_decimal(odds_american)
    b = dec - 1.0
    if b <= 0:
        return 0.0
    q = 1.0 - p_true
    f = (b * p_true - q) / b
    return max(0.0, f)


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def fmt_american(odds: int) -> str:
    return f"+{odds}" if odds > 0 else str(odds)


# =====================================================
# Data models
# =====================================================


@dataclass(frozen=True)
class OddsRow:
    book: str
    league: str
    game: str
    market_type: str
    side: str
    line: str
    odds_american: int
    timestamp: str
    source: str = "covers"
    start_time: str = ""  # best-effort, may be blank


@dataclass(frozen=True)
class ModelRow:
    league: str
    game: str
    market_type: str
    side: str
    line: str
    p_true: float  # 0..1


# =====================================================
# Covers scraping (consolidated)
# =====================================================

# =====================================================
# Covers scraping (consolidated)
# =====================================================

SCRAPE_DEBUG: Dict[str, Dict[str, Any]] = {}

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

REQUEST_TIMEOUT_S = 25
SLEEP_BETWEEN_PAGES_S = 1.0
COVERS_BASE = "https://www.covers.com"

# Covers logo URLs look like: /sportsbooks/draftkings.svg (sometimes png/webp, sometimes with querystrings)
BOOK_SLUG_RE = re.compile(r"/sportsbooks/(?P<slug>[a-z0-9-]+)\.(?:svg|png|webp)(?:\?.*?)?(?:\s|,|$)", re.IGNORECASE)

# Odds tokens show up in a lot of slightly different formats across leagues/pages.
# We accept:
# - Totals: "O233.5 -110", "O 233.5 -110", "O233.5-110", "Over 233.5 -110"
# - Spreads: "-3.5 -110", "-3.5-110", "PK -110"
# - ML: "-135", "+120", "EVEN"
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

# Best-effort start time parsing from matchup page text (kept intentionally light)
START_TIME_RE = re.compile(
    r"\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)?\s*\w{3,9}\s+\d{1,2},\s+\d{4}\s+\d{1,2}:\d{2}\s*(?:AM|PM)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class LeagueConfig:
    league: str
    odds_index_url: str
    matchup_base_re: re.Pattern


LEAGUE_CONFIGS: Dict[str, LeagueConfig] = {
    "NBA": LeagueConfig("NBA", "https://www.covers.com/sport/basketball/nba/odds", re.compile(r"/sport/basketball/nba/matchup/\d+")),
    "NCAAB": LeagueConfig("NCAAB", "https://www.covers.com/sport/basketball/ncaab/odds", re.compile(r"/sport/basketball/ncaab/matchup/\d+")),
    "NFL": LeagueConfig("NFL", "https://www.covers.com/sport/football/nfl/odds", re.compile(r"/sport/football/nfl/matchup/\d+")),
    "NCAAF": LeagueConfig("NCAAF", "https://www.covers.com/sport/football/ncaaf/odds", re.compile(r"/sport/football/ncaaf/matchup/\d+")),
    "NHL": LeagueConfig("NHL", "https://www.covers.com/sport/hockey/nhl/odds", re.compile(r"/sport/hockey/nhl/matchup/\d+")),
}


def normalize_book_slug(slug: str) -> str:
    s = (slug or "").lower().strip()
    # normalize common variants
    s = s.replace("fanatics-sportsbook", "fanatics")
    s = s.replace("espn-bet", "espnbet")
    s = s.replace("bet-rivers", "betrivers")
    s = s.replace("circa-sports", "circa")
    s = s.replace("draft-kings", "draftkings")
    s = s.replace("fan-duel", "fanduel")
    s = s.replace("pointsbet-us", "pointsbet")
    s = s.replace("pointsbet-usa", "pointsbet")
    return s


def parse_american_odds(token: str) -> int:
    t = (token or "").strip().upper()
    if t == "EVEN":
        return 100
    return int(t)


def _clean(text: str) -> str:
    # normalize a few common unicode variations that show up in odds pages
    s = (text or "").replace("\xa0", " ")
    s = s.replace("−", "-")  # unicode minus to hyphen-minus
    s = s.replace("½", ".5").replace("¼", ".25").replace("¾", ".75")
    return " ".join(s.split()).strip()


def fmt_signed(x: float) -> str:
    return f"+{x:g}" if x >= 0 else f"{x:g}"


def fmt_total(x: float) -> str:
    return f"{x:g}"


def safe_get(session: requests.Session, url: str) -> str:
    r = session.get(url, headers=DEFAULT_HEADERS, timeout=REQUEST_TIMEOUT_S)
    r.raise_for_status()
    return r.text


def discover_matchup_urls(session: requests.Session, cfg: LeagueConfig, max_games: int = 200) -> List[str]:
    """Find matchup odds URLs off the league index page."""
    html = safe_get(session, cfg.odds_index_url)
    soup = BeautifulSoup(html, "html.parser")
    seen: set = set()
    out: List[str] = []

    for a in soup.find_all("a", href=True):
        href = a.get("href") or ""
        m = cfg.matchup_base_re.search(href)
        if not m:
            continue
        base = m.group(0)
        odds_url = f"{COVERS_BASE}{base}/odds"
        if odds_url in seen:
            continue
        seen.add(odds_url)
        out.append(odds_url)
        if len(out) >= max_games:
            break

    return out


def parse_game_teams(soup: BeautifulSoup) -> Tuple[Optional[str], Optional[str]]:
    # 1) h1 "Away @ Home Odds"
    h1 = soup.find("h1")
    if h1:
        txt = _clean(h1.get_text(" ", strip=True))
        m = HEADER_AWAY_HOME_RE.match(txt)
        if m:
            return (_clean(m.group("away")), _clean(m.group("home")))

    # 2) title "A vs B Odds" (fallback)
    t = soup.title.get_text(" ", strip=True) if soup.title else ""
    t = _clean(t)
    m2 = TITLE_VS_RE.match(t)
    if m2:
        return (_clean(m2.group("a")), _clean(m2.group("b")))

    return (None, None)


def parse_start_time_best_effort(soup: BeautifulSoup) -> str:
    """Best-effort extraction. Returns ISO string or empty."""
    text = _clean(soup.get_text(" ", strip=True))
    m = START_TIME_RE.search(text)
    if not m:
        return ""
    try:
        dt = dtparser.parse(m.group(0))
        return dt.replace(microsecond=0).isoformat()
    except Exception:
        return ""


def _collect_sportsbook_fields_from_img(img: Any) -> str:
    fields: List[str] = []
    for k in ("src", "data-src", "data-lazy-src", "data-original", "srcset", "data-srcset"):
        v = img.get(k)
        if v:
            fields.append(str(v))
    for k in ("alt", "title", "aria-label"):
        v = img.get(k)
        if v:
            fields.append(str(v))
    return " | ".join(fields)


_BOOK_NAME_FALLBACKS: Dict[str, str] = {
    "draftkings": "draftkings",
    "draft kings": "draftkings",
    "fanduel": "fanduel",
    "fan duel": "fanduel",
    "betmgm": "betmgm",
    "bet mgm": "betmgm",
    "caesars": "caesars",
    "bet365": "bet365",
    "betrivers": "betrivers",
    "bet rivers": "betrivers",
    "espn bet": "espnbet",
    "espnbet": "espnbet",
    "fanatics": "fanatics",
    "circa": "circa",
    "pointsbet": "pointsbet",
}


def _extract_sportsbook_slugs_from_img(img: Any) -> List[str]:
    joined = _collect_sportsbook_fields_from_img(img)
    out: List[str] = []
    for m in BOOK_SLUG_RE.finditer(joined):
        out.append(normalize_book_slug(m.group("slug")))
    if out:
        return out

    # fallback: infer from alt/title if URL pattern isn't present
    j = joined.lower()
    for k, v in _BOOK_NAME_FALLBACKS.items():
        if k in j:
            out.append(v)
    return out


def _is_token_like(s: str) -> bool:
    t = _clean(s)
    if not t or len(t) > 80:
        return False
    # common patterns: -110, +120, PK -110, O233.5 -110, Over 233.5-110
    if ML_TOKEN_RE.match(t):
        return True
    if SPREAD_TOKEN_RE.match(t):
        return True
    if TOTAL_TOKEN_RE.match(t):
        return True
    # sometimes tokens are split into "O", "233.5", "-110" etc.
    if re.fullmatch(r"[OUou]|OVER|UNDER", t, flags=re.IGNORECASE):
        return True
    if re.fullmatch(r"\d+(?:\.\d+)?", t):
        return True
    return False


def _merge_split_tokens(raw_tokens: List[str]) -> List[str]:
    """Merge common split patterns into parseable tokens.

    Examples:
      ["O", "233.5", "-110"] -> ["O233.5-110"]
      ["-3.5", "-110"] -> ["-3.5-110"]
      ["PK", "-110"] -> ["PK-110"]
    """
    toks = [_clean(x) for x in raw_tokens if _clean(x)]
    out: List[str] = []
    i = 0
    while i < len(toks):
        a = toks[i]

        # 3-part totals: O + 233.5 + -110
        if i + 2 < len(toks) and re.fullmatch(r"(?:[OUou]|OVER|UNDER)", a, flags=re.IGNORECASE):
            b = toks[i + 1]
            c = toks[i + 2]
            if re.fullmatch(r"\d+(?:\.\d+)?", b) and re.fullmatch(r"(?:[-+]\d+|EVEN)", c, flags=re.IGNORECASE):
                out.append(f"{a}{b}{c}")
                i += 3
                continue

        # 2-part spreads: -3.5 + -110 OR PK + -110
        if i + 1 < len(toks) and re.fullmatch(r"(?:PK|[+-]?\d+(?:\.\d+)?)", a, flags=re.IGNORECASE):
            b = toks[i + 1]
            if re.fullmatch(r"(?:[-+]\d+|EVEN)", b, flags=re.IGNORECASE):
                out.append(f"{a}{b}")
                i += 2
                continue

        out.append(a)
        i += 1

    # de-dup while preserving order
    seen: set = set()
    final: List[str] = []
    for t in out:
        if t not in seen:
            seen.add(t)
            final.append(t)
    return final


def extract_text_tokens(container: Any) -> List[str]:
    """Extract short, odds-like tokens from a container.

    NBA/NCAAB pages often split tokens into multiple spans; we pull a lot of small nodes,
    then merge split patterns.
    """
    raw: List[str] = []

    # anchors often contain odds
    for a in container.find_all("a"):
        t = _clean(a.get_text(" ", strip=True))
        if t and _is_token_like(t):
            raw.append(t)

    # other small nodes (Covers sometimes uses spans/divs/buttons)
    for tag in container.find_all(["span", "div", "td", "th", "button"]):
        t = _clean(tag.get_text(" ", strip=True))
        if t and _is_token_like(t):
            raw.append(t)

    if not raw:
        t2 = _clean(container.get_text(" ", strip=True))
        if t2 and _is_token_like(t2):
            raw = [t2]

    return _merge_split_tokens(raw)


def _count_ml_tokens(tokens: List[str]) -> int:
    c = 0
    for t in tokens:
        ts = _clean(t)
        if TOTAL_TOKEN_RE.match(ts) or SPREAD_TOKEN_RE.match(ts):
            continue
        if ML_TOKEN_RE.match(ts):
            c += 1
    return c


def _container_parseability(tokens: List[str]) -> Tuple[bool, bool, bool]:
    has_total = 0
    has_spread = 0
    for t in tokens:
        ts = _clean(t)
        if TOTAL_TOKEN_RE.match(ts):
            has_total += 1
        if SPREAD_TOKEN_RE.match(ts):
            has_spread += 1

    ml_count = _count_ml_tokens(tokens)

    totals_ok = has_total >= 2
    spreads_ok = has_spread >= 2
    ml_ok = ml_count >= 2
    return totals_ok, spreads_ok, ml_ok


def _distinct_books_in_container(container: Any) -> int:
    slugs: set = set()
    for i, img in enumerate(container.find_all("img")):
        if i > 30:
            break
        for s in _extract_sportsbook_slugs_from_img(img):
            slugs.add(s)
    return len(slugs)


def _pick_best_container_for_img(img: Any, book: str) -> Optional[Any]:
    """Climb parents and pick a row-ish container for one book."""
    best = None
    best_score = -1e9
    parent = img

    for depth in range(1, 18):
        if not parent or not getattr(parent, "parent", None):
            break
        parent = parent.parent
        if not parent:
            break

        tokens = extract_text_tokens(parent)
        if not tokens:
            continue

        totals_ok, spreads_ok, ml_ok = _container_parseability(tokens)
        if not (totals_ok or spreads_ok or ml_ok):
            continue

        distinct_books = _distinct_books_in_container(parent)
        token_count = len(tokens)

        score = 0.0
        if totals_ok:
            score += 60.0
        if spreads_ok:
            score += 60.0
        if ml_ok:
            score += 60.0

        # prefer smaller containers
        if 2 <= token_count <= 12:
            score += 25.0
        score -= min(100.0, token_count * 1.8)

        # prefer single-book rows
        if distinct_books == 1:
            score += 15.0
        elif distinct_books >= 2:
            score -= 12.0 * (distinct_books - 1)

        score -= depth * 1.5

        if score > best_score:
            best_score = score
            best = parent

    return best


def find_sportsbook_containers(soup: BeautifulSoup) -> List[Tuple[str, Any]]:
    """Return (book, container) pairs likely representing a sportsbook row.

    This is intentionally heuristic: it anchors on sportsbook logos and then
    climbs the DOM to find the closest container that contains parseable tokens.
    """
    out: List[Tuple[str, Any]] = []
    seen: set = set()

    for img in soup.find_all("img"):
        slugs = _extract_sportsbook_slugs_from_img(img)
        if not slugs:
            continue

        for book in slugs:
            container = _pick_best_container_for_img(img, book)
            if not container:
                continue
            key = (book, id(container))
            if key in seen:
                continue
            seen.add(key)
            out.append((book, container))

    return out


def extract_book_from_container(container: Any) -> Optional[str]:
    """Best-effort: find a sportsbook slug inside a container."""
    for img in container.find_all("img"):
        slugs = _extract_sportsbook_slugs_from_img(img)
        if slugs:
            return slugs[0]
    return None


def parse_market_rows_from_container(
    container: Any,
    league: str,
    game: str,
    away: str,
    home: str,
    ts: str,
    start_time: str,
    book_override: Optional[str] = None,
) -> List[OddsRow]:
    """Parse a sportsbook row container into 0..6 OddsRow (ML 2 + spread 2 + total 2)."""
    book = (book_override or extract_book_from_container(container))
    if not book:
        return []

    tokens = extract_text_tokens(container)
    out: List[OddsRow] = []

    # ---- totals ----
    total_matches: List[Tuple[str, float, int]] = []
    for t in tokens:
        m = TOTAL_TOKEN_RE.match(_clean(t))
        if not m:
            continue
        ou_raw = m.group("ou").upper()
        ou = "O" if ou_raw.startswith("O") else "U"
        total = float(m.group("total"))
        odds = parse_american_odds(m.group("odds"))
        side = "Over" if ou == "O" else "Under"
        total_matches.append((side, total, odds))

    if len(total_matches) >= 2:
        over = next((x for x in total_matches if x[0] == "Over"), None)
        under = next((x for x in total_matches if x[0] == "Under"), None)
        if over and under:
            total_line = over[1] if over[1] == under[1] else over[1]
            out.append(
                OddsRow(
                    book=book, league=league, game=game,
                    market_type="total_full_game", side="Over",
                    line=fmt_total(total_line), odds_american=over[2],
                    timestamp=ts, start_time=start_time,
                )
            )
            out.append(
                OddsRow(
                    book=book, league=league, game=game,
                    market_type="total_full_game", side="Under",
                    line=fmt_total(total_line), odds_american=under[2],
                    timestamp=ts, start_time=start_time,
                )
            )

    # ---- spreads ----
    spread_pairs: List[Tuple[float, int]] = []
    for t in tokens:
        m = SPREAD_TOKEN_RE.match(_clean(t))
        if not m:
            continue
        line_raw = m.group("line").upper()
        line = 0.0 if line_raw == "PK" else float(line_raw)
        odds = parse_american_odds(m.group("odds"))
        spread_pairs.append((line, odds))

    if len(spread_pairs) >= 2:
        (away_line, away_odds) = spread_pairs[0]
        (home_line, home_odds) = spread_pairs[1]
        out.append(
            OddsRow(
                book=book, league=league, game=game,
                market_type="spread_full_game", side=away,
                line=fmt_signed(away_line), odds_american=away_odds,
                timestamp=ts, start_time=start_time,
            )
        )
        out.append(
            OddsRow(
                book=book, league=league, game=game,
                market_type="spread_full_game", side=home,
                line=fmt_signed(home_line), odds_american=home_odds,
                timestamp=ts, start_time=start_time,
            )
        )

    # ---- moneyline ----
    ml_odds: List[int] = []
    for t in tokens:
        ts2 = _clean(t)
        m = ML_TOKEN_RE.match(ts2)
        if not m:
            continue
        if TOTAL_TOKEN_RE.match(ts2) or SPREAD_TOKEN_RE.match(ts2):
            continue
        ml_odds.append(parse_american_odds(m.group("odds")))

    if len(ml_odds) >= 2:
        out.append(
            OddsRow(
                book=book, league=league, game=game,
                market_type="moneyline_full_game", side=away, line="ML",
                odds_american=ml_odds[0], timestamp=ts, start_time=start_time,
            )
        )
        out.append(
            OddsRow(
                book=book, league=league, game=game,
                market_type="moneyline_full_game", side=home, line="ML",
                odds_american=ml_odds[1], timestamp=ts, start_time=start_time,
            )
        )

    return out


def scrape_covers_league(
    league: str,
    max_games: int = 60,
    sleep_s: float = SLEEP_BETWEEN_PAGES_S,
) -> List[OddsRow]:
    """Scrape a single league from Covers. Returns a de-duped list of OddsRow."""
    cfg = LEAGUE_CONFIGS[league]
    rows: List[OddsRow] = []

    debug = {
        "league": league,
        "index_url": cfg.odds_index_url,
        "matchup_urls": 0,
        "pages_fetched": 0,
        "sportsbook_logo_hits": 0,
        "containers_found": 0,
        "rows_emitted_raw": 0,
        "rows_emitted_dedup": 0,
        "http_errors": 0,
    }

    with requests.Session() as session:
        matchup_urls = discover_matchup_urls(session, cfg, max_games=max_games)
        debug["matchup_urls"] = len(matchup_urls)

        for i, url in enumerate(matchup_urls, start=1):
            try:
                html = safe_get(session, url)
                debug["pages_fetched"] += 1
                soup = BeautifulSoup(html, "html.parser")

                # count sportsbook images seen (rough signal that the page loaded the odds table)
                try:
                    debug["sportsbook_logo_hits"] += sum(
                        len(_extract_sportsbook_slugs_from_img(img)) for img in soup.find_all("img")
                    )
                except Exception:
                    pass

                away, home = parse_game_teams(soup)
                if not away or not home:
                    continue

                game = f"{away} @ {home}"
                ts = now_local_iso()
                start_time = parse_start_time_best_effort(soup)

                pairs = find_sportsbook_containers(soup)
                debug["containers_found"] += len(pairs)

                for book, container in pairs:
                    rows.extend(
                        parse_market_rows_from_container(
                            container, league, game, away, home, ts, start_time, book_override=book
                        )
                    )

            except Exception:
                debug["http_errors"] += 1

            if sleep_s > 0 and i < len(matchup_urls):
                time.sleep(sleep_s)

    debug["rows_emitted_raw"] = len(rows)

    # de-dup exact rows
    seen: set = set()
    out: List[OddsRow] = []
    for r in rows:
        key = (r.book, r.league, r.game, r.market_type, r.side, r.line, r.odds_american)
        if key in seen:
            continue
        seen.add(key)
        out.append(r)

    debug["rows_emitted_dedup"] = len(out)
    SCRAPE_DEBUG[league] = debug

    return out
# =====================================================
# Storage
# =====================================================

APP_DIR = os.path.join(os.getcwd(), "smb_app")
DATA_DIR = os.path.join(APP_DIR, "data")
STATE_DIR = os.path.join(APP_DIR, "state")
EXPORT_DIR = os.path.join(APP_DIR, "exports")

for d in [APP_DIR, DATA_DIR, STATE_DIR, EXPORT_DIR]:
    os.makedirs(d, exist_ok=True)


def odds_csv_path(league: str) -> str:
    return os.path.join(DATA_DIR, f"{league}_SportsbookOddsBoard.csv")


def overrides_path() -> str:
    return os.path.join(STATE_DIR, "manual_overrides.json")


def settings_path() -> str:
    return os.path.join(STATE_DIR, "settings.json")


def model_upload_path() -> str:
    return os.path.join(STATE_DIR, "model_predictions.csv")



def clv_log_path() -> str:
    return os.path.join(DATA_DIR, "clv_log.csv")


def _clv_log_columns() -> List[str]:
    # Keep these stable so the log can be appended to forever.
    return [
        "logged_at",
        "league",
        "side",
        "bet_type",  # ML | SPREAD | TOTAL
        "odds_entry_american",
        "odds_close_american",
        "clv_american",       # entry - close (positive = better entry)
        "clv_pp",             # (p_close - p_entry) * 100
        "clv_score_pct",      # alias of clv_pp (requested field)
        "result",             # W | L | P | N/A
    ]


def ensure_clv_log_exists() -> None:
    path = clv_log_path()
    if os.path.exists(path):
        return
    # Create an empty CSV with headers.
    pd.DataFrame(columns=_clv_log_columns()).to_csv(path, index=False)


def load_clv_log() -> pd.DataFrame:
    ensure_clv_log_exists()
    path = clv_log_path()
    try:
        df = pd.read_csv(path)
        # Ensure any missing columns are added (forward compatibility).
        for c in _clv_log_columns():
            if c not in df.columns:
                df[c] = pd.NA
        return df[_clv_log_columns()]
    except Exception:
        return pd.DataFrame(columns=_clv_log_columns())


def append_clv_log_row(row: Dict[str, Any]) -> None:
    ensure_clv_log_exists()
    path = clv_log_path()
    df_row = pd.DataFrame([row])
    # Enforce column order.
    for c in _clv_log_columns():
        if c not in df_row.columns:
            df_row[c] = pd.NA
    df_row = df_row[_clv_log_columns()]
    # Append
    df_row.to_csv(path, mode="a", header=False, index=False)



def write_odds_csv(rows: List[OddsRow], out_path: str) -> None:
    fieldnames = [
        "book",
        "league",
        "game",
        "market_type",
        "side",
        "line",
        "odds_american",
        "timestamp",
        "source",
        "start_time",
    ]
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))


def read_odds_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame(
            columns=[
                "book",
                "league",
                "game",
                "market_type",
                "side",
                "line",
                "odds_american",
                "timestamp",
                "source",
                "start_time",
            ]
        )
    df = pd.read_csv(path)
    # normalize
    if "odds_american" in df.columns:
        df["odds_american"] = pd.to_numeric(df["odds_american"], errors="coerce").astype("Int64")
    for c in ["book", "league", "game", "market_type", "side", "line"]:
        if c in df.columns:
            df[c] = df[c].astype(str)
    if "timestamp" not in df.columns:
        df["timestamp"] = ""
    if "source" not in df.columns:
        df["source"] = "covers"
    if "start_time" not in df.columns:
        df["start_time"] = ""
    return df


def load_all_odds(leagues: List[str]) -> pd.DataFrame:
    frames = []
    for lg in leagues:
        frames.append(read_odds_csv(odds_csv_path(lg)))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    return df


def load_overrides() -> Dict[str, Any]:
    path = overrides_path()
    if not os.path.exists(path):
        return {"overrides": {}, "skips": {}}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"overrides": {}, "skips": {}}


def save_overrides(state: Dict[str, Any]) -> None:
    path = overrides_path()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, sort_keys=True)


def load_settings() -> Dict[str, Any]:
    path = settings_path()
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_settings(s: Dict[str, Any]) -> None:
    path = settings_path()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(s, f, indent=2, sort_keys=True)


# =====================================================
# Model ingest (uploaded predictions)
# =====================================================

REQUIRED_MODEL_COLS = ["league", "game", "market_type", "side", "line", "p_true"]


def read_model_csv(path: str) -> pd.DataFrame:
    if not path or not os.path.exists(path):
        return pd.DataFrame(columns=REQUIRED_MODEL_COLS)
    df = pd.read_csv(path)
    for c in REQUIRED_MODEL_COLS:
        if c not in df.columns:
            return pd.DataFrame(columns=REQUIRED_MODEL_COLS)
    df = df.copy()
    df["p_true"] = pd.to_numeric(df["p_true"], errors="coerce")
    df = df.dropna(subset=["p_true"])
    df["p_true"] = df["p_true"].astype(float).clip(0.001, 0.999)
    for c in ["league", "game", "market_type", "side", "line"]:
        df[c] = df[c].astype(str)
    return df


def model_key(league: str, game: str, market_type: str, side: str, line: str) -> str:
    return f"{league}||{game}||{market_type}||{side}||{line}"


# =====================================================
# Canonical line determination + market consensus (no-vig)
# =====================================================


def _line_to_float(line: str) -> Optional[float]:
    if line is None:
        return None
    s = str(line).strip().upper()
    if s in ("", "ML"):
        return None
    if s == "PK":
        return 0.0
    try:
        return float(s.replace("+", ""))
    except Exception:
        return None


def build_canonical_lines(
    odds_df: pd.DataFrame,
    anchor_books: List[str],
    markets: List[str],
) -> pd.DataFrame:
    """Compute a canonical line per (league, game, market_type).

    For ML: canonical line is 'ML'
    For totals: choose the most common total among anchor books (else global mode).
    For spreads: choose most common abs spread magnitude among anchor books (else global mode).

    Returns DataFrame with columns:
      league, game, market_type, canonical_line
    """
    if odds_df.empty:
        return pd.DataFrame(columns=["league", "game", "market_type", "canonical_line"])

    df = odds_df.copy()
    df = df[df["market_type"].isin(markets)]

    # normalize
    df["book"] = df["book"].astype(str)
    df["line"] = df["line"].astype(str)

    out_rows = []

    for (league, game, market_type), g in df.groupby(["league", "game", "market_type"], dropna=False):
        if market_type == "moneyline_full_game":
            out_rows.append({"league": league, "game": game, "market_type": market_type, "canonical_line": "ML"})
            continue

        # candidate lines from anchor books first
        g_anchor = g[g["book"].isin(anchor_books)] if anchor_books else g

        if g_anchor.empty:
            g_anchor = g

        if market_type == "total_full_game":
            lines = g_anchor["line"].dropna().astype(str)
            # prefer numeric lines
            lines_num = []
            for x in lines:
                f = _line_to_float(x)
                if f is not None:
                    lines_num.append(f)
            if not lines_num:
                canonical = ""
            else:
                canonical = fmt_total(float(pd.Series(lines_num).mode().iloc[0]))

        elif market_type == "spread_full_game":
            # use absolute magnitude
            mags = []
            for x in g_anchor["line"].dropna().astype(str):
                f = _line_to_float(x)
                if f is None:
                    continue
                mags.append(abs(float(f)))
            if not mags:
                canonical = ""
            else:
                canonical = fmt_total(float(pd.Series(mags).mode().iloc[0]))

        else:
            canonical = ""

        out_rows.append({"league": league, "game": game, "market_type": market_type, "canonical_line": canonical})

    return pd.DataFrame(out_rows)


def _spread_line_matches_canonical(side_line: str, canonical_mag: str, tol: float = 1e-9) -> bool:
    f = _line_to_float(side_line)
    c = _line_to_float(canonical_mag)
    if f is None or c is None:
        return False
    return abs(abs(f) - abs(c)) <= tol


def filter_to_canonical_lines(
    odds_df: pd.DataFrame,
    canonical_lines_df: pd.DataFrame,
    markets: List[str],
) -> pd.DataFrame:
    if odds_df.empty or canonical_lines_df.empty:
        return odds_df

    df = odds_df.copy()
    df = df[df["market_type"].isin(markets)]

    can = canonical_lines_df.set_index(["league", "game", "market_type"])["canonical_line"].to_dict()

    keep_idx = []
    for idx, r in df.iterrows():
        key = (r["league"], r["game"], r["market_type"])
        c = can.get(key, "")
        if r["market_type"] == "moneyline_full_game":
            keep_idx.append(idx)
        elif r["market_type"] == "total_full_game":
            if str(r["line"]) == str(c):
                keep_idx.append(idx)
        elif r["market_type"] == "spread_full_game":
            if _spread_line_matches_canonical(str(r["line"]), str(c)):
                keep_idx.append(idx)

    return df.loc[keep_idx].reset_index(drop=True)


def build_market_anchor_ptrue(
    odds_df_canonical: pd.DataFrame,
    anchor_books: List[str],
) -> pd.DataFrame:
    """Compute market no-vig p_true from sportsbook prices.

    Output rows:
      league, game, market_type, side, line, p_true_mkt, anchor_books_used, hold_avg

    Requires both sides for a given book and line.
    Aggregates across anchor_books when possible; else uses all books.
    """
    if odds_df_canonical.empty:
        return pd.DataFrame(
            columns=[
                "league",
                "game",
                "market_type",
                "side",
                "line",
                "p_true_mkt",
                "anchor_books_used",
                "hold_avg",
            ]
        )

    df = odds_df_canonical.copy()
    df["odds_american"] = pd.to_numeric(df["odds_american"], errors="coerce")
    df = df.dropna(subset=["odds_american"])

    # choose books to use: anchor if present
    if anchor_books:
        used_df = df[df["book"].isin(anchor_books)]
        if used_df.empty:
            used_df = df
    else:
        used_df = df

    # build two-way pairs per (league, game, market, book, line)
    rows = []

    for (league, game, market_type, book, line), g in used_df.groupby(
        ["league", "game", "market_type", "book", "line"], dropna=False
    ):
        if market_type == "moneyline_full_game" or market_type == "spread_full_game":
            # sides are team names
            if len(g) < 2:
                continue
            # pick two distinct sides
            sides = list(g["side"].astype(str))
            if len(set(sides)) < 2:
                continue
            # keep first occurrence per side
            g2 = g.drop_duplicates(subset=["side"], keep="first")
            if len(g2) < 2:
                continue
            a_row = g2.iloc[0]
            b_row = g2.iloc[1]
            p_a = american_to_implied_prob(float(a_row["odds_american"]))
            p_b = american_to_implied_prob(float(b_row["odds_american"]))
            p_an, p_bn, hold = devig_two_way(p_a, p_b)
            rows.append(
                {
                    "league": league,
                    "game": game,
                    "market_type": market_type,
                    "line": str(line),
                    "book": str(book),
                    "side_a": str(a_row["side"]),
                    "p_a": p_an,
                    "side_b": str(b_row["side"]),
                    "p_b": p_bn,
                    "hold": hold,
                }
            )

        elif market_type == "total_full_game":
            if len(g) < 2:
                continue
            g2 = g.drop_duplicates(subset=["side"], keep="first")
            if set(g2["side"].astype(str)) != {"Over", "Under"}:
                continue
            over = g2[g2["side"].astype(str) == "Over"].iloc[0]
            under = g2[g2["side"].astype(str) == "Under"].iloc[0]
            p_o = american_to_implied_prob(float(over["odds_american"]))
            p_u = american_to_implied_prob(float(under["odds_american"]))
            p_on, p_un, hold = devig_two_way(p_o, p_u)
            rows.append(
                {
                    "league": league,
                    "game": game,
                    "market_type": market_type,
                    "line": str(line),
                    "book": str(book),
                    "side_a": "Over",
                    "p_a": p_on,
                    "side_b": "Under",
                    "p_b": p_un,
                    "hold": hold,
                }
            )

    pairs = pd.DataFrame(rows)
    if pairs.empty:
        return pd.DataFrame(
            columns=[
                "league",
                "game",
                "market_type",
                "side",
                "line",
                "p_true_mkt",
                "anchor_books_used",
                "hold_avg",
            ]
        )

    # aggregate across books: average p for each side
    out_rows = []

    for (league, game, market_type, line), grp in pairs.groupby(["league", "game", "market_type", "line"], dropna=False):
        # compute weighted average? V1: simple average
        p_side: Dict[str, List[float]] = {}
        holds: List[float] = []
        books_used: List[str] = []

        for _, r in grp.iterrows():
            books_used.append(str(r["book"]))
            holds.append(float(r["hold"]))
            p_side.setdefault(str(r["side_a"]), []).append(float(r["p_a"]))
            p_side.setdefault(str(r["side_b"]), []).append(float(r["p_b"]))

        hold_avg = float(sum(holds) / len(holds)) if holds else 0.0
        books_used = sorted(list(set(books_used)))

        for side, plist in p_side.items():
            if not plist:
                continue
            out_rows.append(
                {
                    "league": league,
                    "game": game,
                    "market_type": market_type,
                    "side": side,
                    "line": str(line),
                    "p_true_mkt": float(sum(plist) / len(plist)),
                    "anchor_books_used": ",".join(books_used),
                    "hold_avg": hold_avg,
                }
            )

    return pd.DataFrame(out_rows)


# =====================================================
# Manual overrides (p_true deltas) + skips
# =====================================================


def apply_manual_overrides(
    ptrue_df: pd.DataFrame,
    overrides_state: Dict[str, Any],
) -> pd.DataFrame:
    """Apply manual probability overrides.

    Overrides format:
      overrides[key] = {"mode": "delta_pp"|"absolute", "value": float}
        - delta_pp: add (value/100) to p_true
        - absolute: set p_true=value (0..1)

    Skips format:
      skips[key] = true
    """
    if ptrue_df.empty:
        return ptrue_df

    df = ptrue_df.copy()
    overrides = overrides_state.get("overrides", {}) or {}
    skips = overrides_state.get("skips", {}) or {}

    new_p = []
    skip_flag = []

    for _, r in df.iterrows():
        key = model_key(str(r["league"]), str(r["game"]), str(r["market_type"]), str(r["side"]), str(r["line"]))
        if skips.get(key):
            skip_flag.append(True)
        else:
            skip_flag.append(False)

        p = float(r["p_true_mkt"]) if "p_true_mkt" in df.columns else float(r.get("p_true", 0.5))
        ov = overrides.get(key)
        if isinstance(ov, dict):
            mode = ov.get("mode", "delta_pp")
            val = float(ov.get("value", 0.0))
            if mode == "absolute":
                p = val
            else:
                p = p + (val / 100.0)
        p = float(clamp(p, 0.001, 0.999))
        new_p.append(p)

    df["skip"] = skip_flag
    df["p_true_adj"] = new_p
    return df


# =====================================================
# EV board
# =====================================================


def compute_ev_board(
    odds_df_canonical: pd.DataFrame,
    ptrue_base_df: pd.DataFrame,
    model_df: pd.DataFrame,
    overrides_state: Dict[str, Any],
    bankroll: float,
    min_ev_pct: float,
    kelly_cap: float,
    max_age_min: float,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (all_candidates, plays)"""

    if odds_df_canonical.empty:
        return (pd.DataFrame(), pd.DataFrame())

    df = odds_df_canonical.copy()

    # compute age minutes
    now_dt = parse_iso_datetime(now_local_iso()) or datetime.now()

    def age_minutes(ts: str) -> float:
        d = parse_iso_datetime(ts)
        if not d:
            return 0.0
        delta = now_dt - d
        return max(0.0, delta.total_seconds() / 60.0)

    df["age_min"] = df["timestamp"].astype(str).apply(age_minutes)

    # apply max age filter
    df = df[df["age_min"] <= float(max_age_min)].reset_index(drop=True)
    if df.empty:
        return (pd.DataFrame(), pd.DataFrame())

    # p_book
    df["p_book"] = df["odds_american"].astype(float).apply(american_to_implied_prob)

    # base p_true from market
    base = ptrue_base_df.copy() if not ptrue_base_df.empty else pd.DataFrame()
    if base.empty:
        # fallback: use 0.5
        df["p_true"] = 0.5
        df["p_true_source"] = "fallback_0.5"
        df["anchor_books_used"] = ""
        df["hold_avg"] = 0.0
    else:
        base2 = base.rename(columns={"p_true_mkt": "p_true"})
        df = df.merge(
            base2[["league", "game", "market_type", "side", "line", "p_true", "anchor_books_used", "hold_avg"]],
            on=["league", "game", "market_type", "side", "line"],
            how="left",
        )
        df["p_true"] = df["p_true"].fillna(0.5)
        df["p_true_source"] = df["p_true"].apply(lambda _: "mkt_novig")

    # override p_true with user model (uploaded) if present
    if not model_df.empty:
        m = model_df.copy()
        m = m.drop_duplicates(subset=["league", "game", "market_type", "side", "line"], keep="last")
        df = df.merge(
            m[["league", "game", "market_type", "side", "line", "p_true"]].rename(columns={"p_true": "p_true_model"}),
            on=["league", "game", "market_type", "side", "line"],
            how="left",
        )
        has_model = df["p_true_model"].notna()
        df.loc[has_model, "p_true"] = df.loc[has_model, "p_true_model"].astype(float)
        df.loc[has_model, "p_true_source"] = "model_upload"
        df.drop(columns=["p_true_model"], inplace=True)

    # apply manual overrides + skips
    # We apply overrides on top of current df p_true; easiest: construct ptrue table with p_true_mkt
    ptrue_for_override = df[["league", "game", "market_type", "side", "line", "p_true"]].copy()
    ptrue_for_override = ptrue_for_override.rename(columns={"p_true": "p_true_mkt"})
    ptrue_for_override = ptrue_for_override.drop_duplicates(subset=["league", "game", "market_type", "side", "line"], keep="first")
    ptrue_for_override = apply_manual_overrides(ptrue_for_override, overrides_state)

    df = df.merge(
        ptrue_for_override[["league", "game", "market_type", "side", "line", "p_true_adj", "skip"]],
        on=["league", "game", "market_type", "side", "line"],
        how="left",
    )
    df["skip"] = df["skip"].fillna(False)
    df["p_true"] = df["p_true_adj"].fillna(df["p_true"]).astype(float)
    df.drop(columns=["p_true_adj"], inplace=True)

    # EV + Kelly
    df["odds_decimal"] = df["odds_american"].astype(float).apply(american_to_decimal)
    df["ev_pct"] = df.apply(lambda r: ev_pct(float(r["p_true"]), float(r["odds_american"])), axis=1)
    df["kelly_full"] = df.apply(lambda r: kelly_fraction(float(r["p_true"]), float(r["odds_american"])), axis=1)
    df["kelly_half_raw"] = df["kelly_full"] / 2.0
    df["kelly_half"] = df["kelly_half_raw"].apply(lambda x: min(float(x), float(kelly_cap)))
    df["stake_usd"] = df["kelly_half"].apply(lambda f: float(bankroll) * float(f))

    # breaks
    df["p_break_even"] = 1.0 / df["odds_decimal"].astype(float)
    df["edge_pp"] = (df["p_true"] - df["p_break_even"]) * 100.0

    # gating
    df["pass_reason"] = ""
    df.loc[df["skip"] == True, "pass_reason"] = "manual_skip"
    df.loc[df["ev_pct"] < float(min_ev_pct), "pass_reason"] = df.loc[df["ev_pct"] < float(min_ev_pct), "pass_reason"].replace("", "below_min_ev")

    plays = df[(df["pass_reason"] == "") & (df["ev_pct"] >= float(min_ev_pct))].copy()
    plays = plays.sort_values(["ev_pct"], ascending=False).reset_index(drop=True)

    # all candidates
    all_cand = df.sort_values(["league", "game", "market_type", "side", "book"], ascending=True).reset_index(drop=True)

    return (all_cand, plays)


def build_best_entries(plays_df: pd.DataFrame) -> pd.DataFrame:
    if plays_df.empty:
        return plays_df
    # best entry per (league, game, market_type, side, line): max ev_pct
    gcols = ["league", "game", "market_type", "side", "line"]
    idx = plays_df.groupby(gcols)["ev_pct"].idxmax()
    return plays_df.loc[idx].sort_values(["ev_pct"], ascending=False).reset_index(drop=True)


# =====================================================
# Exports
# =====================================================


def export_json_board(
    all_candidates: pd.DataFrame,
    plays: pd.DataFrame,
    best_entries: pd.DataFrame,
    out_path: str,
    meta: Dict[str, Any],
) -> None:
    def df_to_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
        if df is None or df.empty:
            return []
        # ensure native python types
        recs = []
        for r in df.to_dict(orient="records"):
            rr = {}
            for k, v in r.items():
                if pd.isna(v):
                    rr[k] = None
                elif isinstance(v, (pd.Timestamp,)):
                    rr[k] = str(v)
                elif hasattr(v, "item"):
                    try:
                        rr[k] = v.item()
                    except Exception:
                        rr[k] = v
                else:
                    rr[k] = v
            recs.append(rr)
        return recs

    payload = {
        "meta": meta,
        "tables": {
            "best_entries": df_to_records(best_entries),
            "plays": df_to_records(plays),
            "all_candidates": df_to_records(all_candidates),
        },
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def export_compat_csv(best_entries: pd.DataFrame, out_path: str) -> None:
    """Compatibility export: resembles your prior logging schema."""
    if best_entries is None or best_entries.empty:
        # still write headers
        cols = [
            "sport",
            "market_type",
            "game",
            "side",
            "book",
            "odds_american",
            "p_true",
            "p_book",
            "ev_pct",
            "kelly_half",
            "stake_usd",
            "covers_timestamp",
            "covers_age_min",
        ]
        pd.DataFrame(columns=cols).to_csv(out_path, index=False)
        return

    df = best_entries.copy()
    df_out = pd.DataFrame(
        {
            "sport": df["league"],
            "market_type": df["market_type"],
            "game": df["game"],
            "side": df["side"],
            "book": df["book"],
            "odds_american": df["odds_american"],
            "p_true": df["p_true"],
            "p_book": df["p_book"],
            "ev_pct": df["ev_pct"],
            "kelly_half": df["kelly_half"],
            "stake_usd": df["stake_usd"],
            "covers_timestamp": df["timestamp"],
            "covers_age_min": df["age_min"],
        }
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    df_out.to_csv(out_path, index=False)


# =====================================================
# Streamlit UI
# =====================================================


def ui_explain_scripts() -> None:
    with st.expander("What your attached scripts do (and how this app consolidates them)", expanded=False):
        st.markdown(
            """
**Covers scrapers (NFL/NBA/NCAAB/NCAAF/NHL)**
- Each script visits the league odds index on Covers, discovers matchup pages, then parses per-book odds from each matchup.
- Output is a CSV odds-board with schema: `book, league, game, market_type, side, line, odds_american, timestamp`.
- Issue in the older NFL/NCAAF/NHL versions: they *early-returned* per container, so a container with multiple markets could drop other markets.

**TeamRankings scrapers (NBA/NCAAB O/U trends)**
- Scrape a trends table and write a trends CSV. (Useful later to *generate* p_true from trends.)

**Kalshi scripts + sharp money EV engine**
- Dump events/orderbooks, compute exchange fair price, then compare p_true(exchange) vs sportsbook prices to compute EV.

**Pipelines (run_*.py)**
- Orchestrate those steps from the command line.

**This Streamlit app (V1)**
- Consolidates the ingestion + EV/kelly calculations into one interactive UI.
- Uses **Covers as sole odds ingest**.
- Uses **your model upload OR market no-vig** as p_true.
- Applies **manual overrides only**.
- Produces a **single canonical JSON board** + **compatibility CSV**.
            """
        )


def ui_sidebar_settings(defaults: Dict[str, Any]) -> Dict[str, Any]:
    st.sidebar.header("SMB V1")

    leagues = st.sidebar.multiselect(
        "Leagues",
        options=list(LEAGUE_CONFIGS.keys()),
        default=defaults.get("leagues", ["NFL", "NBA", "NCAAB", "NCAAF", "NHL"]),
    )

    markets = st.sidebar.multiselect(
        "Markets",
        options=["moneyline_full_game", "spread_full_game", "total_full_game"],
        default=defaults.get("markets", ["moneyline_full_game", "spread_full_game", "total_full_game"]),
    )

    anchor_books_raw = st.sidebar.text_input(
        "Anchor books (comma-separated) for no-vig consensus",
        value=defaults.get("anchor_books", "draftkings,fanduel"),
        help="Used to build the market no-vig anchor when your own model is not provided.",
    )
    anchor_books = [x.strip() for x in anchor_books_raw.split(",") if x.strip()]

    bankroll = float(
        st.sidebar.number_input(
            "Bankroll ($)",
            min_value=0.0,
            value=float(defaults.get("bankroll", 10000.0)),
            step=100.0,
        )
    )

    min_ev_pct = float(
        st.sidebar.number_input(
            "Min EV% (gate)",
            min_value=-50.0,
            value=float(defaults.get("min_ev_pct", 1.5)),
            step=0.1,
        )
    )

    kelly_cap = float(
        st.sidebar.number_input(
            "Half-Kelly cap (fraction of bankroll)",
            min_value=0.0,
            max_value=0.05,
            value=float(defaults.get("kelly_cap", 0.0075)),
            step=0.0005,
            format="%.4f",
        )
    )

    max_age_min = float(
        st.sidebar.number_input(
            "Max odds age (minutes)",
            min_value=0.0,
            value=float(defaults.get("max_age_min", 60.0)),
            step=5.0,
        )
    )

    max_games = int(
        st.sidebar.number_input(
            "Max games per league to scrape",
            min_value=1,
            max_value=250,
            value=int(defaults.get("max_games", 60)),
            step=5,
        )
    )

    sleep_s = float(
        st.sidebar.number_input(
            "Sleep between matchup pages (seconds)",
            min_value=0.0,
            max_value=10.0,
            value=float(defaults.get("sleep_s", 1.0)),
            step=0.2,
        )
    )

    return {
        "leagues": leagues,
        "markets": markets,
        "anchor_books": anchor_books,
        "bankroll": bankroll,
        "min_ev_pct": min_ev_pct,
        "kelly_cap": kelly_cap,
        "max_age_min": max_age_min,
        "max_games": max_games,
        "sleep_s": sleep_s,
    }




def ui_clv_logger(odds_df: pd.DataFrame, leagues: List[str]) -> None:
    st.subheader("CLV Logger")

    ensure_clv_log_exists()
    log_df = load_clv_log()

    # Basic running stats (optional but useful for daily tracking)
    if not log_df.empty and "result" in log_df.columns:
        w = int((log_df["result"] == "W").sum())
        l = int((log_df["result"] == "L").sum())
        p = int((log_df["result"] == "P").sum())
        avg_clv = float(pd.to_numeric(log_df["clv_score_pct"], errors="coerce").dropna().mean()) if "clv_score_pct" in log_df.columns else float("nan")
        c1, c2 = st.columns(2)
        with c1:
            st.write(f"Record: **{w}-{l}-{p}**")
        with c2:
            if not (avg_clv != avg_clv):  # NaN check
                st.write(f"Avg CLV% score: **{avg_clv:.2f}**")
            else:
                st.write("Avg CLV% score: **—**")

    # Build options from the scraped odds (so the user is selecting, not typing)
    leagues_from_odds: List[str] = []
    try:
        if not odds_df.empty and "league" in odds_df.columns:
            leagues_from_odds = sorted([x for x in odds_df["league"].dropna().unique().tolist() if str(x).strip()])
    except Exception:
        leagues_from_odds = []

    league_options = sorted(set([str(x) for x in (leagues_from_odds or leagues) if str(x).strip()]))

    bet_type_to_market = {
        "ML": "moneyline_full_game",
        "SPREAD": "spread_full_game",
        "TOTAL": "total_full_game",
    }

    st.caption("Enter your **entry odds** and the **closing odds** for the same side. CLV% score is auto-calculated from implied probabilities.")

    with st.form("clv_logger_form", clear_on_submit=True):
        league = st.selectbox("League", options=["-- Select --"] + league_options, index=0)
        bet_type = st.selectbox("Bet Type", options=["-- Select --", "ML", "TOTAL", "SPREAD"], index=0)

        side_options: List[str] = []
        if league != "-- Select --" and bet_type in bet_type_to_market and not odds_df.empty:
            try:
                mt = bet_type_to_market[bet_type]
                df2 = odds_df.copy()
                if "league" in df2.columns:
                    df2 = df2[df2["league"].astype(str) == str(league)]
                if "market_type" in df2.columns:
                    df2 = df2[df2["market_type"].astype(str) == mt]
                if "side" in df2.columns:
                    side_options = sorted([str(x) for x in df2["side"].dropna().unique().tolist() if str(x).strip()])
            except Exception:
                side_options = []

        side = st.selectbox("Side/Team", options=["-- Select --"] + side_options, index=0)

        odds_entry = st.number_input("ODDS (American, entry)", value=0, step=1, help="Example: -110 or +150")
        odds_close = st.number_input("CLV (Closing odds, American)", value=0, step=1, help="Closing odds for the same side, in American format")

        result = st.selectbox("RESULT", options=["-- Select --", "W", "L", "P", "N/A"], index=0)

        submitted = st.form_submit_button("Add to CLV Log")

    if submitted:
        errors: List[str] = []
        if league == "-- Select --":
            errors.append("League is required.")
        if bet_type not in bet_type_to_market:
            errors.append("Bet Type is required.")
        if side == "-- Select --":
            errors.append("Side/Team is required.")
        if int(odds_entry) == 0:
            errors.append("ODDS (entry) must be a non-zero American odds number.")
        if int(odds_close) == 0:
            errors.append("CLV (closing odds) must be a non-zero American odds number.")
        if result == "-- Select --":
            errors.append("RESULT is required.")

        if errors:
            st.error(" ".join(errors))
        else:
            metrics = compute_clv_metrics(float(odds_entry), float(odds_close))
            row = {
                "logged_at": now_local_iso(),
                "league": str(league),
                "side": str(side),
                "bet_type": str(bet_type),
                "odds_entry_american": int(odds_entry),
                "odds_close_american": int(odds_close),
                "clv_american": float(metrics["clv_american"]),
                "clv_pp": float(metrics["clv_pp"]),
                "clv_score_pct": float(metrics["clv_score_pct"]),
                "result": str(result),
            }
            append_clv_log_row(row)

            st.success(
                f"Logged. CLV% score = {row['clv_score_pct']:.2f} (CLV_american = {row['clv_american']:+.0f})."
            )
            log_df = load_clv_log()

    st.divider()
    st.write("**CLV Log (append-only CSV)**")
    st.dataframe(log_df, use_container_width=True)

    try:
        csv_bytes = log_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download CLV Log CSV",
            data=csv_bytes,
            file_name="clv_log.csv",
            mime="text/csv",
        )
        st.caption(f"Stored at: {clv_log_path()}")
    except Exception:
        pass


def ui_scrape(leagues: List[str], max_games: int, sleep_s: float) -> None:
    st.subheader("1) Scrape odds from Covers")

    # Show prior-run debug (persists across reruns)
    if st.session_state.get("scrape_notice"):
        st.success(st.session_state.get("scrape_notice"))
        with st.expander("Scrape debug (per league)", expanded=False):
            dbg = st.session_state.get("scrape_debug") or {}
            if dbg:
                st.json(dbg)
            else:
                st.write("(no debug)")

    cols = st.columns([1, 1, 2])
    with cols[0]:
        do_scrape = st.button("Scrape now", type="primary")
    with cols[1]:
        do_refresh = st.button("Reload from disk")

    if do_scrape:
        # reset debug for this run
        SCRAPE_DEBUG.clear()

        progress = st.progress(0)
        status = st.empty()

        written = {}
        for i, lg in enumerate(leagues):
            status.write(f"Scraping {lg}...")
            rows = scrape_covers_league(lg, max_games=max_games, sleep_s=sleep_s)
            write_odds_csv(rows, odds_csv_path(lg))
            written[lg] = len(rows)
            progress.progress(int(((i + 1) / max(1, len(leagues))) * 100))

        # persist debug + notice and rerun so the app reloads odds from disk
        st.session_state["scrape_debug"] = dict(SCRAPE_DEBUG)
        st.session_state["scrape_notice"] = f"Scrape complete at {now_local_iso()}. Rows written: {written}"
        st.session_state["scrape_completed"] = True
        st.session_state["scrape_completed_at"] = now_local_iso()
        st.rerun()

    if do_refresh:
        st.rerun()
def ui_model_upload() -> None:
    st.subheader("2) Optional: upload your own model predictions (p_true)")
    st.markdown(
        """
Upload a CSV with columns:
- `league, game, market_type, side, line, p_true`

Rules:
- `p_true` is 0..1
- `game` must match Covers format: `Away @ Home`
- `market_type` is one of: `moneyline_full_game`, `spread_full_game`, `total_full_game`
- `line` must match the canonical line used (ML / exact total / exact spread sign for that side)

If you upload this, it overrides market no-vig p_true for matching rows.
        """
    )

    up = st.file_uploader("Upload model_predictions.csv", type=["csv"], accept_multiple_files=False)
    if up is not None:
        content = up.getvalue()
        with open(model_upload_path(), "wb") as f:
            f.write(content)
        st.success("Saved model predictions.")


def ui_manual_overrides(odds_df: pd.DataFrame, canonical_lines_df: pd.DataFrame) -> None:
    st.subheader("3) Manual overrides (p_true) + manual skips")
    state = load_overrides()

    if odds_df.empty:
        st.info("No odds loaded yet. Scrape first.")
        return

    # Build a list of canonical markets for selection
    can = canonical_lines_df.copy()
    if can.empty:
        st.info("Canonical lines not available yet.")
        return

    can = can.sort_values(["league", "game", "market_type"])

    league = st.selectbox("League", options=sorted(can["league"].unique().tolist()))
    g1 = can[can["league"] == league]

    game = st.selectbox("Game", options=sorted(g1["game"].unique().tolist()))
    g2 = g1[g1["game"] == game]

    market_type = st.selectbox("Market", options=sorted(g2["market_type"].unique().tolist()))
    canonical_line = g2[g2["market_type"] == market_type]["canonical_line"].iloc[0]

    # Determine sides for this market
    dfm = odds_df[(odds_df["league"] == league) & (odds_df["game"] == game) & (odds_df["market_type"] == market_type)].copy()

    if market_type == "total_full_game":
        sides = ["Over", "Under"]
        # for totals, line should match canonical
        dfm = dfm[dfm["line"].astype(str) == str(canonical_line)]
    elif market_type == "spread_full_game":
        # sides are team names
        sides = sorted(dfm["side"].astype(str).unique().tolist())
        # filter to canonical magnitude
        dfm = dfm[dfm["line"].apply(lambda x: _spread_line_matches_canonical(str(x), str(canonical_line)))]
    else:
        sides = sorted(dfm["side"].astype(str).unique().tolist())
        canonical_line = "ML"

    if not sides:
        st.warning("No sides found for this selection.")
        return

    side = st.selectbox("Side", options=sides)

    # For spread, keep side-specific sign line
    line_for_key = str(canonical_line)
    if market_type == "spread_full_game":
        # pick the side's line as shown in odds
        # if multiple books disagree on sign/line, take the first.
        sub = dfm[dfm["side"].astype(str) == side]
        if not sub.empty:
            line_for_key = str(sub.iloc[0]["line"])

    key = model_key(league, game, market_type, side, line_for_key)

    existing_override = (state.get("overrides", {}) or {}).get(key)
    existing_skip = bool((state.get("skips", {}) or {}).get(key))

    st.markdown(f"**Key:** `{key}`")

    c1, c2, c3 = st.columns([1, 1, 2])

    with c1:
        skip = st.checkbox("Skip this side", value=existing_skip)
    with c2:
        mode = st.selectbox(
            "Override mode",
            options=["delta_pp", "absolute"],
            index=0 if not existing_override or existing_override.get("mode", "delta_pp") == "delta_pp" else 1,
            help="delta_pp adds percentage points to p_true; absolute sets p_true directly.",
        )
    with c3:
        default_val = 0.0
        if existing_override:
            try:
                default_val = float(existing_override.get("value", 0.0))
            except Exception:
                default_val = 0.0
        if mode == "delta_pp":
            val = st.number_input("Value (percentage points)", value=float(default_val), step=0.1)
        else:
            val = st.number_input("Value (0..1)", value=float(default_val), step=0.01, min_value=0.0, max_value=1.0)

    if st.button("Save override"):
        state.setdefault("skips", {})
        state.setdefault("overrides", {})

        if skip:
            state["skips"][key] = True
        else:
            state["skips"].pop(key, None)

        # if user sets a non-zero delta or any absolute, store it; if delta==0 remove
        if mode == "delta_pp" and abs(float(val)) < 1e-12:
            state["overrides"].pop(key, None)
        else:
            state["overrides"][key] = {"mode": mode, "value": float(val)}

        save_overrides(state)
        st.success("Saved.")

    # Show current overrides table
    with st.expander("Current overrides / skips", expanded=False):
        o = state.get("overrides", {}) or {}
        s = state.get("skips", {}) or {}
        rows = []
        for k, v in o.items():
            rows.append({"type": "override", "key": k, "mode": v.get("mode"), "value": v.get("value")})
        for k in s.keys():
            rows.append({"type": "skip", "key": k, "mode": "", "value": ""})
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            st.write("(none)")


def ui_ev_board(
    odds_df: pd.DataFrame,
    settings: Dict[str, Any],
) -> None:
    st.subheader("4) EV board")

    if odds_df.empty:
        st.info("No odds loaded yet. Scrape first.")
        return

    leagues = settings["leagues"]
    markets = settings["markets"]
    anchor_books = settings["anchor_books"]

    # canonical lines
    canonical_lines_df = build_canonical_lines(odds_df, anchor_books=anchor_books, markets=markets)
    odds_can = filter_to_canonical_lines(odds_df, canonical_lines_df, markets=markets)

    # market anchor p_true
    ptrue_mkt_df = build_market_anchor_ptrue(odds_can, anchor_books=anchor_books)

    # model upload
    model_df = read_model_csv(model_upload_path())

    # overrides
    overrides_state = load_overrides()

    all_cand, plays = compute_ev_board(
        odds_df_canonical=odds_can,
        ptrue_base_df=ptrue_mkt_df,
        model_df=model_df,
        overrides_state=overrides_state,
        bankroll=settings["bankroll"],
        min_ev_pct=settings["min_ev_pct"],
        kelly_cap=settings["kelly_cap"],
        max_age_min=settings["max_age_min"],
    )

    best = build_best_entries(plays)

    st.markdown("**Best entries (one per side) — sorted by EV%**")
    if best.empty:
        st.warning("No +EV plays that pass the current gates.")
    else:
        show_cols = [
            "league",
            "game",
            "market_type",
            "side",
            "line",
            "book",
            "odds_american",
            "p_true",
            "p_book",
            "ev_pct",
            "edge_pp",
            "kelly_half",
            "stake_usd",
            "timestamp",
            "age_min",
            "p_true_source",
            "anchor_books_used",
            "hold_avg",
        ]
        st.dataframe(best[show_cols], use_container_width=True)

    with st.expander("All candidates (including fails)", expanded=False):
        if all_cand.empty:
            st.write("(none)")
        else:
            show_cols2 = [
                "league",
                "game",
                "market_type",
                "side",
                "line",
                "book",
                "odds_american",
                "p_true",
                "p_book",
                "ev_pct",
                "pass_reason",
                "timestamp",
                "age_min",
            ]
            st.dataframe(all_cand[show_cols2], use_container_width=True)

    # export section
    st.subheader("5) Export")
    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        do_export = st.button("Export board")
    with c2:
        export_tag = st.text_input("Export tag", value=datetime.now().strftime("%Y%m%d_%H%M%S"))

    if do_export:
        meta = {
            "generated_at": now_local_iso(),
            "leagues": leagues,
            "markets": markets,
            "anchor_books": anchor_books,
            "bankroll": settings["bankroll"],
            "min_ev_pct": settings["min_ev_pct"],
            "kelly_cap": settings["kelly_cap"],
            "max_age_min": settings["max_age_min"],
        }
        json_out = os.path.join(EXPORT_DIR, f"ev_board_{export_tag}.json")
        compat_out = os.path.join(EXPORT_DIR, f"ev_board_{export_tag}_compat.csv")

        export_json_board(all_cand, plays, best, json_out, meta)
        export_compat_csv(best, compat_out)

        st.success("Exported.")
        st.write(f"JSON: {json_out}")
        st.write(f"Compat CSV: {compat_out}")

        # offer downloads
        with open(json_out, "rb") as f:
            st.download_button("Download JSON", f, file_name=os.path.basename(json_out))
        with open(compat_out, "rb") as f:
            st.download_button("Download Compat CSV", f, file_name=os.path.basename(compat_out))


def ui_data_overview(odds_df: pd.DataFrame) -> None:
    st.subheader("Data overview")
    if odds_df.empty:
        st.write("No data loaded.")
        return

    st.write(f"Rows: {len(odds_df):,}")

    # by league
    st.markdown("**Rows by league**")
    st.dataframe(odds_df.groupby("league").size().reset_index(name="rows"), use_container_width=True)

    st.markdown("**Rows by book**")
    st.dataframe(odds_df.groupby("book").size().reset_index(name="rows").sort_values("rows", ascending=False), use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="SMB V1", layout="wide")

    ui_explain_scripts()

    defaults = load_settings()
    settings = ui_sidebar_settings(defaults)

    # persist settings
    save_settings({
        "leagues": settings["leagues"],
        "markets": settings["markets"],
        "anchor_books": ",".join(settings["anchor_books"]),
        "bankroll": settings["bankroll"],
        "min_ev_pct": settings["min_ev_pct"],
        "kelly_cap": settings["kelly_cap"],
        "max_age_min": settings["max_age_min"],
        "max_games": settings["max_games"],
        "sleep_s": settings["sleep_s"],
    })

    # load odds
    odds_df = load_all_odds(settings["leagues"]) if settings["leagues"] else pd.DataFrame()

    # Mark scrape as completed if odds are present (persists across reruns)
    try:
        if not odds_df.empty:
            st.session_state["scrape_completed"] = True
    except Exception:
        pass

    tabs = st.tabs([
        "Scrape",
        "Model Upload",
        "Manual Overrides",
        "EV Board",
        "Data",
    ])

    with tabs[0]:
        ui_scrape(settings["leagues"], max_games=settings["max_games"], sleep_s=settings["sleep_s"])
        st.caption(f"Files written under: {DATA_DIR}")

        # CLV Logger button (enabled only when a scrape has produced odds on disk)
        scrape_has_files = False
        try:
            scrape_has_files = any(os.path.exists(odds_csv_path(lg)) for lg in (settings["leagues"] or []))
        except Exception:
            scrape_has_files = False

        scrape_ready = bool(st.session_state.get("scrape_completed")) or scrape_has_files or (not odds_df.empty)

        open_logger = st.button("Open CLV Logger", disabled=not scrape_ready)
        if open_logger:
            st.session_state["show_clv_logger"] = True

        if st.session_state.get("show_clv_logger") and scrape_ready:
            ui_clv_logger(odds_df, settings["leagues"] or [])

    with tabs[1]:
        ui_model_upload()
        if os.path.exists(model_upload_path()):
            st.caption(f"Saved to: {model_upload_path()}")
            md = read_model_csv(model_upload_path())
            st.write(f"Rows in model file: {len(md):,}")
            st.dataframe(md.head(50), use_container_width=True)

    with tabs[2]:
        canonical_lines_df = build_canonical_lines(odds_df, settings["anchor_books"], settings["markets"]) if not odds_df.empty else pd.DataFrame()
        ui_manual_overrides(odds_df, canonical_lines_df)
        st.caption(f"Overrides stored at: {overrides_path()}")

    with tabs[3]:
        ui_ev_board(odds_df, settings)

    with tabs[4]:
        ui_data_overview(odds_df)


if __name__ == "__main__":
    main()
