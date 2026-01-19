#!/usr/bin/env python3
"""smb_streamlit_app_v1_2.py

Sports Model Bot (SMB) - Streamlit App (V1.2)

Design goals (V1.2)
- One entrypoint (this file) that replaces the many one-off scripts.
- Covers as the sole odds ingest.
- Leagues: NFL, NBA, NCAAB, NCAAF, NHL
- Markets: moneyline, spread, total (full game)
- p_true source: (1) your uploaded model predictions OR (2) market no-vig consensus.
- Manual overrides only (adjust p_true or skip markets).
- Canonical output + compatibility outputs.

Run:
  python -m pip install -U streamlit requests beautifulsoup4 pandas python-dateutil
  streamlit run smb_streamlit_app_v1_2.py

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



def _get_et_tz():
    """Best-effort US/Eastern timezone handle."""
    try:
        from zoneinfo import ZoneInfo  # type: ignore

        return ("zoneinfo", ZoneInfo("America/New_York"))
    except Exception:
        pass

    try:
        from backports.zoneinfo import ZoneInfo  # type: ignore

        return ("backports.zoneinfo", ZoneInfo("America/New_York"))
    except Exception:
        pass

    try:
        import pytz  # type: ignore

        return ("pytz", pytz.timezone("America/New_York"))
    except Exception:
        return ("naive", None)


ET_MODE, ET_TZ = _get_et_tz()

def now_local_dt() -> datetime:
    """Return best-effort Chicago-local datetime (aware if possible)."""
    if CHICAGO_TZ is None:
        return datetime.now()
    try:
        return datetime.now(CHICAGO_TZ)  # type: ignore[arg-type]
    except Exception:
        try:
            dt = datetime.now()
            # pytz localize
            if hasattr(CHICAGO_TZ, 'localize'):
                dt = CHICAGO_TZ.localize(dt)  # type: ignore[attr-defined]
            return dt
        except Exception:
            return datetime.now()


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


def dt_to_local_naive(dt: datetime) -> datetime:
    """Convert a datetime to Chicago-local *naive* for safe date/started comparisons.

    - If dt is timezone-aware, convert to America/Chicago when possible, then drop tzinfo.
    - If dt is naive, treat it as already-local and return as-is.
    """
    try:
        if dt.tzinfo is not None and CHICAGO_TZ is not None:
            try:
                dt = dt.astimezone(CHICAGO_TZ)  # type: ignore[arg-type]
            except Exception:
                pass
        return dt.replace(tzinfo=None)
    except Exception:
        return dt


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

BOOK_SLUG_RE = re.compile(r"/sportsbooks/(?P<slug>[a-z0-9-]+)\.(?:svg|png|webp)", re.IGNORECASE)

# Total: "o46.5 -110" | "u 46.5 -110" | "O 46.5 -110"
TOTAL_TOKEN_RE = re.compile(
    r"^(?P<ou>[ouOU])\s*(?P<total>\d+(?:\.\d+)?)\s+(?P<odds>[-+]\d+|EVEN)$",
    re.IGNORECASE,
)

# Spread: "+3.5 -110" | "-1.5 -105" | "PK -110"
SPREAD_TOKEN_RE = re.compile(
    r"^(?P<line>(?:PK|[+-]?\d+(?:\.\d+)?))\s+(?P<odds>[-+]\d+|EVEN)$",
    re.IGNORECASE,
)

# ML: "+120" | "-140" | "EVEN"
ML_TOKEN_RE = re.compile(r"^(?P<odds>[-+]\d+|EVEN)$", re.IGNORECASE)

HEADER_AWAY_HOME_RE = re.compile(r"^(?P<away>.+?)\s+@\s+(?P<home>.+?)\s+Odds\b", re.IGNORECASE)
TITLE_VS_RE = re.compile(r"^(?P<a>.+?)\s+vs\s+(?P<b>.+?)\s+Odds\b", re.IGNORECASE)

# Best-effort start time parsing from matchup page text
START_TIME_RE = re.compile(
    r"\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)?\s*\w{3,9}\s+\d{1,2},\s+\d{4}\s+\d{1,2}:\d{2}\s*(?:AM|PM)(?:\s*(?:ET|EST|EDT))?\b",
    re.IGNORECASE,
)


ISO_DT_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})\b"
)
STARTDATE_RE = re.compile(r'"startDate"\s*:\s*"([^"]+)"', re.IGNORECASE)
MDY_SLASH_RE = re.compile(r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\s+\d{1,2}:\d{2}\s*(?:AM|PM)\b", re.IGNORECASE)
MONTH_DAY_TIME_FLEX_RE = re.compile(
    r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2}(?:,\s*\d{4})?\s*[^0-9A-Za-z]{0,5}\d{1,2}:\d{2}\s*(?:AM|PM)(?:\s*(?:ET|EST|EDT))?\b",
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



@dataclass(frozen=True)
class MatchupRef:
    odds_url: str
    start_time_local_iso: str  # best-effort local (America/Chicago) ISO if known
    status: str  # scheduled | live | final | unknown


# Covers odds index pages show a "Time (ET)" column with rows like:
#   "Today, 15:00"  (24h)
#   "Today, 3:00 PM" (12h)
#   "FINAL" / "LIVE"
_IDX_TIME_RE = re.compile(
    r"\b(?P<label>Today|Tomorrow|Mon|Tue|Wed|Thu|Fri|Sat|Sun),?\s*(?P<h>\d{1,2}):(?P<m>\d{2})(?:\s*(?P<ampm>AM|PM))?\b",
    re.IGNORECASE,
)

# Month-day time fallback (if Covers uses explicit dates)
_MONTH_TIME_RE = re.compile(
    r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2},\s*\d{1,2}:\d{2}\s*(?:AM|PM)\b",
    re.IGNORECASE,
)


def _to_local_from_et(dt_et: datetime) -> datetime:
    """Convert an ET datetime to Chicago local as best-effort."""
    if ET_TZ is None or CHICAGO_TZ is None:
        return dt_et
    try:
        # zoneinfo/backports
        if dt_et.tzinfo is None:
            dt_et = dt_et.replace(tzinfo=ET_TZ)  # type: ignore[arg-type]
        return dt_et.astimezone(CHICAGO_TZ)  # type: ignore[arg-type]
    except Exception:
        try:
            # pytz
            if hasattr(ET_TZ, 'localize') and dt_et.tzinfo is None:
                dt_et = ET_TZ.localize(dt_et)  # type: ignore[attr-defined]
            return dt_et.astimezone(CHICAGO_TZ)  # type: ignore[arg-type]
        except Exception:
            return dt_et


def _next_weekday(d: datetime, target_weekday: int) -> datetime:
    delta = (target_weekday - d.weekday()) % 7
    return d + timedelta(days=delta)


def _parse_index_row_start_time(row_text: str) -> tuple:
    """Parse a Covers odds-index row text -> (start_time_local_iso, status)."""
    t = _clean(row_text)
    up = t.upper()
    if 'FINAL' in up:
        return ('', 'final')
    if 'LIVE' in up:
        return ('', 'live')

    m = _IDX_TIME_RE.search(t)
    if m:
        label = m.group('label').lower()
        h = int(m.group('h'))
        minute = int(m.group('m'))
        ampm = (m.group('ampm') or '').upper().strip()
        if ampm:
            if h == 12:
                h = 0
            if ampm == 'PM':
                h += 12

        # Use "now" in ET as the base date for Today/Tomorrow/weekday labels.
        now_et = datetime.now() if ET_TZ is None else datetime.now(ET_TZ).replace(tzinfo=None)
        base_date = now_et.date()

        if label == 'today':
            d = base_date
        elif label == 'tomorrow':
            d = (now_et + timedelta(days=1)).date()
        else:
            wd_map = {'mon': 0, 'tue': 1, 'wed': 2, 'thu': 3, 'fri': 4, 'sat': 5, 'sun': 6}
            wd = wd_map.get(label[:3], now_et.weekday())
            d = _next_weekday(now_et, wd).date()

        dt_et = datetime(d.year, d.month, d.day, h, minute, 0)
        dt_local = _to_local_from_et(dt_et)
        return (dt_local.replace(microsecond=0).isoformat(), 'scheduled')

    # fallback: explicit month/day time
    m2 = _MONTH_TIME_RE.search(t)
    if m2:
        try:
            now_et = datetime.now() if ET_TZ is None else datetime.now(ET_TZ).replace(tzinfo=None)
            # parse without year, then inject current year
            dt_guess = dtparser.parse(m2.group(0), default=now_et)
            # dt_guess is naive; assume ET
            dt_et = dt_guess.replace(year=now_et.year)
            dt_local = _to_local_from_et(dt_et)
            return (dt_local.replace(microsecond=0).isoformat(), 'scheduled')
        except Exception:
            pass

    return ('', 'unknown')


def discover_matchups(session: requests.Session, cfg: LeagueConfig, max_games: int = 200) -> List[MatchupRef]:
    """Discover matchup odds URLs from the Covers league odds index page.

    IMPORTANT: We only accept anchors whose visible text is 'Matchup'. This avoids pulling in
    old matchup links from other page areas.
    """
    html = safe_get(session, cfg.odds_index_url)
    soup = BeautifulSoup(html, 'html.parser')

    seen: set = set()
    out: List[MatchupRef] = []

    for a in soup.find_all('a', href=True):
        txt_anchor = _clean(a.get_text(' ', strip=True)).lower()
        if 'matchup' not in txt_anchor:
            continue
        href = a.get('href') or ''
        m = cfg.matchup_base_re.search(href)
        if not m:
            continue
        base = m.group(0)
        odds_url = f"{COVERS_BASE}{base}/odds"
        if odds_url in seen:
            continue

        row_txt = ''
        node = a
        for _ in range(12):
            if not getattr(node, 'parent', None):
                break
            node = node.parent
            if not node:
                break
            txt = _clean(node.get_text(' ', strip=True))
            if _IDX_TIME_RE.search(txt) or _MONTH_TIME_RE.search(txt) or ('FINAL' in txt.upper()) or ('LIVE' in txt.upper()):
                row_txt = txt
                break

        start_iso, status = _parse_index_row_start_time(row_txt)
        out.append(MatchupRef(odds_url=odds_url, start_time_local_iso=start_iso, status=status))
        seen.add(odds_url)

        if len(out) >= max_games:
            break

    return out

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
    return " ".join((text or "").replace("\xa0", " ").split()).strip()


def fmt_signed(x: float) -> str:
    return f"+{x:g}" if x >= 0 else f"{x:g}"


def fmt_total(x: float) -> str:
    return f"{x:g}"


def safe_get(session: requests.Session, url: str) -> str:
    r = session.get(url, headers=DEFAULT_HEADERS, timeout=REQUEST_TIMEOUT_S)
    r.raise_for_status()
    return r.text


def discover_matchup_urls(session: requests.Session, cfg: LeagueConfig, max_games: int = 200) -> List[str]:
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
    """Best-effort extraction of game start time (convert ET -> America/Chicago).

    Covers markup varies by league. This function tries multiple sources, in order:

    1) <time datetime="..."> attributes (often ISO with offset)
    2) JSON-LD (application/ld+json) with startDate
    3) Embedded scripts containing "startDate": "..."
    4) ISO datetime tokens in raw HTML
    5) Visible text patterns (month/day/time, Today, etc.)

    Returns ISO string (local time) or empty string.
    """

    def _to_local_iso(dt_obj: datetime) -> str:
        if dt_obj.tzinfo is not None and CHICAGO_TZ is not None:
            try:
                dt_obj = dt_obj.astimezone(CHICAGO_TZ)  # type: ignore[arg-type]
            except Exception:
                pass
            return dt_obj.replace(microsecond=0).isoformat()

        # naive -> assume ET
        if dt_obj.tzinfo is None:
            dt_local = _to_local_from_et(dt_obj)
            return dt_local.replace(microsecond=0).isoformat()

        return dt_obj.replace(microsecond=0).isoformat()

    def _parse_raw_token(raw: str) -> str:
        raw2 = re.sub(r"\b(ET|EST|EDT)\b", "", raw, flags=re.IGNORECASE).strip()
        # default date context (ET) for missing year
        if ET_TZ is None:
            now_et = datetime.now()
        else:
            try:
                now_et = datetime.now(ET_TZ)  # type: ignore[arg-type]
            except Exception:
                now_et = datetime.now()
        default = now_et.replace(tzinfo=None)
        try:
            dt_guess = dtparser.parse(raw2, default=default)
        except Exception:
            return ""

        # If year missing, dateutil uses default year; keep it.
        return _to_local_iso(dt_guess)

    # 1) <time datetime="...">
    try:
        for t in soup.find_all('time'):
            dt_attr = t.get('datetime') if hasattr(t, 'get') else None
            if not dt_attr:
                continue
            try:
                dt_obj = dtparser.parse(str(dt_attr))
                iso = _to_local_iso(dt_obj)
                if iso:
                    return iso
            except Exception:
                continue
    except Exception:
        pass

    raw_html = ""
    try:
        raw_html = str(soup)
    except Exception:
        raw_html = ""

    # 2) JSON-LD with startDate
    try:
        for s in soup.find_all('script', attrs={'type': re.compile(r'ld\+json', re.IGNORECASE)}):
            data = s.string or ""
            if not data:
                continue
            try:
                import json
                obj = json.loads(data)
            except Exception:
                continue

            def _walk(o):
                if isinstance(o, dict):
                    if 'startDate' in o and isinstance(o['startDate'], str):
                        yield o['startDate']
                    for v in o.values():
                        yield from _walk(v)
                elif isinstance(o, list):
                    for it in o:
                        yield from _walk(it)

            for sd in _walk(obj):
                iso = _parse_raw_token(sd)
                if iso:
                    return iso
    except Exception:
        pass

    # 3) startDate in scripts/html
    try:
        m = STARTDATE_RE.search(raw_html)
        if m:
            iso = _parse_raw_token(m.group(1))
            if iso:
                return iso
    except Exception:
        pass

    # 4) ISO datetime tokens in raw HTML
    try:
        m = ISO_DT_RE.search(raw_html)
        if m:
            iso = _parse_raw_token(m.group(0))
            if iso:
                return iso
    except Exception:
        pass

    # 5) Visible text patterns
    text = ""
    try:
        text = _clean(soup.get_text(" ", strip=True))
    except Exception:
        text = ""

    # Strongest month-day-year-time pattern
    try:
        m = START_TIME_RE.search(text)
        if m:
            iso = _parse_raw_token(m.group(0))
            if iso:
                return iso
    except Exception:
        pass

    # Flexible month day + time (year optional, punctuation flexible)
    try:
        m = MONTH_DAY_TIME_FLEX_RE.search(text)
        if m:
            iso = _parse_raw_token(m.group(0))
            if iso:
                return iso
    except Exception:
        pass

    # Original short month pattern (year usually missing)
    try:
        m2 = _MONTH_TIME_RE.search(text)
        if m2:
            iso = _parse_raw_token(m2.group(0))
            if iso:
                return iso
    except Exception:
        pass

    # Numeric date/time fallback (e.g., 1/18/2026 7:00 PM)
    try:
        m3 = MDY_SLASH_RE.search(text)
        if m3:
            iso = _parse_raw_token(m3.group(0))
            if iso:
                return iso
    except Exception:
        pass

    return ""



def find_sportsbook_containers(soup: BeautifulSoup) -> List[Any]:
    """Return a list of containers (DOM nodes) that represent a single sportsbook row."""
    containers: List[Any] = []
    seen_ids: set = set()

    for img in soup.find_all("img", src=True):
        src = img.get("src") or ""
        if "/sportsbooks/" not in src:
            continue

        # find a stable parent container
        # Covers pages often wrap sportsbook odds row in a "div". We'll climb a few levels.
        parent = img
        for _ in range(6):
            if not parent:
                break
            parent = parent.parent
            if not parent:
                break
            # heuristic: container includes multiple anchors (odds)
            if parent.find_all("a") and len(parent.find_all("a")) >= 2:
                cid = id(parent)
                if cid not in seen_ids:
                    seen_ids.add(cid)
                    containers.append(parent)
                break

    return containers


def extract_book_from_container(container: Any) -> Optional[str]:
    # prefer sportsbook logo image
    for img in container.find_all("img", src=True):
        src = img.get("src") or ""
        m = BOOK_SLUG_RE.search(src)
        if m:
            return normalize_book_slug(m.group("slug"))
    return None


def extract_text_tokens(container: Any) -> List[str]:
    tokens: List[str] = []
    for a in container.find_all("a"):
        t = _clean(a.get_text(" ", strip=True))
        if t:
            tokens.append(t)

    if not tokens:
        # fall back to container text
        t2 = _clean(container.get_text(" ", strip=True))
        if t2:
            tokens = [t2]

    # de-duplicate while preserving order
    out: List[str] = []
    seen: set = set()
    for t in tokens:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def parse_market_rows_from_container(
    container: Any,
    league: str,
    game: str,
    away: str,
    home: str,
    ts: str,
    start_time: str,
) -> List[OddsRow]:
    """Parse a sportsbook row container into 0..6 OddsRow (ML 2 + spread 2 + total 2).

    Unlike your older league scrapers, this version DOES NOT early-return.
    It extracts all market types present in the same container.
    """

    book = extract_book_from_container(container)
    if not book:
        return []

    tokens = extract_text_tokens(container)

    out: List[OddsRow] = []

    # ---- totals ----
    total_matches: List[Tuple[str, float, int]] = []
    for t in tokens:
        m = TOTAL_TOKEN_RE.match(t.replace("  ", " ").strip())
        if not m:
            continue
        ou = m.group("ou").upper()
        total = float(m.group("total"))
        odds = parse_american_odds(m.group("odds"))
        side = "Over" if ou == "O" else "Under"
        total_matches.append((side, total, odds))

    if len(total_matches) >= 2:
        # keep first Over + first Under, ideally same total
        over = next((x for x in total_matches if x[0] == "Over"), None)
        under = next((x for x in total_matches if x[0] == "Under"), None)
        if over and under:
            # allow slight mismatch but prefer equality
            total_line = over[1] if over[1] == under[1] else over[1]
            out.append(
                OddsRow(
                    book=book,
                    league=league,
                    game=game,
                    market_type="total_full_game",
                    side="Over",
                    line=fmt_total(total_line),
                    odds_american=over[2],
                    timestamp=ts,
                    start_time=start_time,
                )
            )
            out.append(
                OddsRow(
                    book=book,
                    league=league,
                    game=game,
                    market_type="total_full_game",
                    side="Under",
                    line=fmt_total(total_line),
                    odds_american=under[2],
                    timestamp=ts,
                    start_time=start_time,
                )
            )

    # ---- spreads ----
    spread_pairs: List[Tuple[float, int]] = []
    for t in tokens:
        m = SPREAD_TOKEN_RE.match(t.strip())
        if not m:
            continue
        line_raw = m.group("line").upper()
        line = 0.0 if line_raw == "PK" else float(line_raw)
        odds = parse_american_odds(m.group("odds"))
        spread_pairs.append((line, odds))

    if len(spread_pairs) >= 2:
        # by Covers convention this is usually ordered away then home
        (away_line, away_odds) = spread_pairs[0]
        (home_line, home_odds) = spread_pairs[1]
        out.append(
            OddsRow(
                book=book,
                league=league,
                game=game,
                market_type="spread_full_game",
                side=away,
                line=fmt_signed(away_line),
                odds_american=away_odds,
                timestamp=ts,
                start_time=start_time,
            )
        )
        out.append(
            OddsRow(
                book=book,
                league=league,
                game=game,
                market_type="spread_full_game",
                side=home,
                line=fmt_signed(home_line),
                odds_american=home_odds,
                timestamp=ts,
                start_time=start_time,
            )
        )

    # ---- moneyline ----
    # ML tokens are typically standalone odds; if we already parsed totals/spreads,
    # we still might see ML odds in this container.
    ml_odds: List[int] = []
    for t in tokens:
        m = ML_TOKEN_RE.match(t.strip())
        if not m:
            continue
        # skip tokens that look like a spread (e.g., "+3.5") or totals (e.g., "O46.5 -110")
        if TOTAL_TOKEN_RE.match(t.strip()) or SPREAD_TOKEN_RE.match(t.strip()):
            continue
        ml_odds.append(parse_american_odds(m.group("odds")))

    if len(ml_odds) >= 2:
        out.append(
            OddsRow(
                book=book,
                league=league,
                game=game,
                market_type="moneyline_full_game",
                side=away,
                line="ML",
                odds_american=ml_odds[0],
                timestamp=ts,
                start_time=start_time,
            )
        )
        out.append(
            OddsRow(
                book=book,
                league=league,
                game=game,
                market_type="moneyline_full_game",
                side=home,
                line="ML",
                odds_american=ml_odds[1],
                timestamp=ts,
                start_time=start_time,
            )
        )

    return out


def scrape_covers_league(
    league: str,
    max_games: int = 60,
    sleep_s: float = SLEEP_BETWEEN_PAGES_S,
    scan_date_local: Optional[datetime] = None,
    exclude_started: bool = True,
    include_unknown_start_time: bool = False,
) -> List[OddsRow]:
    """Scrape a league from Covers.

    Filtering (V1.1)
    - Only keeps matchups whose index-row time parses to `scan_date_local.date()` when provided.
    - Excludes LIVE/FINAL.
    - Excludes already-started games when `exclude_started=True`.
    - Fails closed on unknown start times unless `include_unknown_start_time=True`.
    """
    cfg = LEAGUE_CONFIGS[league]
    rows: List[OddsRow] = []

    # Debug counters (per-league)
    debug = {
        'league': league,
        'index_url': LEAGUE_CONFIGS[league].odds_index_url,
        'matchup_refs': 0,
        'filtered_matchups': 0,
        'needs_page_time': 0,
        'page_time_parsed': 0,
        'page_time_failed': 0,
        'rows_emitted': 0,
        'http_errors': 0,
    }

    # interpret scan_date_local as local datetime; only date part is used.
    target_date = scan_date_local.date() if scan_date_local is not None else None

    # local "now" for started-game filtering
    if CHICAGO_TZ is None:
        now_local = datetime.now()
    else:
        try:
            now_local = datetime.now(CHICAGO_TZ)  # type: ignore[arg-type]
        except Exception:
            now_local = datetime.now()

    with requests.Session() as session:
        # Cache matchup pages to avoid double-fetch when we need page-based start times
        page_cache: Dict[str, str] = {}

        matchup_refs = discover_matchups(session, cfg, max_games=max_games)
        debug['matchup_refs'] = len(matchup_refs)

        # Fallback: if index discovery returns nothing (common when Covers changes button text)
        if not matchup_refs:
            urls = discover_matchup_urls(session, cfg, max_games=max_games)
            matchup_refs = [MatchupRef(odds_url=u, start_time_local_iso='', status='unknown') for u in urls]
            debug['matchup_refs'] = len(matchup_refs)

        # Pre-filter matchups before scraping books. If start time is missing on the index,
        # we resolve it from the matchup page (slower but far more robust across leagues).
        filtered: List[MatchupRef] = []
        needs_page_time: List[MatchupRef] = []

        now_local_naive = dt_to_local_naive(now_local)

        # First pass: use index start times when available
        for ref in matchup_refs:
            if ref.status in ('final', 'live'):
                continue

            if not ref.start_time_local_iso:
                needs_page_time.append(ref)
                continue

            dt = parse_iso_datetime(ref.start_time_local_iso)
            if not dt:
                needs_page_time.append(ref)
                continue

            dt_n = dt_to_local_naive(dt)

            if target_date is not None and dt_n.date() != target_date:
                continue

            if exclude_started and dt_n <= now_local_naive:
                continue

            filtered.append(ref)

        debug['needs_page_time'] = len(needs_page_time)

        # Second pass: resolve missing start times by fetching matchup pages
        if needs_page_time:
            for ref in needs_page_time:
                start_iso = ''
                try:
                    html = page_cache.get(ref.odds_url) or safe_get(session, ref.odds_url)
                    page_cache[ref.odds_url] = html
                    soup = BeautifulSoup(html, 'html.parser')
                    start_iso = parse_start_time_best_effort(soup)
                except Exception:
                    debug['http_errors'] += 1
                    start_iso = ''

                if not start_iso:
                    debug['page_time_failed'] += 1
                    if include_unknown_start_time or target_date is None:
                        filtered.append(ref)
                    continue

                debug['page_time_parsed'] += 1

                dt = parse_iso_datetime(start_iso)
                if not dt:
                    if include_unknown_start_time or target_date is None:
                        filtered.append(MatchupRef(odds_url=ref.odds_url, start_time_local_iso=start_iso, status=ref.status))
                    continue

                dt_n = dt_to_local_naive(dt)

                if target_date is not None and dt_n.date() != target_date:
                    continue

                if exclude_started and dt_n <= now_local_naive:
                    continue

                filtered.append(MatchupRef(odds_url=ref.odds_url, start_time_local_iso=start_iso, status=ref.status))

        # de-dup by odds_url
        seen_urls: set = set()
        filtered2: List[MatchupRef] = []
        for ref in filtered:
            if ref.odds_url in seen_urls:
                continue
            seen_urls.add(ref.odds_url)
            filtered2.append(ref)
        filtered = filtered2

        debug['filtered_matchups'] = len(filtered)

        for i, ref in enumerate(filtered, start=1):
            url = ref.odds_url
            try:
                html = page_cache.get(url) or safe_get(session, url)
                page_cache[url] = html
                soup = BeautifulSoup(html, 'html.parser')
                away, home = parse_game_teams(soup)
                if not away or not home:
                    continue
                game = f"{away} @ {home}"
                ts = now_local_iso()
                start_time = ref.start_time_local_iso or parse_start_time_best_effort(soup)

                for container in find_sportsbook_containers(soup):
                    rows.extend(parse_market_rows_from_container(container, league, game, away, home, ts, start_time))

            except Exception:
                pass

            if sleep_s > 0 and i < len(filtered):
                time.sleep(sleep_s)


    # de-dup exact rows
    seen: set = set()
    out: List[OddsRow] = []
    for r in rows:
        key = (r.book, r.league, r.game, r.market_type, r.side, r.line, r.odds_american)
        if key in seen:
            continue
        seen.add(key)
        out.append(r)

    debug['rows_emitted'] = len(out)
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

# Optional columns the app will preserve if present.
# - confidence: 0..1
# - key_drivers: short text
# - news_flags: short text
# - catalyst: short text; if present, may allow a larger market-disagreement cap
# - notes: short text
OPTIONAL_MODEL_COLS = ["confidence", "key_drivers", "news_flags", "catalyst", "notes"]


def read_model_csv(path: str) -> pd.DataFrame:
    """Read an uploaded model CSV.

    Required columns:
      league, game, market_type, side, line, p_true

    Notes:
    - Additional columns are preserved (OPTIONAL_MODEL_COLS + any others), but only the required
      columns are needed for joining.
    - Multiple rows per game/market/side are allowed as long as `line` differs (line ladder).
    """
    if not path or not os.path.exists(path):
        return pd.DataFrame(columns=REQUIRED_MODEL_COLS)

    df = pd.read_csv(path)
    for c in REQUIRED_MODEL_COLS:
        if c not in df.columns:
            return pd.DataFrame(columns=REQUIRED_MODEL_COLS)

    df = df.copy()

    # normalize + coerce p_true
    df["p_true"] = pd.to_numeric(df["p_true"], errors="coerce")
    df = df.dropna(subset=["p_true"])

    # allow users to accidentally paste percent-like values; treat >1 as percent
    def _norm_p(x: float) -> float:
        try:
            v = float(x)
        except Exception:
            return float('nan')
        if v > 1.0:
            v = v / 100.0
        return v

    df["p_true"] = df["p_true"].apply(_norm_p)
    df = df.dropna(subset=["p_true"])
    df["p_true"] = df["p_true"].astype(float).clip(0.001, 0.999)

    for c in ["league", "game", "market_type", "side", "line"]:
        df[c] = df[c].astype(str)

    # optional cols type cleanup
    if "confidence" in df.columns:
        df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce").clip(0.0, 1.0)

    for c in ["key_drivers", "news_flags", "catalyst", "notes"]:
        if c in df.columns:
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
    """Compute market no-vig (devigged) consensus probabilities.

    Output columns (per side):
      league, game, market_type, side, line,
      p_true_mkt, p_mkt_std, p_mkt_min, p_mkt_max,
      anchor_books_used, books_used_n, hold_avg

    Notes:
    - Requires *both sides* for a given (book, line) to devig.
    - Aggregates across `anchor_books` when possible; else uses all books.
    - `p_mkt_std/min/max` are computed across books after devigging.
    """
    base_cols = [
        "league",
        "game",
        "market_type",
        "side",
        "line",
        "p_true_mkt",
        "p_mkt_std",
        "p_mkt_min",
        "p_mkt_max",
        "anchor_books_used",
        "books_used_n",
        "hold_avg",
    ]

    if odds_df_canonical.empty:
        return pd.DataFrame(columns=base_cols)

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

    # Build devigged per-book probabilities per side
    side_rows = []
    hold_rows = []

    for (league, game, market_type, book, line), g in used_df.groupby(
        ["league", "game", "market_type", "book", "line"], dropna=False
    ):
        if len(g) < 2:
            continue

        g2 = g.drop_duplicates(subset=["side"], keep="first")
        if market_type in ("moneyline_full_game", "spread_full_game"):
            sides = list(g2["side"].astype(str))
            if len(set(sides)) < 2:
                continue
            a_row = g2.iloc[0]
            b_row = g2.iloc[1]
            p_a = american_to_implied_prob(float(a_row["odds_american"]))
            p_b = american_to_implied_prob(float(b_row["odds_american"]))
            p_an, p_bn, hold = devig_two_way(p_a, p_b)
            side_rows.append({
                "league": league,
                "game": game,
                "market_type": market_type,
                "line": str(line),
                "book": str(book),
                "side": str(a_row["side"]),
                "p_novig": float(p_an),
            })
            side_rows.append({
                "league": league,
                "game": game,
                "market_type": market_type,
                "line": str(line),
                "book": str(book),
                "side": str(b_row["side"]),
                "p_novig": float(p_bn),
            })
            hold_rows.append({
                "league": league,
                "game": game,
                "market_type": market_type,
                "line": str(line),
                "book": str(book),
                "hold": float(hold),
            })

        elif market_type == "total_full_game":
            sides = set(g2["side"].astype(str))
            if sides != {"Over", "Under"}:
                continue
            over = g2[g2["side"].astype(str) == "Over"].iloc[0]
            under = g2[g2["side"].astype(str) == "Under"].iloc[0]
            p_o = american_to_implied_prob(float(over["odds_american"]))
            p_u = american_to_implied_prob(float(under["odds_american"]))
            p_on, p_un, hold = devig_two_way(p_o, p_u)
            side_rows.append({
                "league": league,
                "game": game,
                "market_type": market_type,
                "line": str(line),
                "book": str(book),
                "side": "Over",
                "p_novig": float(p_on),
            })
            side_rows.append({
                "league": league,
                "game": game,
                "market_type": market_type,
                "line": str(line),
                "book": str(book),
                "side": "Under",
                "p_novig": float(p_un),
            })
            hold_rows.append({
                "league": league,
                "game": game,
                "market_type": market_type,
                "line": str(line),
                "book": str(book),
                "hold": float(hold),
            })

    side_df = pd.DataFrame(side_rows)
    if side_df.empty:
        return pd.DataFrame(columns=base_cols)

    # aggregate per side
    def _books_join(x):
        return ",".join(sorted(set(map(str, x))))

    agg = side_df.groupby(["league", "game", "market_type", "line", "side"], dropna=False).agg(
        p_true_mkt=("p_novig", "mean"),
        p_mkt_std=("p_novig", "std"),
        p_mkt_min=("p_novig", "min"),
        p_mkt_max=("p_novig", "max"),
        anchor_books_used=("book", _books_join),
        books_used_n=("book", lambda x: len(set(map(str, x)))),
    ).reset_index()

    # std can be NaN when only one book is present
    agg["p_mkt_std"] = agg["p_mkt_std"].fillna(0.0)

    hold_df = pd.DataFrame(hold_rows)
    if not hold_df.empty:
        hold_agg = hold_df.groupby(["league", "game", "market_type", "line"], dropna=False).agg(
            hold_avg=("hold", "mean")
        ).reset_index()
        agg = agg.merge(hold_agg, on=["league", "game", "market_type", "line"], how="left")
    else:
        agg["hold_avg"] = 0.0

    # final ordering
    for c in base_cols:
        if c not in agg.columns:
            agg[c] = "" if c in ("anchor_books_used",) else 0.0

    return agg[base_cols]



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
    market_disagree_cap_pp: float = 6.0,
    catalyst_cap_mult: float = 2.0,
    market_disagree_cap_pp_max: float = 12.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (all_candidates, plays)

    - p_mkt: market no-vig consensus (anchor)
    - p_true: p_mkt unless model upload provides p_model
    - model upload p_true is capped vs p_mkt by `market_disagree_cap_pp` unless a catalyst is present.
    - manual overrides apply on top (and are not capped).
    """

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

    # -------------------------
    # Base p_mkt from market
    # -------------------------

    if ptrue_base_df is None or ptrue_base_df.empty:
        df["p_mkt"] = 0.5
        df["p_true"] = 0.5
        df["p_true_source"] = "fallback_0.5"
        df["anchor_books_used"] = ""
        df["hold_avg"] = 0.0
        df["p_mkt_std"] = 0.0
        df["p_mkt_min"] = 0.0
        df["p_mkt_max"] = 0.0
        df["books_used_n"] = 0
    else:
        base2 = ptrue_base_df.copy()
        # normalize column names
        if "p_true_mkt" in base2.columns and "p_mkt" not in base2.columns:
            base2 = base2.rename(columns={"p_true_mkt": "p_mkt"})
        keep_cols = [
            "league",
            "game",
            "market_type",
            "side",
            "line",
            "p_mkt",
            "anchor_books_used",
            "hold_avg",
            "p_mkt_std",
            "p_mkt_min",
            "p_mkt_max",
            "books_used_n",
        ]
        for c in keep_cols:
            if c not in base2.columns:
                base2[c] = 0.0 if c.startswith('p_') or c.endswith('_avg') else ""
        df = df.merge(
            base2[keep_cols],
            on=["league", "game", "market_type", "side", "line"],
            how="left",
        )
        df["p_mkt"] = pd.to_numeric(df["p_mkt"], errors="coerce").fillna(0.5).clip(0.001, 0.999)
        df["p_true"] = df["p_mkt"].astype(float)
        df["p_true_source"] = "mkt_novig"

    # -------------------------
    # Model upload overlay (pair-capped vs market + renormalized)
    # -------------------------

    df["cap_applied"] = False

    if model_df is not None and not model_df.empty:
        m = model_df.copy()

        # Keep last row per key (league/game/market/side/line)
        m = m.drop_duplicates(subset=["league", "game", "market_type", "side", "line"], keep="last")

        # Bring optional columns through if present
        cols = ["league", "game", "market_type", "side", "line", "p_true"]
        for c in ["confidence", "key_drivers", "news_flags", "catalyst", "notes"]:
            if c in m.columns:
                cols.append(c)
        m = m[cols].rename(columns={"p_true": "p_model"})

        df = df.merge(
            m,
            on=["league", "game", "market_type", "side", "line"],
            how="left",
        )

        has_model = df["p_model"].notna()
        if has_model.any():
            # Pair identifier: group the two sides of the same market+number together
            def _pair_id(r: pd.Series) -> str:
                mt = str(r["market_type"])
                if mt == "moneyline_full_game":
                    return f"{r['league']}|{r['game']}|{mt}|ML"
                if mt == "total_full_game":
                    return f"{r['league']}|{r['game']}|{mt}|{r['line']}"
                # spread: pair -x.x with +x.x by ABS(line)
                ln = str(r.get("line", ""))
                ln_u = ln.upper().strip()
                if ln_u == "PK":
                    mag = 0.0
                else:
                    try:
                        mag = abs(float(ln))
                    except Exception:
                        mag = ln
                return f"{r['league']}|{r['game']}|{mt}|{mag}"

            df.loc[has_model, "_pair_id"] = df.loc[has_model].apply(_pair_id, axis=1)

            # Apply cap within each pair and renormalize to sum=1
            for pid, g in df.loc[has_model].groupby("_pair_id", dropna=False):
                idxs = g.index.tolist()
                if len(idxs) < 2:
                    # not enough info to renormalize; row-cap fallback
                    for ix in idxs:
                        p_model = float(df.at[ix, "p_model"])
                        p_mkt = float(df.at[ix, "p_mkt"]) if not pd.isna(df.at[ix, "p_mkt"]) else 0.5
                        cap = max(0.0, float(market_disagree_cap_pp)) / 100.0
                        catalyst = str(df.at[ix, "catalyst"]) if "catalyst" in df.columns else ""
                        catalyst = (catalyst or "").strip()
                        if catalyst and catalyst.lower() not in ("nan", "none", ""):
                            cap = min(float(market_disagree_cap_pp_max) / 100.0, cap * max(1.0, float(catalyst_cap_mult)))
                        d = p_model - p_mkt
                        if cap > 0 and abs(d) > cap:
                            df.at[ix, "cap_applied"] = True
                            p_model = p_mkt + (cap if d > 0 else -cap)
                        df.at[ix, "p_true"] = float(clamp(p_model, 0.001, 0.999))
                        df.at[ix, "p_true_source"] = "model_upload"
                    continue

                # pair-level catalyst (any side)
                pair_has_catalyst = False
                if "catalyst" in df.columns:
                    for ix in idxs:
                        c = str(df.at[ix, "catalyst"] or "").strip()
                        if c and c.lower() not in ("nan", "none", ""):
                            pair_has_catalyst = True
                            break

                cap = max(0.0, float(market_disagree_cap_pp)) / 100.0
                if pair_has_catalyst:
                    cap = min(float(market_disagree_cap_pp_max) / 100.0, cap * max(1.0, float(catalyst_cap_mult)))

                # cap each side around its p_mkt
                p_capped = []
                cap_flags = []
                for ix in idxs:
                    p_model = float(df.at[ix, "p_model"])
                    p_mkt = float(df.at[ix, "p_mkt"]) if not pd.isna(df.at[ix, "p_mkt"]) else 0.5
                    d = p_model - p_mkt
                    if cap > 0 and abs(d) > cap:
                        cap_flags.append(True)
                        p_capped.append(float(clamp(p_mkt + (cap if d > 0 else -cap), 0.001, 0.999)))
                    else:
                        cap_flags.append(False)
                        p_capped.append(float(clamp(p_model, 0.001, 0.999)))

                # renormalize
                s = sum(p_capped)
                if s <= 0:
                    p_norm = [0.5 for _ in p_capped]
                else:
                    p_norm = [float(clamp(x / s, 0.001, 0.999)) for x in p_capped]

                # apply back
                for j, ix in enumerate(idxs):
                    df.at[ix, "p_true"] = p_norm[j]
                    df.at[ix, "cap_applied"] = bool(cap_flags[j])
                    df.at[ix, "p_true_source"] = "model_upload"

            # cleanup
            if "_pair_id" in df.columns:
                df.drop(columns=["_pair_id"], inplace=True)

    # -------------------------
    # Manual overrides + skips
    # -------------------------

    ptrue_for_override = df[["league", "game", "market_type", "side", "line", "p_true"]].copy()
    ptrue_for_override = ptrue_for_override.rename(columns={"p_true": "p_true_mkt"})
    ptrue_for_override = ptrue_for_override.drop_duplicates(
        subset=["league", "game", "market_type", "side", "line"],
        keep="first",
    )
    ptrue_for_override = apply_manual_overrides(ptrue_for_override, overrides_state)

    df = df.merge(
        ptrue_for_override[["league", "game", "market_type", "side", "line", "p_true_adj", "skip"]],
        on=["league", "game", "market_type", "side", "line"],
        how="left",
    )
    df["skip"] = df["skip"].fillna(False)
    df["p_true"] = df["p_true_adj"].fillna(df["p_true"]).astype(float)
    df.drop(columns=["p_true_adj"], inplace=True)

    # deltas
    df["delta_vs_mkt_pp"] = (df["p_true"].astype(float) - df["p_mkt"].astype(float)) * 100.0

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

def build_best_bet_per_game(best_entries_df: pd.DataFrame) -> pd.DataFrame:
    """Pick the single best bet across bet types for each game.

    Input should already be "best entry per side" (one row per side/line) so we don't select
    inferior duplicate books.
    """
    if best_entries_df is None or best_entries_df.empty:
        return pd.DataFrame()

    df = best_entries_df.copy()
    # choose best EV per (league, game) across market types/sides
    idx = df.groupby(["league", "game"], dropna=False)["ev_pct"].idxmax()
    out = df.loc[idx].copy()
    out = out.sort_values(["ev_pct"], ascending=False).reset_index(drop=True)
    return out



def build_market_consensus_table(all_cand_df: pd.DataFrame) -> pd.DataFrame:
    """One row per game/market/number summarizing what the books agree on (p_mkt)."""
    if all_cand_df is None or all_cand_df.empty:
        return pd.DataFrame()

    # Deduplicate per side/line (p_mkt/p_true are identical across books after joins)
    uniq = all_cand_df.drop_duplicates(subset=["league", "game", "market_type", "side", "line"], keep="first").copy()

    def pair_id_row(r: pd.Series) -> str:
        mt = str(r.get("market_type", ""))
        if mt == "moneyline_full_game":
            return f"{r['league']}|{r['game']}|{mt}|ML"
        if mt == "total_full_game":
            return f"{r['league']}|{r['game']}|{mt}|{r.get('line','')}"
        # spread: pair by abs(line)
        ln = str(r.get("line", "")).strip()
        ln_u = ln.upper()
        if ln_u == "PK":
            mag = 0.0
        else:
            try:
                mag = abs(float(ln))
            except Exception:
                mag = ln
        return f"{r['league']}|{r['game']}|{mt}|{mag}"

    uniq["_pair_id"] = uniq.apply(pair_id_row, axis=1)

    rows = []
    for pid, g in uniq.groupby("_pair_id", dropna=False):
        # need at least two sides to compare
        if g.shape[0] < 2:
            continue
        # Market favorite (highest p_mkt)
        g2 = g.copy()
        g2["p_mkt"] = pd.to_numeric(g2.get("p_mkt"), errors="coerce").fillna(0.5)
        g2["p_true"] = pd.to_numeric(g2.get("p_true"), errors="coerce").fillna(g2["p_mkt"])

        fav_mkt = g2.loc[g2["p_mkt"].idxmax()]
        dog_mkt = g2.loc[g2["p_mkt"].idxmin()]

        fav_true = g2.loc[g2["p_true"].idxmax()]
        dog_true = g2.loc[g2["p_true"].idxmin()]

        mkt_gap_pp = (float(fav_mkt["p_mkt"]) - float(dog_mkt["p_mkt"])) * 100.0
        true_gap_pp = (float(fav_true["p_true"]) - float(dog_true["p_true"])) * 100.0

        rows.append({
            "league": fav_mkt["league"],
            "game": fav_mkt["game"],
            "market_type": fav_mkt["market_type"],
            "number": fav_mkt["line"],
            "mkt_fav": fav_mkt["side"],
            "mkt_fav_p": float(fav_mkt["p_mkt"]),
            "mkt_gap_pp": mkt_gap_pp,
            "books_used_n": fav_mkt.get("books_used_n", None),
            "p_mkt_std": fav_mkt.get("p_mkt_std", None),
            "model_fav": fav_true["side"],
            "model_fav_p": float(fav_true["p_true"]),
            "model_gap_pp": true_gap_pp,
            "agree_fav": bool(str(fav_mkt["side"]) == str(fav_true["side"])),
        })

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["league", "game", "market_type"], ascending=True).reset_index(drop=True)
    return out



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
            "best_bet_per_game": df_to_records(build_best_bet_per_game(best_entries)),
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
    # Market disagreement cap (model vs market consensus)
    market_disagree_cap_pp = float(
        st.sidebar.number_input(
            "Model vs market cap (pp)",
            min_value=0.0,
            max_value=20.0,
            value=float(defaults.get("market_disagree_cap_pp", 6.0)),
            step=0.5,
            help="If your model upload differs from the market no-vig by more than this many percentage points, the app will shrink it back to this cap unless a catalyst is provided.",
        )
    )

    catalyst_cap_mult = float(
        st.sidebar.number_input(
            "Catalyst cap multiplier",
            min_value=1.0,
            max_value=5.0,
            value=float(defaults.get("catalyst_cap_mult", 2.0)),
            step=0.25,
            help="If your model row includes a catalyst (injury/news), cap is multiplied by this value (bounded by max cap).",
        )
    )

    market_disagree_cap_pp_max = float(
        st.sidebar.number_input(
            "Max cap (pp)",
            min_value=0.0,
            max_value=25.0,
            value=float(defaults.get("market_disagree_cap_pp_max", 12.0)),
            step=0.5,
        )
    )


    # Scrape window controls
    try:
        if CHICAGO_TZ is None:
            _today_local = datetime.now().date()
        else:
            _today_local = datetime.now(CHICAGO_TZ).date()  # type: ignore[arg-type]
    except Exception:
        _today_local = datetime.now().date()

    _scan_default = defaults.get("scan_date", "")
    if _scan_default:
        try:
            _scan_dt = dtparser.parse(str(_scan_default))
            _scan_date_default = _scan_dt.date()
        except Exception:
            _scan_date_default = _today_local
    else:
        _scan_date_default = _today_local

    scan_date = st.sidebar.date_input(
        "Scan date (local)",
        value=_scan_date_default,
        help="Used to filter the Covers odds index to games scheduled for this local date.",
    )

    exclude_started = st.sidebar.checkbox(
        "Exclude games already started",
        value=bool(defaults.get("exclude_started", True)),
    )

    include_unknown_start_time = st.sidebar.checkbox(
        "Include games with unknown start times (not recommended)",
        value=bool(defaults.get("include_unknown_start_time", False)),
        help="If enabled, games with missing/unknown start times on the Covers index page will be included. Default is OFF to avoid pulling wrong-date games.",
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
        "market_disagree_cap_pp": market_disagree_cap_pp,
        "catalyst_cap_mult": catalyst_cap_mult,
        "market_disagree_cap_pp_max": market_disagree_cap_pp_max,
        "max_games": max_games,
        "sleep_s": sleep_s,
        "scan_date": scan_date,
        "exclude_started": exclude_started,
        "include_unknown_start_time": include_unknown_start_time,
    }


def ui_scrape(leagues: List[str], max_games: int, sleep_s: float, scan_date, exclude_started: bool, include_unknown_start_time: bool) -> None:
    st.subheader("1) Scrape odds from Covers")

    cols = st.columns([1, 1, 2])
    with cols[0]:
        do_scrape = st.button("Scrape now", type="primary")
    with cols[1]:
        do_refresh = st.button("Reload from disk")

    if do_scrape:
        progress = st.progress(0)
        status = st.empty()

        for i, lg in enumerate(leagues):
            status.write(f"Scraping {lg}...")
            rows = scrape_covers_league(lg, max_games=max_games, sleep_s=sleep_s, scan_date_local=datetime.combine(scan_date, datetime.min.time()), exclude_started=exclude_started, include_unknown_start_time=include_unknown_start_time)
            write_odds_csv(rows, odds_csv_path(lg))
            progress.progress(int(((i + 1) / max(1, len(leagues))) * 100))

        status.write("Done.")

        with st.expander("Scrape debug (discovery/filter counts)", expanded=False):
            if SCRAPE_DEBUG:
                st.json(SCRAPE_DEBUG)
            else:
                st.write("No debug info. Click Scrape now first.")

    if do_refresh:
        st.rerun()


def ui_model_upload() -> None:
    st.subheader("3) Upload model_predictions.csv (optional)")
    st.markdown(
        """
Upload a CSV with (minimum) columns:
- `league, game, market_type, side, line, p_true`

Optional columns (carried through to the EV board):
- `confidence` (0..1), `catalyst`, `key_drivers`, `news_flags`, `notes`

Rules
- `p_true` is 0..1
- `game` must match Covers format: `Away @ Home`
- `market_type` is one of: `moneyline_full_game`, `spread_full_game`, `total_full_game`
- `line` must match the canonical line used by the app:
  - moneyline: `ML`
  - totals: exact total number (e.g., `46.5`)
  - spreads: the exact signed line for that **side** (e.g., `-3.5` for favorite, `+3.5` for dog)

How the app uses this
- The app starts from **market consensus** `p_mkt` (no-vig, from your anchor books).
- If your CSV provides `p_true`, it replaces `p_mkt` (subject to the disagreement cap unless you provide a `catalyst`).
- Manual overrides (next tab) apply **after** the upload.
        """
    )

    up = st.file_uploader("Upload model_predictions.csv", type=["csv"], accept_multiple_files=False)
    if up is not None:
        content = up.getvalue()
        with open(model_upload_path(), "wb") as f:
            f.write(content)
        st.success("Saved model predictions.")



def _best_row_by_decimal(group: pd.DataFrame) -> pd.Series:
    # For both favorites and dogs, higher decimal is always the best price for the bettor.
    idx = group["odds_decimal"].astype(float).idxmax()
    return group.loc[idx]


def build_slate_payload(
    odds_df: pd.DataFrame,
    canonical_lines_df: pd.DataFrame,
    p_mkt_df: pd.DataFrame,
    settings: Dict[str, Any],
) -> Dict[str, Any]:
    """Build a compact JSON payload for the current slate.

    This is designed to be pasted into an LLM prompt so it can output `model_predictions.csv`.
    """
    import json
    from datetime import datetime

    if odds_df.empty or canonical_lines_df.empty:
        return {}

    markets = settings.get("markets", [])
    anchor_books = settings.get("anchor_books", [])

    odds_can = filter_to_canonical_lines(odds_df, canonical_lines_df, markets=markets)
    if odds_can.empty:
        return {}

    # Best odds per key
    key_cols = ["league", "game", "market_type", "side", "line"]
    best_rows = (
        odds_can.groupby(key_cols, dropna=False)
        .apply(_best_row_by_decimal)
        .reset_index(drop=True)
    )

    # Merge market consensus + dispersion
    if not p_mkt_df.empty:
        best_rows = best_rows.merge(
            p_mkt_df,
            on=["league", "game", "market_type", "side", "line"],
            how="left",
        )

    # Build slate
    now = now_local_dt()
    meta = {
        "generated_at_local": now.replace(microsecond=0).isoformat(),
        "scan_date_local": str(settings.get("scan_date")),
        "leagues": settings.get("leagues", []),
        "markets": settings.get("markets", []),
        "anchor_books": list(anchor_books),
        "source": "Covers", 
        "notes": {
            "p_mkt": "No-vig market consensus from anchor books (Covers).",
            "best_odds": "Best available price across books in this slate, per side/line.",
        },
    }

    games = []
    for (league, game), gdf in best_rows.groupby(["league", "game"], dropna=False):
        game_entry = {
            "league": str(league),
            "game": str(game),
            "start_time_local": "",
            "markets": [],
        }
        # start time: take the earliest non-empty timestamp across markets
        stimes = gdf.get("start_time", pd.Series([], dtype=str)).astype(str)
        stimes = [s for s in stimes.tolist() if s and s.lower() != 'nan']
        if stimes:
            game_entry["start_time_local"] = sorted(stimes)[0]

        for mkt, mdf in gdf.groupby(["market_type"], dropna=False):
            market_entry = {
                "market_type": str(mkt),
                "canonical_line": "",
                "sides": [],
            }
            # determine canonical line from canonical_lines_df
            sub = canonical_lines_df[(canonical_lines_df["league"] == league) & (canonical_lines_df["game"] == game) & (canonical_lines_df["market_type"] == mkt)]
            if not sub.empty:
                market_entry["canonical_line"] = str(sub.iloc[0]["canonical_line"])

            for _, r in mdf.iterrows():
                side_entry = {
                    "side": str(r.get("side")),
                    "line": str(r.get("line")),
                    "best_book": str(r.get("book")),
                    "best_odds_american": int(r.get("odds_american")),
                    "best_odds_decimal": float(r.get("odds_decimal")),
                    "p_mkt": float(r.get("p_mkt")) if pd.notna(r.get("p_mkt")) else None,
                    "p_mkt_std": float(r.get("p_mkt_std")) if pd.notna(r.get("p_mkt_std")) else None,
                    "p_mkt_min": float(r.get("p_mkt_min")) if pd.notna(r.get("p_mkt_min")) else None,
                    "p_mkt_max": float(r.get("p_mkt_max")) if pd.notna(r.get("p_mkt_max")) else None,
                    "anchor_books_used": r.get("anchor_books_used"),
                    "hold_avg": float(r.get("hold_avg")) if pd.notna(r.get("hold_avg")) else None,
                }
                market_entry["sides"].append(side_entry)

            game_entry["markets"].append(market_entry)

        games.append(game_entry)

    return {"meta": meta, "games": games}


def build_model_prompt(slate_payload: Dict[str, Any], settings: Dict[str, Any]) -> str:
    import json

    cap_pp = float(settings.get("market_disagree_cap_pp", 6.0))
    cap_max_pp = float(settings.get("market_disagree_cap_pp_max", 12.0))
    ladder = "For spread/total: also output a small line ladder at canonical line plus +/-0.5 and +/-1.0 (if you can)."

    schema = (
        "league,game,market_type,side,line,p_true,confidence,catalyst,key_drivers,news_flags,notes\n"
        "- p_true is 0..1\n"
        "- confidence is 0..1 (optional)\n"
        "- catalyst is short text if your model intentionally departs from market (injury/news/etc)\n"
        "- key_drivers/news_flags/notes are short text (optional)\n"
    )

    payload_json = json.dumps(slate_payload, indent=2)

    prompt = f"""You are Sports Model Bot. Use the slate JSON below (market consensus + best odds per side/line) and produce ONLY a CSV for upload into my Streamlit app.

GOAL
- For each game/market/side/line in the slate, estimate p_true using the SMB workflow:
  1) Start from market no-vig consensus p_mkt as the prior.
  2) Adjust using team form/trends, injuries/news, rest/travel, matchup factors, and any other relevant signals.
  3) Be conservative: unless there is a clear catalyst, cap disagreement vs p_mkt to +/- {cap_pp:.1f} percentage points.
  4) If there IS a catalyst, you may exceed that cap, but stay within +/- {cap_max_pp:.1f} pp and populate the `catalyst` column.
  5) {ladder}

OUTPUT RULES (STRICT)
- Output ONLY CSV text. No commentary, no markdown.
- Use this header exactly (you may leave optional text columns blank):
{schema}
- Include at least one row for every side/line that appears in the slate JSON.
- Use the same `game`, `market_type`, `side`, and `line` strings as shown in the slate JSON.

SLATE_JSON
{payload_json}
"""

    return prompt


def ui_prompt_builder(odds_df: pd.DataFrame, settings: Dict[str, Any]) -> None:
    st.subheader("2) Prompt builder (paste into ChatGPT to produce model_predictions.csv)")

    if odds_df.empty:
        st.info("No odds loaded yet. Scrape first.")
        return

    markets = settings["markets"]
    anchor_books = settings["anchor_books"]

    canonical_lines_df = build_canonical_lines(odds_df, anchor_books=anchor_books, markets=markets)
    odds_can = filter_to_canonical_lines(odds_df, canonical_lines_df, markets=markets)
    p_mkt_df = build_market_anchor_ptrue(odds_can, anchor_books=anchor_books)

    slate_payload = build_slate_payload(odds_df, canonical_lines_df, p_mkt_df, settings)
    prompt = build_model_prompt(slate_payload, settings)

    st.markdown("Paste this into ChatGPT. Then upload the returned CSV in the next tab.")
    st.text_area("Prompt", value=prompt, height=420)

    # Download slate JSON
    if slate_payload:
        import json
        st.download_button(
            "Download slate JSON",
            data=json.dumps(slate_payload, indent=2).encode("utf-8"),
            file_name="smb_slate.json",
            mime="application/json",
        )

    with st.expander("What the app will do with your CSV", expanded=False):
        st.markdown(
            """
- The app computes **market consensus p_mkt** (no-vig) from your anchor books.
- Your uploaded `p_true` becomes the app’s probability estimate (subject to the disagreement cap unless you provide a catalyst).
- Then it computes **EV%** and **Half-Kelly stakes** per sportsbook entry, ranks best books, and prints an EV board.
- Manual overrides (delta_pp / absolute) apply AFTER the upload.
            """
        )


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
            st.dataframe(pd.DataFrame(rows), width="stretch")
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
        market_disagree_cap_pp=settings.get("market_disagree_cap_pp", 6.0),
        catalyst_cap_mult=settings.get("catalyst_cap_mult", 2.0),
        market_disagree_cap_pp_max=settings.get("market_disagree_cap_pp_max", 12.0),
    )

    best = build_best_entries(plays)

    with st.expander("Market consensus (what books agree on)", expanded=False):
        cons = build_market_consensus_table(all_cand)
        if cons.empty:
            st.write("(none)")
        else:
            st.dataframe(cons, width="stretch")

    st.markdown("**Best entries (one per side) — sorted by EV%**")
    if best.empty:
        st.warning("No +EV plays that pass the current gates.")
    else:
        # Optional model metadata columns
        optional_cols = [c for c in ["confidence", "catalyst", "key_drivers", "news_flags", "notes"] if c in best.columns]

        show_cols = [
            "league",
            "game",
            "market_type",
            "side",
            "line",
            "book",
            "odds_american",
            "p_mkt",
            "p_true",
            "delta_vs_mkt_pp",
            "p_book",
            "ev_pct",
            "edge_pp",
            "cap_applied",
            "p_true_source",
            "p_mkt_std",
            "p_mkt_min",
            "p_mkt_max",
            "anchor_books_used",
            "hold_avg",
            "kelly_half",
            "stake_usd",
            "timestamp",
            "age_min",
        ] + optional_cols

        st.dataframe(best[show_cols], width="stretch")

        st.markdown("**Best bet per game (across bet types) — highest EV%**")
        best_game = build_best_bet_per_game(best)
        if not best_game.empty:
            st.dataframe(best_game[show_cols], width="stretch")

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
            st.dataframe(all_cand[show_cols2], width="stretch")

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
        "market_disagree_cap_pp": settings.get("market_disagree_cap_pp", 6.0),
        "catalyst_cap_mult": settings.get("catalyst_cap_mult", 2.0),
        "market_disagree_cap_pp_max": settings.get("market_disagree_cap_pp_max", 12.0),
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
    st.dataframe(odds_df.groupby("league").size().reset_index(name="rows"), width="stretch")

    st.markdown("**Rows by book**")
    st.dataframe(odds_df.groupby("book").size().reset_index(name="rows").sort_values("rows", ascending=False), width="stretch")




def ui_export_files(odds_df: pd.DataFrame) -> None:
    st.subheader("6) Export / Files")

    st.markdown("""
This tab is for pulling files out of the app (odds CSVs, model CSV, overrides JSON, and exported boards).
""")

    # State files
    st.markdown("**State files**")
    state_files = [
        ("settings.json", settings_path()),
        ("manual_overrides.json", overrides_path()),
        ("model_predictions.csv", model_upload_path()),
    ]
    for label, p in state_files:
        if os.path.exists(p):
            with open(p, "rb") as f:
                st.download_button(f"Download {label}", f, file_name=os.path.basename(p))
            st.caption(p)
        else:
            st.write(f"{label}: (missing)")

    st.divider()

    st.markdown("**Odds CSVs (per league)**")
    for lg in sorted(LEAGUE_CONFIGS.keys()):
        p = odds_csv_path(lg)
        if os.path.exists(p):
            with open(p, "rb") as f:
                st.download_button(f"Download {lg} odds CSV", f, file_name=os.path.basename(p))
            st.caption(p)

    st.divider()

    st.markdown("**Exported boards**")
    if not os.path.isdir(EXPORT_DIR):
        st.write("(no exports directory)")
    else:
        files = sorted([fn for fn in os.listdir(EXPORT_DIR) if fn.lower().endswith((".json", ".csv"))])
        if not files:
            st.write("(no exported boards yet)")
        else:
            sel = st.selectbox("Choose an export to download", options=files)
            p = os.path.join(EXPORT_DIR, sel)
            with open(p, "rb") as f:
                st.download_button("Download selected export", f, file_name=os.path.basename(p))
            st.caption(p)

    st.divider()

    st.markdown("**Data overview (current odds loaded)**")
    ui_data_overview(odds_df)
def main() -> None:
    st.set_page_config(page_title="SMB V1.2", layout="wide")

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
        "market_disagree_cap_pp": settings.get("market_disagree_cap_pp", 6.0),
        "catalyst_cap_mult": settings.get("catalyst_cap_mult", 2.0),
        "market_disagree_cap_pp_max": settings.get("market_disagree_cap_pp_max", 12.0),
        "max_games": settings["max_games"],
        "sleep_s": settings["sleep_s"],
        "scan_date": str(settings["scan_date"]),
        "exclude_started": bool(settings["exclude_started"]),
        "include_unknown_start_time": bool(settings["include_unknown_start_time"]),

    })

    # load odds
    odds_df = load_all_odds(settings["leagues"]) if settings["leagues"] else pd.DataFrame()

    tabs = st.tabs([
        "1) Scrape + Load Odds",
        "2) Prompt Builder",
        "3) Upload Model",
        "4) Manual Overrides",
        "5) EV Board",
        "6) Export / Files",
    ])

    with tabs[0]:
        ui_scrape(
            settings["leagues"],
            max_games=settings["max_games"],
            sleep_s=settings["sleep_s"],
            scan_date=settings["scan_date"],
            exclude_started=settings["exclude_started"],
            include_unknown_start_time=settings["include_unknown_start_time"],
        )
        st.caption(f"Odds files written under: {DATA_DIR}")
        if not odds_df.empty:
            st.dataframe(odds_df.head(200), width="stretch")

    with tabs[1]:
        ui_prompt_builder(odds_df, settings)

    with tabs[2]:
        ui_model_upload()
        if os.path.exists(model_upload_path()):
            st.caption(f"Saved to: {model_upload_path()}")
            md = read_model_csv(model_upload_path())
            st.write(f"Rows in model file: {len(md):,}")
            st.dataframe(md.head(200), width="stretch")

    with tabs[3]:
        canonical_lines_df = build_canonical_lines(odds_df, settings["anchor_books"], settings["markets"]) if not odds_df.empty else pd.DataFrame()
        ui_manual_overrides(odds_df, canonical_lines_df)
        st.caption(f"Overrides stored at: {overrides_path()}")

    with tabs[4]:
        ui_ev_board(odds_df, settings)

    with tabs[5]:
        ui_export_files(odds_df)


if __name__ == "__main__":
    main()
