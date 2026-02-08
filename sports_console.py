#!/usr/bin/env python3
"""
Interactive console for per-event sports analysis & prediction.

Notes:
- This app expects you to configure public URLs + selectors in data_sources.json.
- Scraping rules are intentionally generic so you can plug in your preferred sources.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import difflib
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from sports_models import ModelResult, run_league_model
from sports_sources import scrape_covers_matchup
from sports_types import EventData, EventOdds, PropRecommendation, TeamStats

try:
    import requests
    from bs4 import BeautifulSoup
except Exception:  # pragma: no cover
    requests = None
    BeautifulSoup = None

try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None

try:
    import pandas as pd
except Exception:  # pragma: no cover
    pd = None


ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_SOURCES_PATH = os.path.join(ROOT_DIR, "data_sources.json")
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
UFC_FIGHTER_CACHE: Dict[str, str] = {}
CBB_SCHOOL_CACHE: Dict[str, str] = {}

# Common NFL nickname/abbreviation normalization to improve matching in standings tables.
NFL_TEAM_ALIASES = {
    "cardinals": "arizona cardinals",
    "falcons": "atlanta falcons",
    "ravens": "baltimore ravens",
    "bills": "buffalo bills",
    "panthers": "carolina panthers",
    "bears": "chicago bears",
    "bengals": "cincinnati bengals",
    "browns": "cleveland browns",
    "cowboys": "dallas cowboys",
    "broncos": "denver broncos",
    "lions": "detroit lions",
    "packers": "green bay packers",
    "texans": "houston texans",
    "colts": "indianapolis colts",
    "jaguars": "jacksonville jaguars",
    "chiefs": "kansas city chiefs",
    "raiders": "las vegas raiders",
    "chargers": "los angeles chargers",
    "rams": "los angeles rams",
    "dolphins": "miami dolphins",
    "vikings": "minnesota vikings",
    "patriots": "new england patriots",
    "saints": "new orleans saints",
    "giants": "new york giants",
    "jets": "new york jets",
    "eagles": "philadelphia eagles",
    "steelers": "pittsburgh steelers",
    "49ers": "san francisco 49ers",
    "seahawks": "seattle seahawks",
    "buccaneers": "tampa bay buccaneers",
    "titans": "tennessee titans",
    "commanders": "washington commanders",
}
NFL_TEAM_CITY_ALIASES = {
    "cardinals": "arizona",
    "falcons": "atlanta",
    "ravens": "baltimore",
    "bills": "buffalo",
    "panthers": "carolina",
    "bears": "chicago",
    "bengals": "cincinnati",
    "browns": "cleveland",
    "cowboys": "dallas",
    "broncos": "denver",
    "lions": "detroit",
    "packers": "green bay",
    "texans": "houston",
    "colts": "indianapolis",
    "jaguars": "jacksonville",
    "chiefs": "kansas city",
    "raiders": "las vegas",
    "chargers": "los angeles",
    "rams": "los angeles",
    "dolphins": "miami",
    "vikings": "minnesota",
    "patriots": "new england",
    "saints": "new orleans",
    "giants": "new york",
    "jets": "new york",
    "eagles": "philadelphia",
    "steelers": "pittsburgh",
    "49ers": "san francisco",
    "seahawks": "seattle",
    "buccaneers": "tampa bay",
    "titans": "tennessee",
    "commanders": "washington",
}
NFL_TEAM_ABBRS = {
    "arizona cardinals": "ari",
    "atlanta falcons": "atl",
    "baltimore ravens": "bal",
    "buffalo bills": "buf",
    "carolina panthers": "car",
    "chicago bears": "chi",
    "cincinnati bengals": "cin",
    "cleveland browns": "cle",
    "dallas cowboys": "dal",
    "denver broncos": "den",
    "detroit lions": "det",
    "green bay packers": "gb",
    "houston texans": "hou",
    "indianapolis colts": "ind",
    "jacksonville jaguars": "jax",
    "kansas city chiefs": "kc",
    "las vegas raiders": "lv",
    "los angeles chargers": "lac",
    "los angeles rams": "lar",
    "miami dolphins": "mia",
    "minnesota vikings": "min",
    "new england patriots": "ne",
    "new orleans saints": "no",
    "new york giants": "nyg",
    "new york jets": "nyj",
    "philadelphia eagles": "phi",
    "pittsburgh steelers": "pit",
    "san francisco 49ers": "sf",
    "seattle seahawks": "sea",
    "tampa bay buccaneers": "tb",
    "tennessee titans": "ten",
    "washington commanders": "was",
}


LEAGUES = [
    "NBA",
    "NCAAB",
    "NHL",
    "MLB",
    "NFL",
    "UFC",
    "WTA",
]

REQUIRED_FIELDS = {
    "NBA": ["offense_rating", "defense_rating", "pace"],
    "NCAAB": ["offense_rating", "defense_rating", "pace"],
    "NHL": ["offense_rating", "defense_rating"],
    "MLB": ["offense_rating", "defense_rating"],
    "NFL": ["offense_rating", "defense_rating", "pace"],
    "UFC": ["offense_rating", "defense_rating", "pace"],
    "WTA": ["offense_rating", "defense_rating"],
}



def _load_sources() -> dict:
    if not os.path.exists(DATA_SOURCES_PATH):
        raise FileNotFoundError(
            "Missing data_sources.json. Please create it using the template."
        )
    with open(DATA_SOURCES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _ensure_output_dir() -> None:
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR, exist_ok=True)


def _american_to_prob(odds: int) -> float:
    if odds == 0:
        return 0.5
    if odds > 0:
        return 100 / (odds + 100)
    return -odds / (-odds + 100)


def _prob_to_american(prob: float) -> int:
    prob = max(0.001, min(0.999, prob))
    if prob >= 0.5:
        return int(round(-100 * prob / (1 - prob)))
    return int(round(100 * (1 - prob) / prob))


def _safe_float(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    try:
        text = str(value).strip()
        if not text:
            return None
        if "%" in text:
            return float(text.replace("%", "").strip()) / 100.0
        match = re.search(r"[-+]?\d+(?:\.\d+)?", text)
        if match:
            return float(match.group(0))
        return float(text)
    except Exception:
        return None


def _safe_int(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    try:
        text = str(value).strip().upper()
        if not text:
            return None
        if text == "EVEN":
            return 100
        return int(text)
    except Exception:
        return None


def _normalize_team_key(name: str) -> str:
    s = (name or "").lower()
    s = s.replace("&", "and")
    s = re.sub(r"[\.\'\-]", " ", s)
    s = re.sub(r"\bthe\b", " ", s)
    s = re.sub(r"\bsaint\b", "st", s)
    s = re.sub(r"\bstate\b", "st", s)
    s = re.sub(r"\buniversity\b", "u", s)
    s = re.sub(r"\bcollege\b", "c", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _clean_team_label(name: str) -> str:
    s = (name or "").strip()
    s = re.sub(r"\[if [^\]]+\]>", "", s, flags=re.IGNORECASE)
    s = s.replace("xz*", "").replace("xz", "")
    s = re.sub(r"\^\{[^}]*\}", "", s)  # remove footnote markers like ^{x}
    s = re.sub(r"\^[A-Za-z]+", "", s)
    s = re.sub(r"\s*\([^)]*\)", "", s)  # remove seeds/notes like (14)
    s = re.sub(r"\s+\d{1,2}\-\d{1,2}\b", "", s)  # remove record snippets
    # collapse repeated words (e.g., "Patriots Patriots")
    parts = s.split()
    dedup = []
    for p in parts:
        if not dedup or dedup[-1].lower() != p.lower():
            dedup.append(p)
    s = " ".join(dedup)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _parse_games_played(row: Dict[str, object]) -> Optional[float]:
    # Try common column names first.
    for key in ("G", "GP", "Games", "Games Played"):
        col = _find_column(list(row.keys()), key)
        if col:
            gp = _safe_float(row.get(col))
            if gp:
                return gp
    # Try W/L/T columns.
    w_col = _find_column(list(row.keys()), "W")
    l_col = _find_column(list(row.keys()), "L")
    t_col = _find_column(list(row.keys()), "T")
    if w_col and l_col:
        w = _safe_float(row.get(w_col)) or 0.0
        l = _safe_float(row.get(l_col)) or 0.0
        t = _safe_float(row.get(t_col)) or 0.0
        return w + l + t
    # Try W-L or W-L-T string.
    wl_col = _find_column(list(row.keys()), "W-L")
    if wl_col:
        text = str(row.get(wl_col) or "")
        m = re.match(r"(\d+)\s*-\s*(\d+)(?:\s*-\s*(\d+))?", text)
        if m:
            w = float(m.group(1))
            l = float(m.group(2))
            t = float(m.group(3) or 0)
            return w + l + t
    return None


def _norm_col(name: str) -> str:
    s = str(name or "").lower()
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s


def _find_column(columns: List[str], target: str) -> Optional[str]:
    if not columns:
        return None
    if target in columns:
        return target
    norm_target = _norm_col(target)
    for col in columns:
        if _norm_col(col) == norm_target:
            return col
    for col in columns:
        if norm_target in _norm_col(col):
            return col
    return None


def _best_team_match(team: str, candidates: List[str]) -> Optional[str]:
    if not candidates:
        return None
    target = _normalize_team_key(_clean_team_label(team))
    # Expand target via NFL alias map if applicable.
    target_aliases = {target}
    if target in NFL_TEAM_ALIASES:
        target_aliases.add(_normalize_team_key(NFL_TEAM_ALIASES[target]))
    if target in NFL_TEAM_CITY_ALIASES:
        target_aliases.add(_normalize_team_key(NFL_TEAM_CITY_ALIASES[target]))

    normalized = {_normalize_team_key(_clean_team_label(c)): c for c in candidates if c}
    # Add abbreviation keys for known NFL team names.
    for norm_name, original in list(normalized.items()):
        if norm_name in NFL_TEAM_ABBRS:
            normalized[NFL_TEAM_ABBRS[norm_name]] = original

    for t in target_aliases:
        if t in normalized:
            return normalized[t]
    # contains fallback
    contains = []
    for k, c in normalized.items():
        for t in target_aliases:
            if t in k or k in t:
                contains.append(c)
                break
    if contains:
        return sorted(contains, key=lambda x: len(x))[0]
    # fuzzy fallback
    match = difflib.get_close_matches(target, list(normalized.keys()), n=1, cutoff=0.78)
    if match:
        return normalized[match[0]]
    return None


def _fetch_url(url: str) -> Optional[str]:
    if requests is None:
        return None
    try:
        resp = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code != 200:
            return None
        return resp.text
    except Exception:
        return None


def _uncomment_tables(html: str) -> str:
    if not html:
        return html
    return re.sub(r"<!--|-->", "", html)


def _ufc_fighter_index() -> Dict[str, str]:
    if UFC_FIGHTER_CACHE:
        return UFC_FIGHTER_CACHE
    if requests is None or BeautifulSoup is None:
        return UFC_FIGHTER_CACHE
    base = "http://ufcstats.com/statistics/fighters?char={char}"
    letters = list("abcdefghijklmnopqrstuvwxyz") + ["other"]
    for ch in letters:
        html = _fetch_url(base.format(char=ch))
        if not html:
            continue
        soup = BeautifulSoup(html, "html.parser")
        for link in soup.find_all("a", href=True):
            href = link["href"]
            if "fighter-details" not in href:
                continue
            name = _clean_team_label(link.get_text(" ", strip=True))
            if not name:
                continue
            key = _normalize_team_key(name)
            if key not in UFC_FIGHTER_CACHE:
                UFC_FIGHTER_CACHE[key] = href
    return UFC_FIGHTER_CACHE


def _ufc_fighter_url(name_or_url: str) -> Optional[str]:
    if not name_or_url:
        return None
    if "fighter-details" in name_or_url:
        return name_or_url
    if re.fullmatch(r"[a-f0-9]{16,40}", name_or_url.strip(), re.IGNORECASE):
        return f"http://ufcstats.com/fighter-details/{name_or_url.strip()}"
    cache = _ufc_fighter_index()
    key = _normalize_team_key(_clean_team_label(name_or_url))
    return cache.get(key)


def _cbb_school_index() -> Dict[str, str]:
    if CBB_SCHOOL_CACHE:
        return CBB_SCHOOL_CACHE
    if requests is None or BeautifulSoup is None:
        return CBB_SCHOOL_CACHE
    html = _fetch_url("https://www.sports-reference.com/cbb/schools/")
    if not html:
        return CBB_SCHOOL_CACHE
    soup = BeautifulSoup(html, "html.parser")
    for link in soup.find_all("a", href=True):
        href = link["href"]
        if not href.startswith("/cbb/schools/"):
            continue
        name = _clean_team_label(link.get_text(" ", strip=True))
        if not name:
            continue
        key = _normalize_team_key(name)
        if key not in CBB_SCHOOL_CACHE:
            CBB_SCHOOL_CACHE[key] = f"https://www.sports-reference.com{href}"
    return CBB_SCHOOL_CACHE


def _cbb_school_url(name: str) -> Optional[str]:
    if not name:
        return None
    cache = _cbb_school_index()
    key = _normalize_team_key(_clean_team_label(name))
    if key in cache:
        return cache[key]
    # Fuzzy fallback
    match = difflib.get_close_matches(key, list(cache.keys()), n=1, cutoff=0.84)
    if match:
        return cache[match[0]]
    return None


def _parse_ufcstats_fighter(html: str) -> Dict[str, Optional[float]]:
    # Fallback regex parser for UFCStats fighter page.
    stats = {"offense_rating": None, "defense_rating": None, "pace": None}
    if not html:
        return stats
    patterns = {
        "offense_rating": r"SLpM:\s*([0-9]+(?:\.[0-9]+)?)",
        "defense_rating": r"SApM:\s*([0-9]+(?:\.[0-9]+)?)",
        "pace": r"TD Avg\.\s*:\s*([0-9]+(?:\.[0-9]+)?)",
    }
    for key, pat in patterns.items():
        m = re.search(pat, html)
        if m:
            stats[key] = _safe_float(m.group(1))
    return stats


def _parse_espn_nfl_standings(url: str, team: str) -> Optional[Dict[str, Optional[float]]]:
    if requests is None:
        return None
    try:
        resp = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code != 200:
            return None
        data = resp.json()
    except Exception:
        return None

    target = _normalize_team_key(_clean_team_label(team))
    if target in NFL_TEAM_ALIASES:
        target = _normalize_team_key(NFL_TEAM_ALIASES[target])
    target_city = None
    if target in NFL_TEAM_CITY_ALIASES:
        target_city = _normalize_team_key(NFL_TEAM_CITY_ALIASES[target])

    def _match_team(t: dict) -> bool:
        names = []
        for key in ("displayName", "shortDisplayName", "name", "location", "abbreviation"):
            if t.get(key):
                names.append(_normalize_team_key(str(t.get(key))))
        if target in names:
            return True
        if target_city and target_city in names:
            return True
        return any(target in n or n in target for n in names)

    def _extract_value(stats_list: list, *names: str) -> Optional[float]:
        for stat in stats_list:
            stat_name = stat.get("name")
            if stat_name in names:
                return _safe_float(stat.get("value"))
        return None

    def _walk(node) -> Optional[Dict[str, Optional[float]]]:
        if not node:
            return None
        if isinstance(node, dict):
            if "entries" in node and isinstance(node["entries"], list):
                for entry in node["entries"]:
                    team_obj = entry.get("team", {})
                    if _match_team(team_obj):
                        stats_list = entry.get("stats", []) or []
                        gp = _extract_value(stats_list, "gamesPlayed", "games")
                        wins = _extract_value(stats_list, "wins")
                        losses = _extract_value(stats_list, "losses")
                        ties = _extract_value(stats_list, "ties")
                        if gp is None and (wins is not None or losses is not None):
                            gp = (wins or 0.0) + (losses or 0.0) + (ties or 0.0)
                        pf_pg = _extract_value(stats_list, "pointsForPerGame")
                        pa_pg = _extract_value(stats_list, "pointsAgainstPerGame")
                        pf = _extract_value(stats_list, "pointsFor")
                        pa = _extract_value(stats_list, "pointsAgainst")
                        if pf_pg is not None:
                            pf = pf_pg
                        if pa_pg is not None:
                            pa = pa_pg
                        if gp and gp > 0 and pf is not None and pa is not None:
                            if pf > 100:
                                pf = pf / gp
                            if pa > 100:
                                pa = pa / gp
                        return {
                            "team": team_obj.get("displayName") or team_obj.get("name"),
                            "win_pct": _extract_value(stats_list, "winPercent"),
                            "offense_rating": pf,
                            "defense_rating": pa,
                        }
            for value in node.values():
                hit = _walk(value)
                if hit:
                    return hit
        elif isinstance(node, list):
            for item in node:
                hit = _walk(item)
                if hit:
                    return hit
        return None

    return _walk(data)


def _parse_css_text(html: str, selector: str) -> Optional[str]:
    if BeautifulSoup is None:
        return None
    soup = BeautifulSoup(html, "html.parser")
    node = soup.select_one(selector)
    if node is None and ":contains(" in selector:
        selector = selector.replace(":contains(", ":-soup-contains(")
        node = soup.select_one(selector)
    if node is None:
        return None
    return node.get_text(strip=True)


def _parse_css_all_text(html: str, selector: str) -> List[str]:
    if BeautifulSoup is None:
        return []
    soup = BeautifulSoup(html, "html.parser")
    nodes = soup.select(selector)
    return [n.get_text(strip=True) for n in nodes]


def run_model(event: EventData) -> ModelResult:
    return run_league_model(event)


def monte_carlo(
    event: EventData, model: ModelResult, trials: int = 20000, return_samples: bool = False
) -> Dict[str, float]:
    # Simulate outcomes based on the model margin/total distributions for consistency.
    home_wins = 0
    margins = []
    totals = []
    for _ in range(trials):
        margin = random.gauss(model.expected_margin, model.margin_std)
        total = random.gauss(model.expected_total, model.total_std)
        home_wins += 1 if margin > 0 else 0
        margins.append(margin)
        totals.append(total)

    home_win_rate = home_wins / trials
    margin_avg = sum(margins) / trials
    total_avg = sum(totals) / trials
    margin_std = (sum((m - margin_avg) ** 2 for m in margins) / trials) ** 0.5
    total_std = (sum((t - total_avg) ** 2 for t in totals) / trials) ** 0.5
    out = {
        "home_win_rate": home_win_rate,
        "margin_avg": margin_avg,
        "total_avg": total_avg,
        "margin_std": margin_std,
        "total_std": total_std,
    }
    if return_samples:
        out["margin_samples"] = margins
        out["total_samples"] = totals
    return out


def recommend_prop(
    event: EventData, model: ModelResult, prop_preference: Optional[str] = None
) -> PropRecommendation:
    league = event.league
    if prop_preference is not None and prop_preference != "Auto":
        if prop_preference == "Moneyline":
            selection = event.home.name if model.win_prob_home >= 0.5 else event.away.name
            fair_price = _prob_to_american(
                model.win_prob_home if selection == event.home.name else model.win_prob_away
            )
            return PropRecommendation(prop="Moneyline", selection=selection, fair_price_american=fair_price)
        if prop_preference == "Spread":
            selection = event.home.name if model.expected_margin > 0 else event.away.name
            fair_price = _prob_to_american(
                model.win_prob_home if selection == event.home.name else model.win_prob_away
            )
            return PropRecommendation(prop="Spread", selection=selection, fair_price_american=fair_price)
        if prop_preference == "Total":
            selection = "Over" if event.odds.total is None or model.expected_total > event.odds.total else "Under"
            fair_price = _prob_to_american(0.55)
            return PropRecommendation(prop="Total", selection=selection, fair_price_american=fair_price)
        if prop_preference == "Team Total":
            selection = event.home.name if model.expected_margin > 0 else event.away.name
            fair_price = _prob_to_american(
                model.win_prob_home if selection == event.home.name else model.win_prob_away
            )
            return PropRecommendation(prop="Team Total", selection=selection, fair_price_american=fair_price)
        if prop_preference == "Alternative Line":
            selection = event.home.name if model.expected_margin > 0 else event.away.name
            fair_price = _prob_to_american(
                model.win_prob_home if selection == event.home.name else model.win_prob_away
            )
            return PropRecommendation(prop="Alternative Line", selection=selection, fair_price_american=fair_price)

    if league in ("UFC",):
        if model.expected_total >= 2.6:
            prop = "Total Rounds"
            selection = "Over"
            fair_price = _prob_to_american(0.57)
        else:
            prop = "Moneyline"
            selection = event.home.name if model.win_prob_home >= 0.5 else event.away.name
            fair_price = _prob_to_american(
                model.win_prob_home if selection == event.home.name else model.win_prob_away
            )
    elif league in ("WTA",):
        if event.odds.total is not None:
            prop = "Total Games"
            selection = "Over" if model.expected_total > event.odds.total else "Under"
            fair_price = _prob_to_american(0.56)
        else:
            prop = "Moneyline"
            selection = event.home.name if model.win_prob_home >= 0.5 else event.away.name
            fair_price = _prob_to_american(
                model.win_prob_home if selection == event.home.name else model.win_prob_away
            )
    else:
        if league == "NFL" and abs(model.expected_margin) >= 3:
            selection = event.home.name if model.expected_margin > 0 else event.away.name
            prop = "Spread"
            fair_price = _prob_to_american(
                model.win_prob_home if selection == event.home.name else model.win_prob_away
            )
        elif league == "MLB" and event.odds.total is not None:
            prop = "Total Runs"
            selection = "Over" if model.expected_total > event.odds.total else "Under"
            fair_price = _prob_to_american(0.54)
        elif league == "NHL" and event.odds.total is not None:
            prop = "Total Goals"
            selection = "Over" if model.expected_total > event.odds.total else "Under"
            fair_price = _prob_to_american(0.54)
        elif league in ("NBA", "NCAAB") and abs(model.expected_margin) >= 4:
            selection = event.home.name if model.expected_margin > 0 else event.away.name
            prop = "Spread"
            fair_price = _prob_to_american(
                model.win_prob_home if selection == event.home.name else model.win_prob_away
            )
        elif event.odds.total is not None:
            prop = "Total"
            selection = "Over" if model.expected_total > event.odds.total else "Under"
            prob = 0.55
            fair_price = _prob_to_american(prob)
        else:
            prop = "Moneyline"
            selection = event.home.name if model.win_prob_home >= 0.5 else event.away.name
            fair_price = _prob_to_american(
                model.win_prob_home if selection == event.home.name else model.win_prob_away
            )

    return PropRecommendation(prop=prop, selection=selection, fair_price_american=fair_price)


def _find_best_book(event: EventData, rec: PropRecommendation) -> Tuple[Optional[str], Optional[int]]:
    best_book = None
    best_price = None
    selection_aliases = [rec.selection]
    if rec.selection == event.home.name:
        selection_aliases.append("HOME")
    if rec.selection == event.away.name:
        selection_aliases.append("AWAY")
    for book, prices in event.odds.sportsbook_prices.items():
        for selection in selection_aliases:
            key = f"{rec.prop}:{selection}"
            if key not in prices:
                continue
            price = prices[key]
            if best_price is None or price > best_price:
                best_price = price
                best_book = book
    return best_book, best_price


def data_quality_score(event: EventData) -> float:
    fields = REQUIRED_FIELDS.get(event.league, [])
    total = len(fields) * 2  # home + away
    present = 0
    for field in fields:
        if getattr(event.home, field, None) is not None:
            present += 1
        if getattr(event.away, field, None) is not None:
            present += 1
    if total == 0:
        return 0.0
    odds_bonus = 0.0
    if event.odds.moneyline:
        odds_bonus += 10.0
    if event.odds.spread:
        odds_bonus += 5.0
    if event.odds.total is not None:
        odds_bonus += 5.0
    if event.home.injuries_index is not None or event.away.injuries_index is not None:
        odds_bonus += 5.0
    base = 100.0 * present / total
    return min(100.0, base + odds_bonus)


def lineup_impact_grade(event: EventData) -> Dict[str, str]:
    def _score(team: TeamStats) -> float:
        out = team.lineup_out or 0
        q = team.lineup_questionable or 0
        p = team.lineup_probable or 0
        inj = team.injuries_index or 0.0
        return out * 3.0 + q * 1.5 + p * 0.5 + inj * 5.0

    def _grade(score: float) -> str:
        if score >= 8:
            return "High"
        if score >= 4:
            return "Medium"
        if score > 0:
            return "Low"
        return "None"

    home_score = _score(event.home)
    away_score = _score(event.away)
    return {
        "home_grade": _grade(home_score),
        "away_grade": _grade(away_score),
        "home_score": f"{home_score:.1f}",
        "away_score": f"{away_score:.1f}",
    }


def _render_charts(event: EventData, model: ModelResult, mc: Dict[str, float]) -> List[str]:
    if plt is None:
        return []
    _ensure_output_dir()
    outputs = []

    # Win probability chart
    plt.figure(figsize=(6, 4))
    teams = [event.home.name, event.away.name]
    probs = [model.win_prob_home, model.win_prob_away]
    plt.bar(teams, probs, color=["#2E86AB", "#E27D60"])
    plt.title("Win Probabilities")
    plt.ylim(0, 1)
    prob_path = os.path.join(OUTPUT_DIR, f"{event.event_id}_win_probs.png")
    plt.tight_layout()
    plt.savefig(prob_path)
    plt.close()
    outputs.append(prob_path)

    # Monte Carlo summary chart
    plt.figure(figsize=(6, 4))
    metrics = ["Home Win %", "Margin Avg", "Total Avg"]
    values = [mc["home_win_rate"], mc["margin_avg"], mc["total_avg"]]
    plt.bar(metrics, values, color="#3D405B")
    plt.title("Monte Carlo Summary")
    mc_path = os.path.join(OUTPUT_DIR, f"{event.event_id}_mc_summary.png")
    plt.tight_layout()
    plt.savefig(mc_path)
    plt.close()
    outputs.append(mc_path)

    return outputs


def _summarize_event(event: EventData) -> None:
    print("\nEvent Summary")
    print(f"League: {event.league}")
    print(f"Event: {event.away.name} @ {event.home.name}")
    print(f"Last Updated: {event.last_updated}")
    if event.odds.moneyline:
        print(f"Moneyline: {event.odds.moneyline}")
    if event.odds.spread:
        print(f"Spread: {event.odds.spread}")
    if event.odds.total is not None:
        print(f"Total: {event.odds.total}")
    dq = data_quality_score(event)
    print(f"Data Quality Score: {dq:.0f}%")


def _summarize_model(event: EventData, model: ModelResult, mc: Dict[str, float], rec: PropRecommendation) -> None:
    print("\nModel Output")
    print(f"Win Prob: {event.home.name} {model.win_prob_home:.3f} | {event.away.name} {model.win_prob_away:.3f}")
    print(f"Expected Margin: {model.expected_margin:.2f} (std {model.margin_std:.2f})")
    print(f"Expected Total: {model.expected_total:.2f} (std {model.total_std:.2f})")
    mc_conf = 2 * abs(mc["home_win_rate"] - 0.5)
    print(f"Confidence (MC): {mc_conf:.2f}")
    print(f"Model Confidence: {model.confidence:.2f}")

    print("\nMonte Carlo")
    print(f"Home Win %: {mc['home_win_rate']:.3f}")
    print(f"Margin Avg (std): {mc['margin_avg']:.2f} ({mc['margin_std']:.2f})")
    print(f"Total Avg (std): {mc['total_avg']:.2f} ({mc['total_std']:.2f})")

    print("\nRecommendation")
    print(f"Prop: {rec.prop}")
    print(f"Selection: {rec.selection}")
    print(f"Fair Price (American): {rec.fair_price_american}")
    if rec.best_book:
        print(f"Best Book: {rec.best_book} @ {rec.best_book_price}")
    else:
        print("Best Book: Not found in scraped prices")

    print("\nReasoning")
    print(f"- League model: {event.league}")
    if event.home.offense_rating is not None and event.away.offense_rating is not None:
        print(f"- Offense rating: {event.home.name} {event.home.offense_rating} vs {event.away.name} {event.away.offense_rating}")
    if event.home.defense_rating is not None and event.away.defense_rating is not None:
        print(f"- Defense rating: {event.home.name} {event.home.defense_rating} vs {event.away.name} {event.away.defense_rating}")
    if event.home.pace is not None and event.away.pace is not None:
        print(f"- Pace: {event.home.name} {event.home.pace} vs {event.away.name} {event.away.pace}")
    print(f"- MC win rate: {mc['home_win_rate']:.3f} | margin avg {mc['margin_avg']:.2f} | total avg {mc['total_avg']:.2f}")

    dq = data_quality_score(event)
    print(f"- Data quality score: {dq:.0f}% (higher means more inputs present)")
    impact = lineup_impact_grade(event)
    print(f"- Lineup impact grade: {event.home.name} {impact['home_grade']} (score {impact['home_score']}) | {event.away.name} {impact['away_grade']} (score {impact['away_score']})")
    if event.notes:
        print("\nDiagnostics")
        for note in event.notes:
            print(f"- {note}")


def _parse_team_stats_from_sources(
    league: str, team: str, sources: dict, debug_notes: Optional[List[str]] = None
) -> TeamStats:
    stats = TeamStats(name=team)
    for source in sources.get("team_stats", []):
        source_name = source.get("name") or source.get("url", "unknown source")
        source_type = source.get("type", "css")
        url_template = source.get("url", "")
        if "{season}" in url_template:
            season = source.get("season") or str(datetime.utcnow().year)
            url_template = url_template.replace("{season}", str(season))
        url = url_template.format(league=league, team=team)
        if source_type == "espn_api_standings":
            parsed = _parse_espn_nfl_standings(url, team)
            if not parsed:
                if debug_notes is not None:
                    debug_notes.append(f"[team_stats] {league} {team}: no team match in {source_name}")
                continue
            stats.win_pct = parsed.get("win_pct")
            stats.offense_rating = parsed.get("offense_rating")
            stats.defense_rating = parsed.get("defense_rating")
            if debug_notes is not None:
                debug_notes.append(
                    f"[team_stats] {league} {team}: matched '{parsed.get('team')}' from {source_name}"
                )
            continue
        if source_type == "sportsref_cbb_school":
            school_url = _cbb_school_url(team)
            if not school_url:
                if debug_notes is not None:
                    debug_notes.append(f"[team_stats] {league} {team}: school not found in Sports-Reference index")
                continue
            url = school_url
        if source_type == "table" and pd is not None:
            tables = []
            table_id = source.get("table_id")
            if table_id and BeautifulSoup is not None:
                html = _fetch_url(url)
                if html:
                    html = _uncomment_tables(html)
                    soup = BeautifulSoup(html, "html.parser")
                    table = soup.find("table", {"id": table_id})
                    if table is not None:
                        try:
                            tables = pd.read_html(str(table))
                        except Exception:
                            tables = []
            if not tables:
                try:
                    html = _fetch_url(url)
                    if html:
                        html = _uncomment_tables(html)
                        tables = pd.read_html(html)
                    else:
                        tables = pd.read_html(url)
                except Exception:
                    tables = []
            if not tables:
                if debug_notes is not None:
                    debug_notes.append(f"[team_stats] {league} {team}: no tables found from {source_name}")
                continue
            table_index = source.get("table_index", None)
            table_candidates = []
            if table_index is None:
                table_candidates = tables
            else:
                if table_index >= len(tables):
                    if debug_notes is not None:
                        debug_notes.append(f"[team_stats] {league} {team}: table_index {table_index} out of range for {source_name}")
                    continue
                table_candidates = [tables[table_index]]

            matched = False
            first_sample = []
            first_team_col = None
            for df in table_candidates:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = [" ".join([str(c) for c in col if c]) for col in df.columns.to_list()]
                # Normalize common "Unnamed" prefixes from multi-index HTML tables.
                df.columns = [re.sub(r"^Unnamed: \d+_level_\d+\s+", "", str(c)).strip() for c in df.columns]
                team_col = source.get("team_col", "Team")
                if league == "NFL" and "NFL.com Standings" in source_name:
                    # NFL.com standings tables often use division names as the first column header.
                    team_col = df.columns[0]
                if team_col not in df.columns:
                    # Heuristic fallback: pick a likely team-name column.
                    candidates = [str(c) for c in df.columns]
                    team_like = None
                    for col in candidates:
                        c = col.lower().strip()
                        if c.endswith("team"):
                            team_like = col
                            break
                    for col in candidates:
                        c = col.lower()
                        if "conference" in c or "division" in c:
                            continue
                        if "team" in c or c in ("tm", "school", "club"):
                            team_like = col
                            break
                    if team_like is None:
                        best_col = None
                        best_score = -1.0
                        for col in candidates:
                            series = df[col].astype(str)
                            sample = series.head(25)
                            if sample.empty:
                                continue
                            alpha = sample.str.contains(r"[A-Za-z]", na=False).mean()
                            numeric = sample.str.fullmatch(r"[-+]?\d+(\.\d+)?", na=False).mean()
                            conf_ratio = sample.str.contains(r"Conference|Division", case=False, na=False).mean()
                            unique_count = sample.nunique(dropna=True)
                            if unique_count < 5:
                                continue
                            score = alpha - numeric - 0.5 * conf_ratio + 0.02 * unique_count
                            if score > best_score:
                                best_score = score
                                best_col = col
                        team_like = best_col
                    if team_like is None:
                        continue
                    team_col = team_like
                names_raw = df[team_col].astype(str).str.strip()
                names = names_raw[names_raw.str.len() > 0]
                names = names[~names.str.contains("League Average", case=False, na=False)]
                names = names[~names.str.contains("Conference|Division", case=False, na=False)]
                if not first_sample:
                    first_team_col = team_col
                    first_sample = names.head(8).tolist()
                match_name = _best_team_match(team, names.tolist())
                if not match_name:
                    continue
                df["__team_key__"] = df[team_col].astype(str).str.strip()
                row = df[df["__team_key__"] == match_name]
                if row.empty:
                    continue
                row = row.iloc[0].to_dict()
                if debug_notes is not None:
                    debug_notes.append(f"[team_stats] {league} {team}: matched '{match_name}' from {source_name}")
                for field_name, col in source.get("column_map", {}).items():
                    actual_col = _find_column(list(row.keys()), col)
                    if actual_col is None:
                        if debug_notes is not None:
                            debug_notes.append(
                                f"[team_stats] {league} {team}: column '{col}' not found in {source_name}"
                            )
                        continue
                    value = row.get(actual_col)
                    if field_name == "win_pct":
                        stats.win_pct = _safe_float(value)
                    elif field_name == "streak":
                        stats.streak = _safe_int(value)
                    elif field_name == "home_adv":
                        stats.home_adv = _safe_float(value)
                    elif field_name == "away_disadv":
                        stats.away_disadv = _safe_float(value)
                    elif field_name == "offense_rating":
                        stats.offense_rating = _safe_float(value)
                    elif field_name == "defense_rating":
                        stats.defense_rating = _safe_float(value)
                    elif field_name == "pace":
                        stats.pace = _safe_float(value)
                    elif field_name == "injuries_index":
                        stats.injuries_index = _safe_float(value)
                    elif field_name == "rest_days":
                        stats.rest_days = _safe_int(value)
                if debug_notes is not None and value is not None:
                    parsed_val = (
                        stats.win_pct if field_name == "win_pct"
                        else stats.streak if field_name == "streak"
                        else stats.home_adv if field_name == "home_adv"
                        else stats.away_disadv if field_name == "away_disadv"
                        else stats.offense_rating if field_name == "offense_rating"
                        else stats.defense_rating if field_name == "defense_rating"
                        else stats.pace if field_name == "pace"
                        else stats.injuries_index if field_name == "injuries_index"
                        else stats.rest_days if field_name == "rest_days"
                        else None
                    )
                    if parsed_val is None:
                        debug_notes.append(
                            f"[team_stats] {league} {team}: failed parse {field_name}='{value}' from {source_name}"
                        )
                # NFL PF/PA are season totals in most tables; normalize to per-game.
                if league == "NFL":
                    gp = _parse_games_played(row)
                    if gp and gp > 0:
                        if stats.offense_rating is not None:
                            stats.offense_rating = stats.offense_rating / gp
                        if stats.defense_rating is not None:
                            stats.defense_rating = stats.defense_rating / gp
                matched = True
                break
            if not matched:
                if debug_notes is not None:
                    extra = ""
                    if first_sample:
                        extra = f" team_col={first_team_col} sample={first_sample}"
                    debug_notes.append(f"[team_stats] {league} {team}: no team match in {source_name}{extra}")
                continue
            if source_type == "sportsref_cbb_school":
                continue
            continue

        if source_type == "ufcstats_fighter":
            fighter_url = _ufc_fighter_url(team)
            if not fighter_url:
                if debug_notes is not None:
                    debug_notes.append(f"[team_stats] {league} {team}: UFC fighter not found in index")
                continue
            if debug_notes is not None:
                debug_notes.append(f"[team_stats] {league} {team}: UFC fighter URL {fighter_url}")
            url = fighter_url
        html = _fetch_url(url)
        if not html:
            if debug_notes is not None:
                debug_notes.append(f"[team_stats] {league} {team}: no HTML from {source_name}")
            continue
        if source_type == "ufcstats_fighter":
            parsed_any = False
            for field_name, selector in source.get("selectors", {}).items():
                value = _parse_css_text(html, selector)
                if field_name == "offense_rating":
                    stats.offense_rating = _safe_float(value)
                elif field_name == "defense_rating":
                    stats.defense_rating = _safe_float(value)
                elif field_name == "pace":
                    stats.pace = _safe_float(value)
                if value:
                    parsed_any = True
            if not parsed_any or stats.offense_rating is None or stats.defense_rating is None:
                fallback = _parse_ufcstats_fighter(html)
                stats.offense_rating = stats.offense_rating or fallback.get("offense_rating")
                stats.defense_rating = stats.defense_rating or fallback.get("defense_rating")
                stats.pace = stats.pace or fallback.get("pace")
            if debug_notes is not None:
                debug_notes.append(
                    f"[team_stats] {league} {team}: UFC stats slpm={stats.offense_rating} sapm={stats.defense_rating} tdavg={stats.pace}"
                )
            continue
        for field_name, selector in source.get("selectors", {}).items():
            value = _parse_css_text(html, selector)
            if field_name == "win_pct":
                stats.win_pct = _safe_float(value)
            elif field_name == "streak":
                stats.streak = _safe_int(value)
            elif field_name == "home_adv":
                stats.home_adv = _safe_float(value)
            elif field_name == "away_disadv":
                stats.away_disadv = _safe_float(value)
            elif field_name == "offense_rating":
                stats.offense_rating = _safe_float(value)
            elif field_name == "defense_rating":
                stats.defense_rating = _safe_float(value)
            elif field_name == "pace":
                stats.pace = _safe_float(value)
            elif field_name == "injuries_index":
                stats.injuries_index = _safe_float(value)
            elif field_name == "rest_days":
                stats.rest_days = _safe_int(value)
    for source in sources.get("injuries", []):
        source_name = source.get("name") or source.get("url", "unknown source")
        source_type = source.get("type", "css")
        url = source.get("url", "").format(league=league, team=team)
        html = _fetch_url(url)
        if not html:
            if debug_notes is not None:
                debug_notes.append(f"[injuries] {league} {team}: no HTML from {source_name}")
            continue
        if source_type == "espn_injuries":
            parsed = _parse_espn_injuries(html, team)
            if not parsed:
                if debug_notes is not None:
                    debug_notes.append(f"[injuries] {league} {team}: no team section found in {source_name}")
                continue
            stats.injuries_index = parsed.get("injuries_index")
            stats.lineup_out = parsed.get("lineup_out")
            stats.lineup_questionable = parsed.get("lineup_questionable")
            stats.lineup_probable = parsed.get("lineup_probable")
            if debug_notes is not None:
                debug_notes.append(
                    f"[injuries] {league} {team}: out={stats.lineup_out} q={stats.lineup_questionable} p={stats.lineup_probable}"
                )
            continue
        for field_name, selector in source.get("selectors", {}).items():
            value = _parse_css_text(html, selector)
            if field_name == "injuries_index":
                stats.injuries_index = _safe_float(value)
            elif field_name == "lineup_out":
                stats.lineup_out = _safe_int(value)
            elif field_name == "lineup_questionable":
                stats.lineup_questionable = _safe_int(value)
            elif field_name == "lineup_probable":
                stats.lineup_probable = _safe_int(value)
    return stats


def _parse_espn_injuries(html: str, team: str) -> Optional[Dict[str, float]]:
    if BeautifulSoup is None:
        return None
    soup = BeautifulSoup(html, "html.parser")
    target = _normalize_team_key(_clean_team_label(team))
    heading = None
    for tag in soup.find_all(["h2", "h3", "h4", "h5"]):
        text = _clean_team_label(tag.get_text(" ", strip=True))
        if not text:
            continue
        norm = _normalize_team_key(text)
        if norm == target or target in norm or norm in target:
            heading = tag
            break
    if heading is None:
        # Fallback: scan tables for a Team + Status header and filter rows by team.
        for table in soup.find_all("table"):
            rows = table.find_all("tr")
            if not rows:
                continue
            headers = [th.get_text(" ", strip=True) for th in rows[0].find_all(["th", "td"])]
            team_idx = None
            status_idx = None
            for idx, header in enumerate(headers):
                h = header.lower()
                if team_idx is None and "team" in h:
                    team_idx = idx
                if status_idx is None and "status" in h:
                    status_idx = idx
            if status_idx is None:
                continue

            out = 0
            questionable = 0
            probable = 0
            injury_score = 0.0
            matched_rows = 0
            for row in rows[1:]:
                cols = [td.get_text(" ", strip=True) for td in row.find_all("td")]
                if not cols or status_idx >= len(cols):
                    continue
                team_hit = False
                if team_idx is not None and team_idx < len(cols):
                    norm_team = _normalize_team_key(_clean_team_label(cols[team_idx]))
                    team_hit = norm_team == target or target in norm_team or norm_team in target
                if not team_hit:
                    for c in cols:
                        norm_cell = _normalize_team_key(_clean_team_label(c))
                        if norm_cell == target or target in norm_cell or norm_cell in target:
                            team_hit = True
                            break
                if not team_hit:
                    continue
                matched_rows += 1
                status = cols[status_idx].strip().lower()
                if not status:
                    continue
                if "out for season" in status:
                    out += 1
                    injury_score += 6.0
                elif "injured reserve" in status or status == "ir":
                    out += 1
                    injury_score += 3.5
                elif "out" == status or status.startswith("out"):
                    out += 1
                    injury_score += 3.0
                elif "doubtful" in status:
                    out += 1
                    injury_score += 2.5
                elif "questionable" in status or "day-to-day" in status:
                    questionable += 1
                    injury_score += 1.5
                elif "probable" in status:
                    probable += 1
                    injury_score += 0.5
                else:
                    questionable += 1
                    injury_score += 1.0
            if matched_rows > 0:
                return {
                    "lineup_out": out,
                    "lineup_questionable": questionable,
                    "lineup_probable": probable,
                    "injuries_index": injury_score,
                }
        return None
    table = heading.find_next("table")
    if table is None:
        return None
    rows = table.find_all("tr")
    if not rows:
        return None
    headers = [th.get_text(" ", strip=True) for th in rows[0].find_all(["th", "td"])]
    status_idx = None
    for idx, header in enumerate(headers):
        if "status" in header.lower():
            status_idx = idx
            break
    if status_idx is None:
        status_idx = min(3, len(headers) - 1)

    out = 0
    questionable = 0
    probable = 0
    injury_score = 0.0
    for row in rows[1:]:
        cols = [td.get_text(" ", strip=True) for td in row.find_all("td")]
        if not cols or status_idx >= len(cols):
            continue
        status = cols[status_idx].strip().lower()
        if not status:
            continue
        if "out for season" in status:
            out += 1
            injury_score += 6.0
        elif "injured reserve" in status or status == "ir":
            out += 1
            injury_score += 3.5
        elif "out" == status or status.startswith("out"):
            out += 1
            injury_score += 3.0
        elif "doubtful" in status:
            out += 1
            injury_score += 2.5
        elif "questionable" in status or "day-to-day" in status:
            questionable += 1
            injury_score += 1.5
        elif "probable" in status:
            probable += 1
            injury_score += 0.5
        else:
            questionable += 1
            injury_score += 1.0

    return {
        "lineup_out": out,
        "lineup_questionable": questionable,
        "lineup_probable": probable,
        "injuries_index": injury_score,
    }


def _parse_odds_from_sources(
    league: str, event_id: str, sources: dict, debug_notes: Optional[List[str]] = None
) -> EventOdds:
    odds = EventOdds()
    for source in sources.get("odds", []):
        source_name = source.get("name") or source.get("url", "unknown source")
        url = source.get("url", "").format(league=league, event_id=event_id)
        html = _fetch_url(url)
        if not html:
            if debug_notes is not None:
                debug_notes.append(f"[odds] {league} {event_id}: no HTML from {source_name}")
            continue
        for field_name, selector in source.get("selectors", {}).items():
            value = _parse_css_text(html, selector)
            if field_name.startswith("moneyline:"):
                team = field_name.split(":", 1)[1]
                odds.moneyline[team] = _safe_int(value) or 0
            elif field_name.startswith("spread:"):
                team = field_name.split(":", 1)[1]
                odds.spread[team] = _safe_float(value) or 0.0
            elif field_name == "total":
                odds.total = _safe_float(value)
            elif field_name == "total_over_odds":
                odds.total_over_odds = _safe_int(value)
            elif field_name == "total_under_odds":
                odds.total_under_odds = _safe_int(value)

    for source in sources.get("sportsbooks", []):
        book_name = source.get("book")
        source_name = source.get("name") or source.get("url", "unknown source")
        url = source.get("url", "").format(league=league, event_id=event_id)
        html = _fetch_url(url)
        if not html:
            if debug_notes is not None:
                debug_notes.append(f"[sportsbooks] {league} {event_id}: no HTML from {source_name}")
            continue
        odds.sportsbook_prices[book_name] = {}
        for prop_key, selector in source.get("selectors", {}).items():
            value = _parse_css_text(html, selector)
            odds.sportsbook_prices[book_name][prop_key] = _safe_int(value) or 0

    if debug_notes is not None and (odds.moneyline or odds.spread or odds.total is not None):
        debug_notes.append(
            f"[odds] {league} {event_id}: moneyline={bool(odds.moneyline)} spread={bool(odds.spread)} total={odds.total}"
        )

    return odds


def _build_event(
    league: str,
    event_id: str,
    home: str,
    away: str,
    sources: dict,
    covers_matchup_url: Optional[str] = None,
) -> EventData:
    debug_notes: List[str] = []
    home_stats = _parse_team_stats_from_sources(league, home, sources, debug_notes)
    away_stats = _parse_team_stats_from_sources(league, away, sources, debug_notes)
    odds = _parse_odds_from_sources(league, event_id, sources, debug_notes)

    if covers_matchup_url:
        away2, home2, covers_odds = scrape_covers_matchup(covers_matchup_url)
        if away2 and home2:
            away = away2
            home = home2
            home_stats.name = home
            away_stats.name = away
        if covers_odds.moneyline or covers_odds.spread or covers_odds.total:
            odds = covers_odds
        debug_notes.append(
            f"[covers] {league}: moneyline={bool(covers_odds.moneyline)} spread={bool(covers_odds.spread)} total={covers_odds.total}"
        )

    return EventData(
        league=league,
        event_id=event_id or "covers_matchup",
        home=home_stats,
        away=away_stats,
        odds=odds,
        last_updated=datetime.utcnow().isoformat(),
        notes=debug_notes,
    )


def _load_prompt() -> Tuple[str, str, str, str, Optional[str]]:
    league = input(f"League {LEAGUES}: ").strip().upper()
    if league not in LEAGUES:
        raise ValueError(f"Unsupported league: {league}")
    event_id = input("Event ID (from your source URLs, optional): ").strip()
    covers_url = input("Covers matchup URL (optional): ").strip()
    away = input("Away Team/Fighter: ").strip()
    home = input("Home Team/Fighter: ").strip()
    return league, event_id, home, away, covers_url or None


def main() -> int:
    print("SMB Sports Console - Per-Event Analysis")
    print("Configure your public URLs in data_sources.json first.")

    try:
        league, event_id, home, away, covers_url = _load_prompt()
    except Exception as exc:
        print(f"Input error: {exc}")
        return 1

    try:
        sources = _load_sources().get(league, {})
    except Exception as exc:
        print(f"Source config error: {exc}")
        return 1

    event = _build_event(league, event_id, home, away, sources, covers_matchup_url=covers_url)
    _summarize_event(event)

    model = run_model(event)
    mc = monte_carlo(event, model)
    rec = recommend_prop(event, model)
    best_book, best_price = _find_best_book(event, rec)
    if best_book:
        rec.best_book = best_book
        rec.best_book_price = best_price

    _summarize_model(event, model, mc, rec)

    charts = _render_charts(event, model, mc)
    if charts:
        print("\nCharts")
        for path in charts:
            print(f"Saved: {path}")
    else:
        print("\nCharts not generated (matplotlib not available).")

    return 0


def build_event_for_gui(
    league: str,
    event_id: str,
    home: str,
    away: str,
    covers_matchup_url: Optional[str] = None,
) -> EventData:
    sources = _load_sources().get(league, {})
    return _build_event(
        league=league,
        event_id=event_id,
        home=home,
        away=away,
        sources=sources,
        covers_matchup_url=covers_matchup_url,
    )


if __name__ == "__main__":
    raise SystemExit(main())
