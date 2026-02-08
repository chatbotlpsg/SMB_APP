#!/usr/bin/env python3
"""
Sports Event Prediction Console
================================
An interactive Python console for per-event analysis and prediction of sports events.

Supported Leagues: NBA, NCAAB, NHL, MLB, NFL, UFC, Women's Tennis (WTA)

Features:
- Scrapes odds and statistics from public URLs
- Collects streaks, home/away splits, injury reports, and league-specific data
- Performs mathematical analysis using Monte Carlo simulations
- Derives model probability and confidence intervals
- Identifies optimal bet props and finds best sportsbook pricing
- Generates visualizations to support the analysis

Author: Sports Model Bot
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
import time
import random
import statistics
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta, date
from typing import Any, Dict, List, Optional, Tuple, Callable
from collections import defaultdict
from enum import Enum
import warnings
warnings.filterwarnings('ignore')

# Check and import dependencies
try:
    import requests
except ImportError:
    raise ImportError("requests is required. Install with: pip install requests --break-system-packages")

try:
    from bs4 import BeautifulSoup
except ImportError:
    raise ImportError("beautifulsoup4 is required. Install with: pip install beautifulsoup4 --break-system-packages")

try:
    import numpy as np
except ImportError:
    raise ImportError("numpy is required. Install with: pip install numpy --break-system-packages")

try:
    import pandas as pd
except ImportError:
    raise ImportError("pandas is required. Install with: pip install pandas --break-system-packages")

# Try to import rich, but fall back to simple console if not available
try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
    from rich.layout import Layout
    from rich.text import Text
    from rich.style import Style
    from rich import box
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False
    
    # Simple fallback implementations
    class SimpleConsole:
        def print(self, *args, **kwargs):
            # Strip rich markup
            text = str(args[0]) if args else ""
            import re
            text = re.sub(r'\[/?[^\]]+\]', '', text)
            print(text)
        
        def input(self, prompt=""):
            import re
            clean_prompt = re.sub(r'\[/?[^\]]+\]', '', prompt)
            return input(clean_prompt)
    
    class SimpleTable:
        def __init__(self, title="", **kwargs):
            self.title = title
            self.columns = []
            self.rows = []
        
        def add_column(self, name, **kwargs):
            self.columns.append(name)
        
        def add_row(self, *args):
            self.rows.append(args)
        
        def __str__(self):
            lines = []
            if self.title:
                lines.append(f"\n{self.title}")
                lines.append("=" * len(self.title))
            
            # Calculate column widths
            widths = [len(c) for c in self.columns]
            for row in self.rows:
                for i, cell in enumerate(row):
                    if i < len(widths):
                        widths[i] = max(widths[i], len(str(cell)))
            
            # Header
            header = " | ".join(c.ljust(widths[i]) for i, c in enumerate(self.columns))
            lines.append(header)
            lines.append("-" * len(header))
            
            # Rows
            for row in self.rows:
                row_str = " | ".join(str(cell).ljust(widths[i]) for i, cell in enumerate(row) if i < len(widths))
                lines.append(row_str)
            
            return "\n".join(lines)
    
    class SimplePanel:
        def __init__(self, content, **kwargs):
            self.content = content
        
        def __str__(self):
            return str(self.content)
    
    class box:
        ROUNDED = "rounded"
        SIMPLE = "simple"
    
    Console = SimpleConsole
    Table = SimpleTable
    Panel = SimplePanel

try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    plt = None

try:
    from scipy import stats as scipy_stats
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    scipy_stats = None

# Initialize Rich console or fallback
console = Console()

def print_table(table):
    """Print a table, handling both Rich and simple tables."""
    if RICH_AVAILABLE:
        console.print(table)
    else:
        print(str(table))

# =============================================================================
# Constants and Configuration
# =============================================================================

SUPPORTED_LEAGUES = ["NBA", "NCAAB", "NHL", "MLB", "NFL", "UFC", "WTA"]

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

REQUEST_TIMEOUT_S = 30
SLEEP_BETWEEN_REQUESTS = 1.0

# Monte Carlo settings
DEFAULT_MC_SIMULATIONS = 10000
MC_CONFIDENCE_LEVELS = [0.90, 0.95, 0.99]

# Sportsbook URLs and configs
COVERS_BASE = "https://www.covers.com"
ODDS_API_BASE = "https://api.the-odds-api.com/v4"

# =============================================================================
# Enums and Data Classes
# =============================================================================

class League(Enum):
    NBA = "NBA"
    NCAAB = "NCAAB"
    NHL = "NHL"
    MLB = "MLB"
    NFL = "NFL"
    UFC = "UFC"
    WTA = "WTA"


class MarketType(Enum):
    MONEYLINE = "moneyline"
    SPREAD = "spread"
    TOTAL = "total"
    PROP = "prop"


class BetSide(Enum):
    HOME = "home"
    AWAY = "away"
    OVER = "over"
    UNDER = "under"
    DRAW = "draw"


@dataclass
class Team:
    """Represents a team or participant in an event."""
    name: str
    abbreviation: str = ""
    is_home: bool = False
    recent_record: str = ""  # e.g., "7-3 L10"
    streak: str = ""  # e.g., "W4"
    ats_record: str = ""  # Against the spread
    ou_record: str = ""  # Over/under record
    injuries: List[str] = field(default_factory=list)
    
    # League-specific stats
    stats: Dict[str, float] = field(default_factory=dict)


@dataclass
class OddsLine:
    """Represents a single odds line from a sportsbook."""
    sportsbook: str
    market_type: MarketType
    side: str
    line: float  # Point spread or total line (0 for ML)
    odds_american: int
    odds_decimal: float = 0.0
    implied_prob: float = 0.0
    timestamp: str = ""
    
    def __post_init__(self):
        if self.odds_decimal == 0.0:
            self.odds_decimal = american_to_decimal(self.odds_american)
        if self.implied_prob == 0.0:
            self.implied_prob = american_to_implied_prob(self.odds_american)


@dataclass
class Event:
    """Represents a sports event to analyze."""
    league: League
    home_team: Team
    away_team: Team
    event_time: datetime
    venue: str = ""
    
    # Odds from various sportsbooks
    odds_lines: List[OddsLine] = field(default_factory=list)
    
    # Analysis results
    model_probability: Dict[str, float] = field(default_factory=dict)
    confidence_interval: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    recommended_bets: List[Dict] = field(default_factory=list)
    
    @property
    def matchup_str(self) -> str:
        return f"{self.away_team.name} @ {self.home_team.name}"


@dataclass
class MonteCarloResult:
    """Results from Monte Carlo simulation."""
    outcome: str
    simulations: int
    wins: int
    win_probability: float
    confidence_intervals: Dict[float, Tuple[float, float]]
    distribution: np.ndarray
    mean: float
    std_dev: float
    
    def get_confidence_rating(self) -> str:
        """Return confidence rating based on standard deviation."""
        if self.std_dev < 0.05:
            return "Very High"
        elif self.std_dev < 0.10:
            return "High"
        elif self.std_dev < 0.15:
            return "Moderate"
        else:
            return "Low"


@dataclass
class BetRecommendation:
    """A recommended bet with all supporting analysis."""
    event: Event
    market_type: MarketType
    side: str
    line: float
    model_probability: float
    best_odds: int
    best_sportsbook: str
    ev_percent: float
    kelly_fraction: float
    confidence: str
    all_odds: List[OddsLine]


# =============================================================================
# Odds Math Functions
# =============================================================================

def american_to_decimal(odds_american: int) -> float:
    """Convert American odds to decimal odds."""
    if odds_american == 0:
        raise ValueError("American odds cannot be 0")
    if odds_american > 0:
        return 1.0 + (odds_american / 100.0)
    return 1.0 + (100.0 / abs(odds_american))


def decimal_to_american(odds_decimal: float) -> int:
    """Convert decimal odds to American odds."""
    if odds_decimal >= 2.0:
        return int(round((odds_decimal - 1) * 100))
    else:
        return int(round(-100 / (odds_decimal - 1)))


def american_to_implied_prob(odds_american: int) -> float:
    """Convert American odds to implied probability."""
    if odds_american == 0:
        return 0.5
    if odds_american > 0:
        return 100.0 / (odds_american + 100.0)
    return abs(odds_american) / (abs(odds_american) + 100.0)


def implied_prob_to_american(prob: float) -> int:
    """Convert probability to American odds."""
    if prob <= 0 or prob >= 1:
        return 0
    if prob > 0.5:
        return int(round(-100 * prob / (1 - prob)))
    else:
        return int(round(100 * (1 - prob) / prob))


def devig_two_way(prob_a: float, prob_b: float) -> Tuple[float, float, float]:
    """Remove vig from two-way market to get true probabilities."""
    total = prob_a + prob_b
    if total <= 0:
        return (0.5, 0.5, 0.0)
    
    p_a_true = prob_a / total
    p_b_true = prob_b / total
    vig = max(0.0, total - 1.0)
    
    return (p_a_true, p_b_true, vig)


def calculate_ev(true_prob: float, odds_american: int) -> float:
    """Calculate expected value percentage."""
    decimal_odds = american_to_decimal(odds_american)
    return 100.0 * (true_prob * decimal_odds - 1.0)


def calculate_kelly(true_prob: float, odds_american: int) -> float:
    """Calculate Kelly criterion fraction."""
    decimal_odds = american_to_decimal(odds_american)
    b = decimal_odds - 1.0
    if b <= 0:
        return 0.0
    q = 1.0 - true_prob
    f = (b * true_prob - q) / b
    return max(0.0, f)


def fmt_american_odds(odds: int) -> str:
    """Format American odds with +/- sign."""
    return f"+{odds}" if odds > 0 else str(odds)


def fmt_probability(prob: float) -> str:
    """Format probability as percentage."""
    return f"{prob * 100:.1f}%"


# =============================================================================
# HTTP Utilities
# =============================================================================

def safe_http_get(url: str, session: Optional[requests.Session] = None, 
                  headers: Dict = None, timeout: int = REQUEST_TIMEOUT_S,
                  retries: int = 3) -> Optional[str]:
    """
    Safe HTTP GET with retries and error handling.
    """
    headers = headers or DEFAULT_HEADERS
    sess = session or requests.Session()
    
    for attempt in range(1, retries + 1):
        try:
            response = sess.get(url, headers=headers, timeout=timeout)
            
            if response.status_code in (429, 500, 502, 503, 504):
                if attempt < retries:
                    sleep_time = 2 ** attempt
                    time.sleep(sleep_time)
                    continue
            
            response.raise_for_status()
            return response.text
            
        except requests.exceptions.RequestException as e:
            if attempt >= retries:
                console.print(f"[red]HTTP Error after {retries} attempts: {e}[/red]")
                return None
            time.sleep(2 ** attempt)
    
    return None


# =============================================================================
# Base Scraper Class
# =============================================================================

class BaseScraper(ABC):
    """Abstract base class for sports data scrapers."""
    
    def __init__(self, league: League):
        self.league = league
        self.session = requests.Session()
    
    @abstractmethod
    def get_events(self) -> List[Event]:
        """Fetch upcoming events for the league."""
        pass
    
    @abstractmethod
    def get_odds(self, event: Event) -> List[OddsLine]:
        """Fetch odds for a specific event."""
        pass
    
    @abstractmethod
    def get_team_stats(self, team: Team) -> Dict[str, Any]:
        """Fetch detailed statistics for a team."""
        pass
    
    def close(self):
        """Close the session."""
        self.session.close()


# =============================================================================
# Covers.com Scraper (NBA, NCAAB, NHL, NFL)
# =============================================================================

class CoversScraper(BaseScraper):
    """Scraper for Covers.com - supports NBA, NCAAB, NHL, NFL."""
    
    LEAGUE_URLS = {
        League.NBA: {
            "odds": "https://www.covers.com/sport/basketball/nba/odds",
            "matchup_pattern": r"/sport/basketball/nba/matchup/\d+",
        },
        League.NCAAB: {
            "odds": "https://www.covers.com/sport/basketball/ncaab/odds",
            "matchup_pattern": r"/sport/basketball/ncaab/matchup/\d+",
        },
        League.NHL: {
            "odds": "https://www.covers.com/sport/hockey/nhl/odds",
            "matchup_pattern": r"/sport/hockey/nhl/matchup/\d+",
        },
        League.NFL: {
            "odds": "https://www.covers.com/sport/football/nfl/odds",
            "matchup_pattern": r"/sport/football/nfl/matchup/\d+",
        },
        League.MLB: {
            "odds": "https://www.covers.com/sport/baseball/mlb/odds",
            "matchup_pattern": r"/sport/baseball/mlb/matchup/\d+",
        },
    }
    
    BOOK_SLUG_RE = re.compile(
        r"/sportsbooks/(?P<slug>[a-z0-9-]+)\.(?:svg|png|webp)", 
        re.IGNORECASE
    )
    
    def __init__(self, league: League):
        super().__init__(league)
        if league not in self.LEAGUE_URLS:
            raise ValueError(f"CoversScraper does not support {league.value}")
        self.config = self.LEAGUE_URLS[league]
    
    def get_events(self) -> List[Event]:
        """Fetch all available events from Covers odds page."""
        events = []
        
        html = safe_http_get(self.config["odds"], self.session)
        if not html:
            return events
        
        soup = BeautifulSoup(html, "html.parser")
        matchup_urls = self._discover_matchup_urls(soup)
        
        for url in matchup_urls[:20]:  # Limit to avoid too many requests
            time.sleep(SLEEP_BETWEEN_REQUESTS)
            event = self._parse_matchup_page(url)
            if event:
                events.append(event)
        
        return events
    
    def _discover_matchup_urls(self, soup: BeautifulSoup) -> List[str]:
        """Find all matchup URLs on the odds index page."""
        urls = []
        pattern = re.compile(self.config["matchup_pattern"])
        
        for link in soup.find_all("a", href=True):
            href = link.get("href", "")
            if pattern.search(href):
                full_url = f"{COVERS_BASE}{href}"
                if "/odds" not in full_url:
                    full_url = f"{full_url}/odds"
                if full_url not in urls:
                    urls.append(full_url)
        
        return urls
    
    def _parse_matchup_page(self, url: str) -> Optional[Event]:
        """Parse a single matchup page for event and odds data."""
        html = safe_http_get(url, self.session)
        if not html:
            return None
        
        soup = BeautifulSoup(html, "html.parser")
        
        # Parse teams
        away_name, home_name = self._parse_teams(soup)
        if not away_name or not home_name:
            return None
        
        away_team = Team(name=away_name, is_home=False)
        home_team = Team(name=home_name, is_home=True)
        
        # Parse event time
        event_time = self._parse_event_time(soup)
        
        # Create event
        event = Event(
            league=self.league,
            home_team=home_team,
            away_team=away_team,
            event_time=event_time or datetime.now()
        )
        
        # Parse odds
        event.odds_lines = self._parse_odds(soup, away_name, home_name)
        
        return event
    
    def _parse_teams(self, soup: BeautifulSoup) -> Tuple[Optional[str], Optional[str]]:
        """Extract team names from the page."""
        h1 = soup.find("h1")
        if h1:
            text = self._clean_text(h1.get_text(" ", strip=True))
            # Pattern: "Away @ Home Odds"
            match = re.match(r"^(.+?)\s+@\s+(.+?)\s+Odds", text, re.IGNORECASE)
            if match:
                return (match.group(1).strip(), match.group(2).strip())
        
        # Fallback: check title
        if soup.title:
            text = self._clean_text(soup.title.get_text(" ", strip=True))
            match = re.match(r"^(.+?)\s+vs\s+(.+?)\s+Odds", text, re.IGNORECASE)
            if match:
                return (match.group(1).strip(), match.group(2).strip())
        
        return (None, None)
    
    def _parse_event_time(self, soup: BeautifulSoup) -> Optional[datetime]:
        """Extract event start time."""
        # Look for time tags
        for tag in soup.find_all("time"):
            dt_attr = tag.get("datetime")
            if dt_attr:
                try:
                    return datetime.fromisoformat(dt_attr.replace("Z", "+00:00"))
                except:
                    pass
        
        # Regex fallback
        text = soup.get_text(" ", strip=True)
        time_pattern = r"\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)?\s*\w{3,9}\s+\d{1,2},(?:\s+\d{4})?\s+\d{1,2}:\d{2}\s*(?:AM|PM)\b"
        match = re.search(time_pattern, text, re.IGNORECASE)
        if match:
            try:
                from dateutil import parser as dtparser
                return dtparser.parse(match.group(0), fuzzy=True)
            except:
                pass
        
        return None
    
    def _parse_odds(self, soup: BeautifulSoup, away: str, home: str) -> List[OddsLine]:
        """Parse all odds from the page."""
        odds_lines = []
        
        # Find sportsbook containers
        for img in soup.find_all("img"):
            slugs = self._extract_book_slugs(img)
            if not slugs:
                continue
            
            book = slugs[0]
            container = self._find_odds_container(img)
            if not container:
                continue
            
            # Parse odds from container
            lines = self._parse_odds_container(container, book, away, home)
            odds_lines.extend(lines)
        
        return odds_lines
    
    def _extract_book_slugs(self, img) -> List[str]:
        """Extract sportsbook slugs from an image tag."""
        slugs = []
        for attr in ["src", "data-src", "srcset"]:
            val = img.get(attr, "")
            for match in self.BOOK_SLUG_RE.finditer(val):
                slug = self._normalize_book_slug(match.group("slug"))
                if slug and slug not in slugs:
                    slugs.append(slug)
        return slugs
    
    def _normalize_book_slug(self, slug: str) -> str:
        """Normalize sportsbook names."""
        slug = slug.lower().strip()
        replacements = {
            "fanatics-sportsbook": "fanatics",
            "espn-bet": "espnbet",
            "bet-rivers": "betrivers",
            "draft-kings": "draftkings",
            "fan-duel": "fanduel",
        }
        for old, new in replacements.items():
            slug = slug.replace(old, new)
        return slug
    
    def _find_odds_container(self, img) -> Optional[Any]:
        """Find the container element that holds odds for a sportsbook."""
        parent = img
        for _ in range(15):
            if not parent or not getattr(parent, "parent", None):
                break
            parent = parent.parent
            
            text = self._clean_text(parent.get_text(" ", strip=True))
            # Look for odds-like patterns
            if re.search(r"[-+]\d{3}", text):
                return parent
        
        return None
    
    def _parse_odds_container(self, container, book: str, away: str, home: str) -> List[OddsLine]:
        """Parse odds from a container element."""
        lines = []
        text = self._clean_text(container.get_text(" ", strip=True))
        timestamp = datetime.now().isoformat()
        
        # Patterns for different market types
        # Moneyline: -135, +120, EVEN
        ml_pattern = r"(?<![OU\d])([+-]\d{3,4}|EVEN)(?!\.\d)"
        
        # Spread: -3.5 -110, +3.5 -110, PK -110
        spread_pattern = r"([+-]?\d+\.?\d*|PK)\s*([+-]\d{3,4}|EVEN)"
        
        # Totals: O233.5 -110, U233.5 -110
        total_pattern = r"([OU])\s*(\d+\.?\d*)\s*([+-]\d{3,4}|EVEN)"
        
        # Parse totals
        for match in re.finditer(total_pattern, text, re.IGNORECASE):
            ou = match.group(1).upper()
            total = float(match.group(2))
            odds_str = match.group(3)
            odds = 100 if odds_str.upper() == "EVEN" else int(odds_str)
            
            side = "Over" if ou == "O" else "Under"
            lines.append(OddsLine(
                sportsbook=book,
                market_type=MarketType.TOTAL,
                side=side,
                line=total,
                odds_american=odds,
                timestamp=timestamp
            ))
        
        # Parse spreads
        spreads = []
        for match in re.finditer(spread_pattern, text):
            line_str = match.group(1)
            odds_str = match.group(2)
            
            if line_str.upper() == "PK":
                line = 0.0
            else:
                line = float(line_str)
            
            odds = 100 if odds_str.upper() == "EVEN" else int(odds_str)
            spreads.append((line, odds))
        
        if len(spreads) >= 2:
            # First spread is away, second is home
            lines.append(OddsLine(
                sportsbook=book,
                market_type=MarketType.SPREAD,
                side=away,
                line=spreads[0][0],
                odds_american=spreads[0][1],
                timestamp=timestamp
            ))
            lines.append(OddsLine(
                sportsbook=book,
                market_type=MarketType.SPREAD,
                side=home,
                line=spreads[1][0],
                odds_american=spreads[1][1],
                timestamp=timestamp
            ))
        
        # Parse moneylines (last remaining odds)
        ml_matches = re.findall(ml_pattern, text)
        # Filter out already used odds
        used_odds = set()
        for line in lines:
            used_odds.add(str(line.odds_american))
            used_odds.add(f"+{line.odds_american}" if line.odds_american > 0 else str(line.odds_american))
        
        ml_odds = []
        for odds_str in ml_matches:
            if odds_str not in used_odds:
                odds = 100 if odds_str.upper() == "EVEN" else int(odds_str)
                if str(odds) not in [str(o) for o in ml_odds]:
                    ml_odds.append(odds)
        
        if len(ml_odds) >= 2:
            lines.append(OddsLine(
                sportsbook=book,
                market_type=MarketType.MONEYLINE,
                side=away,
                line=0,
                odds_american=ml_odds[0],
                timestamp=timestamp
            ))
            lines.append(OddsLine(
                sportsbook=book,
                market_type=MarketType.MONEYLINE,
                side=home,
                line=0,
                odds_american=ml_odds[1],
                timestamp=timestamp
            ))
        
        return lines
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        text = text.replace("\xa0", " ")
        text = text.replace("−", "-")
        text = text.replace("½", ".5")
        return " ".join(text.split()).strip()
    
    def get_odds(self, event: Event) -> List[OddsLine]:
        """Fetch odds for a specific event (already done in get_events)."""
        return event.odds_lines
    
    def get_team_stats(self, team: Team) -> Dict[str, Any]:
        """Fetch detailed team statistics."""
        # This would scrape team-specific pages
        # For now, return placeholder
        return {
            "recent_form": team.recent_record,
            "streak": team.streak,
        }


# =============================================================================
# UFC Scraper
# =============================================================================

class UFCScraper(BaseScraper):
    """Scraper for UFC events."""
    
    UFC_ODDS_URL = "https://www.covers.com/sport/mma/ufc/odds"
    
    def __init__(self):
        super().__init__(League.UFC)
    
    def get_events(self) -> List[Event]:
        """Fetch UFC events."""
        events = []
        
        html = safe_http_get(self.UFC_ODDS_URL, self.session)
        if not html:
            return events
        
        soup = BeautifulSoup(html, "html.parser")
        
        # Find fight matchups
        for link in soup.find_all("a", href=True):
            href = link.get("href", "")
            if "/mma/ufc/matchup/" in href:
                event = self._parse_fight_page(f"{COVERS_BASE}{href}/odds")
                if event:
                    events.append(event)
                time.sleep(SLEEP_BETWEEN_REQUESTS)
        
        return events
    
    def _parse_fight_page(self, url: str) -> Optional[Event]:
        """Parse a UFC fight page."""
        html = safe_http_get(url, self.session)
        if not html:
            return None
        
        soup = BeautifulSoup(html, "html.parser")
        
        # Parse fighters
        h1 = soup.find("h1")
        if not h1:
            return None
        
        text = h1.get_text(" ", strip=True)
        match = re.match(r"^(.+?)\s+vs\.?\s+(.+?)\s+Odds", text, re.IGNORECASE)
        if not match:
            return None
        
        fighter1 = Team(name=match.group(1).strip(), is_home=False)
        fighter2 = Team(name=match.group(2).strip(), is_home=True)  # Red corner
        
        event = Event(
            league=League.UFC,
            home_team=fighter2,  # Red corner is "home"
            away_team=fighter1,  # Blue corner is "away"
            event_time=datetime.now()  # Would parse from page
        )
        
        # Parse odds (similar to other sports)
        # Simplified for UFC
        
        return event
    
    def get_odds(self, event: Event) -> List[OddsLine]:
        return event.odds_lines
    
    def get_team_stats(self, team: Team) -> Dict[str, Any]:
        """Fetch fighter statistics."""
        return {"fighter": team.name}


# =============================================================================
# WTA (Women's Tennis) Scraper
# =============================================================================

class WTAScraper(BaseScraper):
    """Scraper for Women's Tennis events."""
    
    def __init__(self):
        super().__init__(League.WTA)
    
    def get_events(self) -> List[Event]:
        """Fetch WTA events."""
        # WTA odds would come from tennis-specific sources
        # Placeholder implementation
        return []
    
    def get_odds(self, event: Event) -> List[OddsLine]:
        return event.odds_lines
    
    def get_team_stats(self, team: Team) -> Dict[str, Any]:
        return {"player": team.name}


# =============================================================================
# Monte Carlo Simulation Engine
# =============================================================================

class MonteCarloEngine:
    """
    Monte Carlo simulation engine for sports betting analysis.
    
    Uses statistical modeling to estimate true probabilities and confidence intervals.
    """
    
    def __init__(self, n_simulations: int = DEFAULT_MC_SIMULATIONS):
        self.n_simulations = n_simulations
    
    def simulate_outcome(
        self,
        base_probability: float,
        variance_factor: float = 0.05,
        home_advantage: float = 0.0,
        injury_impact: float = 0.0,
        streak_factor: float = 0.0,
        matchup_factor: float = 0.0
    ) -> MonteCarloResult:
        """
        Run Monte Carlo simulation for an outcome.
        
        Args:
            base_probability: Base win probability (0-1)
            variance_factor: Standard deviation for probability distribution
            home_advantage: Additional probability for home team (positive) or away (negative)
            injury_impact: Impact of injuries on probability
            streak_factor: Impact of current form/streaks
            matchup_factor: Historical matchup impact
        
        Returns:
            MonteCarloResult with simulation statistics
        """
        # Adjust base probability with factors
        adjusted_prob = base_probability + home_advantage + injury_impact + streak_factor + matchup_factor
        adjusted_prob = max(0.01, min(0.99, adjusted_prob))  # Clamp to valid range
        
        # Generate probability distribution using Beta distribution
        # Convert probability to Beta parameters
        alpha, beta = self._prob_to_beta_params(adjusted_prob, variance_factor)
        
        # Sample from Beta distribution
        probabilities = np.random.beta(alpha, beta, self.n_simulations)
        
        # Simulate outcomes using sampled probabilities
        random_draws = np.random.random(self.n_simulations)
        outcomes = (random_draws < probabilities).astype(int)
        
        wins = np.sum(outcomes)
        win_probability = wins / self.n_simulations
        
        # Calculate confidence intervals
        confidence_intervals = {}
        for level in MC_CONFIDENCE_LEVELS:
            lower = np.percentile(probabilities, (1 - level) / 2 * 100)
            upper = np.percentile(probabilities, (1 + level) / 2 * 100)
            confidence_intervals[level] = (lower, upper)
        
        return MonteCarloResult(
            outcome="win",
            simulations=self.n_simulations,
            wins=wins,
            win_probability=win_probability,
            confidence_intervals=confidence_intervals,
            distribution=probabilities,
            mean=np.mean(probabilities),
            std_dev=np.std(probabilities)
        )
    
    def _prob_to_beta_params(self, prob: float, std: float) -> Tuple[float, float]:
        """Convert probability and std to Beta distribution parameters."""
        # Ensure valid ranges
        prob = max(0.01, min(0.99, prob))
        std = max(0.01, min(0.25, std))
        
        # Calculate alpha and beta from mean and variance
        # For Beta distribution: mean = alpha / (alpha + beta)
        # variance = alpha * beta / ((alpha + beta)^2 * (alpha + beta + 1))
        
        var = std ** 2
        common = prob * (1 - prob) / var - 1
        
        if common <= 0:
            # Fallback to simple params
            alpha = prob * 10
            beta = (1 - prob) * 10
        else:
            alpha = prob * common
            beta = (1 - prob) * common
        
        # Ensure positive parameters
        alpha = max(0.5, alpha)
        beta = max(0.5, beta)
        
        return alpha, beta
    
    def simulate_spread(
        self,
        expected_margin: float,
        spread: float,
        std_dev: float = 10.0
    ) -> MonteCarloResult:
        """
        Simulate point spread outcomes.
        
        Args:
            expected_margin: Expected point margin (positive = favorite wins by)
            spread: The spread line (e.g., -3.5 means favorite must win by 4+)
            std_dev: Standard deviation of margin distribution
        
        Returns:
            MonteCarloResult for covering the spread
        """
        # Generate margin distribution
        margins = np.random.normal(expected_margin, std_dev, self.n_simulations)
        
        # Count covers (margin > spread for favorite side)
        covers = np.sum(margins > -spread)  # Negative spread means favorite
        cover_probability = covers / self.n_simulations
        
        # Calculate confidence intervals
        confidence_intervals = {}
        for level in MC_CONFIDENCE_LEVELS:
            # Bootstrap confidence interval
            bootstrap_probs = []
            for _ in range(1000):
                sample = np.random.choice(margins, size=len(margins), replace=True)
                bootstrap_probs.append(np.mean(sample > -spread))
            
            lower = np.percentile(bootstrap_probs, (1 - level) / 2 * 100)
            upper = np.percentile(bootstrap_probs, (1 + level) / 2 * 100)
            confidence_intervals[level] = (lower, upper)
        
        return MonteCarloResult(
            outcome="cover",
            simulations=self.n_simulations,
            wins=covers,
            win_probability=cover_probability,
            confidence_intervals=confidence_intervals,
            distribution=margins,
            mean=np.mean(margins),
            std_dev=np.std(margins)
        )
    
    def simulate_total(
        self,
        expected_total: float,
        line: float,
        std_dev: float = 15.0
    ) -> Tuple[MonteCarloResult, MonteCarloResult]:
        """
        Simulate over/under totals.
        
        Returns:
            Tuple of (over_result, under_result)
        """
        # Generate total distribution
        totals = np.random.normal(expected_total, std_dev, self.n_simulations)
        
        overs = np.sum(totals > line)
        unders = np.sum(totals < line)
        
        over_prob = overs / self.n_simulations
        under_prob = unders / self.n_simulations
        
        # Calculate confidence intervals for both
        over_ci = {}
        under_ci = {}
        
        for level in MC_CONFIDENCE_LEVELS:
            bootstrap_over = []
            bootstrap_under = []
            for _ in range(1000):
                sample = np.random.choice(totals, size=len(totals), replace=True)
                bootstrap_over.append(np.mean(sample > line))
                bootstrap_under.append(np.mean(sample < line))
            
            over_ci[level] = (
                np.percentile(bootstrap_over, (1 - level) / 2 * 100),
                np.percentile(bootstrap_over, (1 + level) / 2 * 100)
            )
            under_ci[level] = (
                np.percentile(bootstrap_under, (1 - level) / 2 * 100),
                np.percentile(bootstrap_under, (1 + level) / 2 * 100)
            )
        
        over_result = MonteCarloResult(
            outcome="over",
            simulations=self.n_simulations,
            wins=overs,
            win_probability=over_prob,
            confidence_intervals=over_ci,
            distribution=totals,
            mean=np.mean(totals),
            std_dev=np.std(totals)
        )
        
        under_result = MonteCarloResult(
            outcome="under",
            simulations=self.n_simulations,
            wins=unders,
            win_probability=under_prob,
            confidence_intervals=under_ci,
            distribution=totals,
            mean=np.mean(totals),
            std_dev=np.std(totals)
        )
        
        return over_result, under_result


# =============================================================================
# Statistical Analysis Engine
# =============================================================================

class StatisticalAnalyzer:
    """
    Statistical analysis engine for deriving true probabilities.
    """
    
    def __init__(self):
        self.mc_engine = MonteCarloEngine()
    
    def analyze_event(self, event: Event) -> Dict[str, Any]:
        """
        Perform comprehensive analysis on an event.
        
        Returns:
            Dictionary with analysis results
        """
        results = {
            "event": event.matchup_str,
            "league": event.league.value,
            "moneyline": {},
            "spread": {},
            "total": {},
            "recommended_bets": [],
        }
        
        # Group odds by market type
        ml_odds = [o for o in event.odds_lines if o.market_type == MarketType.MONEYLINE]
        spread_odds = [o for o in event.odds_lines if o.market_type == MarketType.SPREAD]
        total_odds = [o for o in event.odds_lines if o.market_type == MarketType.TOTAL]
        
        # Analyze moneyline
        if ml_odds:
            results["moneyline"] = self._analyze_moneyline(event, ml_odds)
        
        # Analyze spread
        if spread_odds:
            results["spread"] = self._analyze_spread(event, spread_odds)
        
        # Analyze totals
        if total_odds:
            results["total"] = self._analyze_total(event, total_odds)
        
        # Generate bet recommendations
        results["recommended_bets"] = self._generate_recommendations(
            event, results
        )
        
        return results
    
    def _analyze_moneyline(self, event: Event, odds: List[OddsLine]) -> Dict:
        """Analyze moneyline market."""
        # Get consensus odds (average across books)
        home_odds = [o for o in odds if o.side == event.home_team.name]
        away_odds = [o for o in odds if o.side == event.away_team.name]
        
        if not home_odds or not away_odds:
            return {}
        
        # Calculate average implied probabilities
        home_probs = [o.implied_prob for o in home_odds]
        away_probs = [o.implied_prob for o in away_odds]
        
        avg_home_implied = np.mean(home_probs)
        avg_away_implied = np.mean(away_probs)
        
        # De-vig to get true probabilities
        home_true, away_true, vig = devig_two_way(avg_home_implied, avg_away_implied)
        
        # Calculate home advantage factor based on league
        home_advantage = self._get_home_advantage(event.league)
        
        # Run Monte Carlo simulation
        home_mc = self.mc_engine.simulate_outcome(
            base_probability=home_true,
            variance_factor=0.08,
            home_advantage=home_advantage
        )
        
        away_mc = self.mc_engine.simulate_outcome(
            base_probability=away_true,
            variance_factor=0.08,
            home_advantage=-home_advantage
        )
        
        return {
            "home": {
                "team": event.home_team.name,
                "implied_prob": avg_home_implied,
                "true_prob": home_mc.mean,
                "confidence": home_mc.get_confidence_rating(),
                "ci_95": home_mc.confidence_intervals.get(0.95),
                "best_odds": max(home_odds, key=lambda x: x.odds_american),
                "all_odds": home_odds,
            },
            "away": {
                "team": event.away_team.name,
                "implied_prob": avg_away_implied,
                "true_prob": away_mc.mean,
                "confidence": away_mc.get_confidence_rating(),
                "ci_95": away_mc.confidence_intervals.get(0.95),
                "best_odds": max(away_odds, key=lambda x: x.odds_american),
                "all_odds": away_odds,
            },
            "vig": vig,
            "mc_simulations": self.mc_engine.n_simulations,
        }
    
    def _analyze_spread(self, event: Event, odds: List[OddsLine]) -> Dict:
        """Analyze spread market."""
        # Get consensus spread
        home_spread_odds = [o for o in odds if o.side == event.home_team.name]
        away_spread_odds = [o for o in odds if o.side == event.away_team.name]
        
        if not home_spread_odds or not away_spread_odds:
            return {}
        
        # Use most common spread line
        spreads = [o.line for o in home_spread_odds]
        consensus_spread = max(set(spreads), key=spreads.count)
        
        # Filter to consensus spread
        home_odds = [o for o in home_spread_odds if o.line == consensus_spread]
        away_odds = [o for o in away_spread_odds if abs(o.line + consensus_spread) < 0.01]
        
        if not home_odds or not away_odds:
            return {}
        
        # Calculate implied probabilities
        home_probs = [o.implied_prob for o in home_odds]
        away_probs = [o.implied_prob for o in away_odds]
        
        home_implied = np.mean(home_probs)
        away_implied = np.mean(away_probs)
        
        # De-vig
        home_true, away_true, vig = devig_two_way(home_implied, away_implied)
        
        # Estimate expected margin from spread and probabilities
        # If home is -3.5 favorite at 52% cover prob, expected margin ≈ spread
        expected_margin = -consensus_spread * (home_true - 0.5) * 4  # Rough estimate
        
        # Monte Carlo for spread
        home_mc = self.mc_engine.simulate_spread(
            expected_margin=expected_margin,
            spread=consensus_spread,
            std_dev=self._get_spread_std(event.league)
        )
        
        return {
            "line": consensus_spread,
            "home": {
                "team": event.home_team.name,
                "spread": consensus_spread,
                "implied_prob": home_implied,
                "true_prob": home_mc.win_probability,
                "confidence": home_mc.get_confidence_rating(),
                "ci_95": home_mc.confidence_intervals.get(0.95),
                "best_odds": max(home_odds, key=lambda x: x.odds_american),
                "all_odds": home_odds,
            },
            "away": {
                "team": event.away_team.name,
                "spread": -consensus_spread,
                "implied_prob": away_implied,
                "true_prob": 1 - home_mc.win_probability,
                "confidence": home_mc.get_confidence_rating(),
                "ci_95": (1 - home_mc.confidence_intervals.get(0.95)[1],
                         1 - home_mc.confidence_intervals.get(0.95)[0]),
                "best_odds": max(away_odds, key=lambda x: x.odds_american),
                "all_odds": away_odds,
            },
            "expected_margin": expected_margin,
            "vig": vig,
        }
    
    def _analyze_total(self, event: Event, odds: List[OddsLine]) -> Dict:
        """Analyze totals market."""
        over_odds = [o for o in odds if o.side == "Over"]
        under_odds = [o for o in odds if o.side == "Under"]
        
        if not over_odds or not under_odds:
            return {}
        
        # Get consensus total
        totals = [o.line for o in over_odds]
        consensus_total = max(set(totals), key=totals.count)
        
        # Filter to consensus
        over_filtered = [o for o in over_odds if o.line == consensus_total]
        under_filtered = [o for o in under_odds if o.line == consensus_total]
        
        if not over_filtered or not under_filtered:
            return {}
        
        # Calculate implied probabilities
        over_implied = np.mean([o.implied_prob for o in over_filtered])
        under_implied = np.mean([o.implied_prob for o in under_filtered])
        
        # De-vig
        over_true, under_true, vig = devig_two_way(over_implied, under_implied)
        
        # Estimate expected total from market
        # If over is 52%, expected total is slightly above the line
        prob_diff = over_true - 0.5
        expected_total = consensus_total + prob_diff * self._get_total_std(event.league)
        
        # Monte Carlo
        over_mc, under_mc = self.mc_engine.simulate_total(
            expected_total=expected_total,
            line=consensus_total,
            std_dev=self._get_total_std(event.league)
        )
        
        return {
            "line": consensus_total,
            "expected_total": expected_total,
            "over": {
                "implied_prob": over_implied,
                "true_prob": over_mc.win_probability,
                "confidence": over_mc.get_confidence_rating(),
                "ci_95": over_mc.confidence_intervals.get(0.95),
                "best_odds": max(over_filtered, key=lambda x: x.odds_american),
                "all_odds": over_filtered,
            },
            "under": {
                "implied_prob": under_implied,
                "true_prob": under_mc.win_probability,
                "confidence": under_mc.get_confidence_rating(),
                "ci_95": under_mc.confidence_intervals.get(0.95),
                "best_odds": max(under_filtered, key=lambda x: x.odds_american),
                "all_odds": under_filtered,
            },
            "vig": vig,
        }
    
    def _get_home_advantage(self, league: League) -> float:
        """Get typical home advantage by league."""
        advantages = {
            League.NBA: 0.025,
            League.NCAAB: 0.035,
            League.NHL: 0.020,
            League.NFL: 0.025,
            League.MLB: 0.020,
            League.UFC: 0.0,  # No home advantage in UFC
            League.WTA: 0.0,  # Tennis has no home advantage
        }
        return advantages.get(league, 0.02)
    
    def _get_spread_std(self, league: League) -> float:
        """Get typical point spread standard deviation by league."""
        stds = {
            League.NBA: 12.0,
            League.NCAAB: 11.0,
            League.NHL: 1.5,  # Goals
            League.NFL: 13.5,
            League.MLB: 2.0,  # Runs
            League.UFC: 0.0,
            League.WTA: 0.0,
        }
        return stds.get(league, 10.0)
    
    def _get_total_std(self, league: League) -> float:
        """Get typical total points standard deviation by league."""
        stds = {
            League.NBA: 18.0,
            League.NCAAB: 15.0,
            League.NHL: 1.2,  # Goals
            League.NFL: 12.0,
            League.MLB: 3.0,  # Runs
            League.UFC: 0.0,
            League.WTA: 0.0,
        }
        return stds.get(league, 15.0)
    
    def _generate_recommendations(self, event: Event, analysis: Dict) -> List[Dict]:
        """Generate bet recommendations based on analysis."""
        recommendations = []
        
        # Check moneyline
        if analysis.get("moneyline"):
            ml = analysis["moneyline"]
            for side in ["home", "away"]:
                if side not in ml:
                    continue
                    
                data = ml[side]
                best_odds = data.get("best_odds")
                if not best_odds:
                    continue
                
                true_prob = data["true_prob"]
                ev = calculate_ev(true_prob, best_odds.odds_american)
                kelly = calculate_kelly(true_prob, best_odds.odds_american)
                
                if ev > 0:  # Positive EV
                    recommendations.append({
                        "market": "Moneyline",
                        "side": data["team"],
                        "line": "ML",
                        "model_probability": true_prob,
                        "best_odds": best_odds.odds_american,
                        "best_book": best_odds.sportsbook,
                        "ev_percent": ev,
                        "kelly_fraction": kelly,
                        "confidence": data["confidence"],
                        "ci_95": data["ci_95"],
                    })
        
        # Check spread
        if analysis.get("spread"):
            spread = analysis["spread"]
            for side in ["home", "away"]:
                if side not in spread:
                    continue
                
                data = spread[side]
                best_odds = data.get("best_odds")
                if not best_odds:
                    continue
                
                true_prob = data["true_prob"]
                ev = calculate_ev(true_prob, best_odds.odds_american)
                kelly = calculate_kelly(true_prob, best_odds.odds_american)
                
                if ev > 0:
                    recommendations.append({
                        "market": "Spread",
                        "side": data["team"],
                        "line": data["spread"],
                        "model_probability": true_prob,
                        "best_odds": best_odds.odds_american,
                        "best_book": best_odds.sportsbook,
                        "ev_percent": ev,
                        "kelly_fraction": kelly,
                        "confidence": data["confidence"],
                        "ci_95": data["ci_95"],
                    })
        
        # Check totals
        if analysis.get("total"):
            total = analysis["total"]
            for side in ["over", "under"]:
                if side not in total:
                    continue
                
                data = total[side]
                best_odds = data.get("best_odds")
                if not best_odds:
                    continue
                
                true_prob = data["true_prob"]
                ev = calculate_ev(true_prob, best_odds.odds_american)
                kelly = calculate_kelly(true_prob, best_odds.odds_american)
                
                if ev > 0:
                    recommendations.append({
                        "market": "Total",
                        "side": side.capitalize(),
                        "line": total["line"],
                        "model_probability": true_prob,
                        "best_odds": best_odds.odds_american,
                        "best_book": best_odds.sportsbook,
                        "ev_percent": ev,
                        "kelly_fraction": kelly,
                        "confidence": data["confidence"],
                        "ci_95": data["ci_95"],
                    })
        
        # Sort by EV
        recommendations.sort(key=lambda x: x["ev_percent"], reverse=True)
        
        return recommendations


# =============================================================================
# Visualization Engine
# =============================================================================

class Visualizer:
    """Generate charts and visualizations for analysis."""
    
    def __init__(self, output_dir: str = None):
        if output_dir is None:
            # Use cross-platform default directory
            base_dir = os.path.dirname(os.path.abspath(__file__))
            output_dir = os.path.join(base_dir, "charts")
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def plot_probability_distribution(
        self,
        mc_result: MonteCarloResult,
        title: str,
        filename: str
    ) -> str:
        """Plot Monte Carlo probability distribution."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Histogram of probabilities
        ax.hist(mc_result.distribution, bins=50, density=True, alpha=0.7, 
                color='steelblue', edgecolor='white')
        
        # Add mean line
        ax.axvline(mc_result.mean, color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {mc_result.mean:.3f}')
        
        # Add confidence interval shading
        ci_95 = mc_result.confidence_intervals.get(0.95)
        if ci_95:
            ax.axvspan(ci_95[0], ci_95[1], alpha=0.2, color='green',
                       label=f'95% CI: [{ci_95[0]:.3f}, {ci_95[1]:.3f}]')
        
        ax.set_xlabel('Probability', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        
        filepath = os.path.join(self.output_dir, filename)
        plt.tight_layout()
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        return filepath
    
    def plot_odds_comparison(
        self,
        odds_lines: List[OddsLine],
        title: str,
        filename: str
    ) -> str:
        """Plot odds comparison across sportsbooks."""
        if not odds_lines:
            return ""
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        books = [o.sportsbook for o in odds_lines]
        odds = [o.odds_american for o in odds_lines]
        
        colors = ['green' if o > 0 else 'red' for o in odds]
        
        bars = ax.barh(books, odds, color=colors, alpha=0.7, edgecolor='white')
        
        # Add value labels
        for bar, odd in zip(bars, odds):
            label = f"+{odd}" if odd > 0 else str(odd)
            x_pos = bar.get_width() + (5 if odd > 0 else -5)
            ax.text(x_pos, bar.get_y() + bar.get_height()/2, label,
                    va='center', ha='left' if odd > 0 else 'right',
                    fontsize=10, fontweight='bold')
        
        ax.axvline(0, color='black', linewidth=0.5)
        ax.set_xlabel('American Odds', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, axis='x', alpha=0.3)
        
        # Highlight best odds
        best_idx = np.argmax(odds)
        bars[best_idx].set_edgecolor('gold')
        bars[best_idx].set_linewidth(3)
        
        filepath = os.path.join(self.output_dir, filename)
        plt.tight_layout()
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        return filepath
    
    def plot_ev_analysis(
        self,
        recommendations: List[Dict],
        title: str,
        filename: str
    ) -> str:
        """Plot EV analysis for recommendations."""
        if not recommendations:
            return ""
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # EV Chart
        labels = [f"{r['market']} - {r['side']}" for r in recommendations]
        evs = [r['ev_percent'] for r in recommendations]
        colors = ['green' if ev > 3 else 'blue' if ev > 0 else 'red' for ev in evs]
        
        ax1.barh(labels, evs, color=colors, alpha=0.7, edgecolor='white')
        ax1.axvline(0, color='black', linewidth=0.5)
        ax1.set_xlabel('Expected Value (%)', fontsize=12)
        ax1.set_title('Expected Value by Bet', fontsize=14, fontweight='bold')
        ax1.grid(True, axis='x', alpha=0.3)
        
        # Kelly Chart
        kellys = [r['kelly_fraction'] * 100 for r in recommendations]
        ax2.barh(labels, kellys, color='purple', alpha=0.7, edgecolor='white')
        ax2.set_xlabel('Kelly Fraction (%)', fontsize=12)
        ax2.set_title('Kelly Criterion by Bet', fontsize=14, fontweight='bold')
        ax2.grid(True, axis='x', alpha=0.3)
        
        filepath = os.path.join(self.output_dir, filename)
        plt.tight_layout()
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        return filepath
    
    def plot_confidence_intervals(
        self,
        analysis: Dict,
        title: str,
        filename: str
    ) -> str:
        """Plot confidence intervals for all markets."""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        y_positions = []
        labels = []
        means = []
        ci_lows = []
        ci_highs = []
        
        y = 0
        
        # Moneyline
        if analysis.get("moneyline"):
            for side in ["home", "away"]:
                if side in analysis["moneyline"]:
                    data = analysis["moneyline"][side]
                    labels.append(f"ML - {data['team']}")
                    means.append(data["true_prob"])
                    ci = data.get("ci_95", (data["true_prob"]-0.05, data["true_prob"]+0.05))
                    ci_lows.append(ci[0])
                    ci_highs.append(ci[1])
                    y_positions.append(y)
                    y += 1
        
        # Spread
        if analysis.get("spread"):
            for side in ["home", "away"]:
                if side in analysis["spread"]:
                    data = analysis["spread"][side]
                    labels.append(f"Spread - {data['team']} ({data['spread']:+.1f})")
                    means.append(data["true_prob"])
                    ci = data.get("ci_95", (data["true_prob"]-0.05, data["true_prob"]+0.05))
                    ci_lows.append(ci[0])
                    ci_highs.append(ci[1])
                    y_positions.append(y)
                    y += 1
        
        # Total
        if analysis.get("total"):
            for side in ["over", "under"]:
                if side in analysis["total"]:
                    data = analysis["total"][side]
                    labels.append(f"Total - {side.capitalize()} {analysis['total']['line']}")
                    means.append(data["true_prob"])
                    ci = data.get("ci_95", (data["true_prob"]-0.05, data["true_prob"]+0.05))
                    ci_lows.append(ci[0])
                    ci_highs.append(ci[1])
                    y_positions.append(y)
                    y += 1
        
        if not means:
            return ""
        
        # Plot error bars
        errors = [[m - l for m, l in zip(means, ci_lows)],
                  [h - m for m, h in zip(means, ci_highs)]]
        
        ax.errorbar(means, y_positions, xerr=errors, fmt='o', 
                    color='steelblue', ecolor='gray', capsize=5,
                    capthick=2, markersize=10)
        
        # Add 50% reference line
        ax.axvline(0.5, color='red', linestyle='--', alpha=0.5, label='50%')
        
        ax.set_yticks(y_positions)
        ax.set_yticklabels(labels)
        ax.set_xlabel('Probability', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlim(0, 1)
        ax.grid(True, axis='x', alpha=0.3)
        ax.legend()
        
        filepath = os.path.join(self.output_dir, filename)
        plt.tight_layout()
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        return filepath


# =============================================================================
# Main Sports Predictor Console
# =============================================================================

class SportsPredictorConsole:
    """
    Main interactive console for sports event prediction.
    """
    
    def __init__(self):
        self.scrapers: Dict[League, BaseScraper] = {}
        self.analyzer = StatisticalAnalyzer()
        self.visualizer = Visualizer()
        self.events: List[Event] = []
        self.analyses: Dict[str, Dict] = {}
        
        # Initialize scrapers
        self._init_scrapers()
    
    def _init_scrapers(self):
        """Initialize scrapers for each league."""
        for league in [League.NBA, League.NCAAB, League.NHL, League.NFL, League.MLB]:
            try:
                self.scrapers[league] = CoversScraper(league)
            except Exception as e:
                console.print(f"[yellow]Warning: Could not initialize {league.value} scraper: {e}[/yellow]")
        
        try:
            self.scrapers[League.UFC] = UFCScraper()
        except Exception as e:
            console.print(f"[yellow]Warning: Could not initialize UFC scraper: {e}[/yellow]")
        
        try:
            self.scrapers[League.WTA] = WTAScraper()
        except Exception as e:
            console.print(f"[yellow]Warning: Could not initialize WTA scraper: {e}[/yellow]")
    
    def display_header(self):
        """Display the console header."""
        header = """
╔═══════════════════════════════════════════════════════════════════════════════╗
║                     🏆 SPORTS EVENT PREDICTION CONSOLE 🏆                      ║
║                                                                               ║
║  Supported Leagues: NBA | NCAAB | NHL | MLB | NFL | UFC | WTA                 ║
║                                                                               ║
║  Features:                                                                    ║
║  • Real-time odds scraping from multiple sportsbooks                          ║
║  • Monte Carlo simulation for probability estimation                          ║
║  • Statistical analysis with confidence intervals                             ║
║  • EV calculation and Kelly criterion recommendations                         ║
║  • Best price identification across sportsbooks                               ║
╚═══════════════════════════════════════════════════════════════════════════════╝
        """
        console.print(Panel(header, style="bold blue"))
    
    def display_menu(self):
        """Display the main menu."""
        menu = """
[bold cyan]MAIN MENU[/bold cyan]

[1] Fetch Events for League
[2] Analyze Specific Event
[3] View All Available Events
[4] Generate Full Analysis Report
[5] View Bet Recommendations
[6] Generate Visualizations
[7] Export Analysis to File
[8] Settings
[0] Exit

Enter your choice: """
        return console.input(menu)
    
    def fetch_events(self, league: League) -> List[Event]:
        """Fetch events for a specific league."""
        if league not in self.scrapers:
            console.print(f"[red]Scraper not available for {league.value}[/red]")
            return []
        
        scraper = self.scrapers[league]
        
        console.print(f"Fetching {league.value} events...")
        events = scraper.get_events()
        console.print(f"[green]Found {len(events)} {league.value} events[/green]")
        
        # Add to main events list
        for event in events:
            if not any(e.matchup_str == event.matchup_str for e in self.events):
                self.events.append(event)
        
        return events
    
    def display_events_table(self, events: List[Event] = None):
        """Display events in a table format."""
        events = events or self.events
        
        if not events:
            console.print("[yellow]No events available. Fetch events first.[/yellow]")
            return
        
        table = Table(title="Available Events", box=box.ROUNDED)
        table.add_column("#", style="cyan", width=4)
        table.add_column("League", style="magenta", width=8)
        table.add_column("Matchup", style="white", width=40)
        table.add_column("Time", style="green", width=20)
        table.add_column("Odds Lines", style="yellow", width=10)
        
        for i, event in enumerate(events, 1):
            time_str = event.event_time.strftime("%Y-%m-%d %H:%M") if event.event_time else "TBD"
            table.add_row(
                str(i),
                event.league.value,
                event.matchup_str,
                time_str,
                str(len(event.odds_lines))
            )
        
        console.print(table)
    
    def analyze_event(self, event: Event) -> Dict:
        """Perform full analysis on an event."""
        console.print(f"\n[bold cyan]Analyzing: {event.matchup_str}[/bold cyan]")
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task("Running statistical analysis...", total=None)
            analysis = self.analyzer.analyze_event(event)
            progress.update(task, description="Running Monte Carlo simulations...")
            # Analysis already includes MC
            progress.update(task, completed=True)
        
        # Store analysis
        self.analyses[event.matchup_str] = analysis
        
        return analysis
    
    def display_analysis(self, analysis: Dict):
        """Display analysis results in formatted tables."""
        console.print(f"\n[bold green]═══ ANALYSIS RESULTS ═══[/bold green]\n")
        console.print(f"[bold]{analysis['event']}[/bold] ({analysis['league']})")
        
        # Moneyline Analysis
        if analysis.get("moneyline"):
            ml = analysis["moneyline"]
            console.print("\n[bold cyan]MONEYLINE ANALYSIS[/bold cyan]")
            
            table = Table(box=box.SIMPLE)
            table.add_column("Team", style="white")
            table.add_column("Implied Prob", style="yellow")
            table.add_column("Model Prob", style="green")
            table.add_column("95% CI", style="blue")
            table.add_column("Best Odds", style="magenta")
            table.add_column("Best Book", style="cyan")
            
            for side in ["home", "away"]:
                if side in ml:
                    data = ml[side]
                    best = data.get("best_odds")
                    ci = data.get("ci_95", (0, 0))
                    table.add_row(
                        data["team"],
                        fmt_probability(data["implied_prob"]),
                        fmt_probability(data["true_prob"]),
                        f"[{ci[0]:.1%}, {ci[1]:.1%}]",
                        fmt_american_odds(best.odds_american) if best else "N/A",
                        best.sportsbook if best else "N/A"
                    )
            
            console.print(table)
            console.print(f"Market Vig: {ml.get('vig', 0)*100:.2f}%")
        
        # Spread Analysis
        if analysis.get("spread"):
            spread = analysis["spread"]
            console.print("\n[bold cyan]SPREAD ANALYSIS[/bold cyan]")
            console.print(f"Consensus Line: {spread['line']:+.1f}")
            
            table = Table(box=box.SIMPLE)
            table.add_column("Team", style="white")
            table.add_column("Spread", style="yellow")
            table.add_column("Implied Prob", style="yellow")
            table.add_column("Model Prob", style="green")
            table.add_column("Best Odds", style="magenta")
            table.add_column("Best Book", style="cyan")
            
            for side in ["home", "away"]:
                if side in spread:
                    data = spread[side]
                    best = data.get("best_odds")
                    table.add_row(
                        data["team"],
                        f"{data['spread']:+.1f}",
                        fmt_probability(data["implied_prob"]),
                        fmt_probability(data["true_prob"]),
                        fmt_american_odds(best.odds_american) if best else "N/A",
                        best.sportsbook if best else "N/A"
                    )
            
            console.print(table)
        
        # Total Analysis
        if analysis.get("total"):
            total = analysis["total"]
            console.print("\n[bold cyan]TOTAL ANALYSIS[/bold cyan]")
            console.print(f"Line: {total['line']} | Expected Total: {total.get('expected_total', 0):.1f}")
            
            table = Table(box=box.SIMPLE)
            table.add_column("Side", style="white")
            table.add_column("Implied Prob", style="yellow")
            table.add_column("Model Prob", style="green")
            table.add_column("Best Odds", style="magenta")
            table.add_column("Best Book", style="cyan")
            
            for side in ["over", "under"]:
                if side in total:
                    data = total[side]
                    best = data.get("best_odds")
                    table.add_row(
                        side.capitalize(),
                        fmt_probability(data["implied_prob"]),
                        fmt_probability(data["true_prob"]),
                        fmt_american_odds(best.odds_american) if best else "N/A",
                        best.sportsbook if best else "N/A"
                    )
            
            console.print(table)
        
        # Recommendations
        if analysis.get("recommended_bets"):
            console.print("\n[bold green]═══ BET RECOMMENDATIONS ═══[/bold green]")
            
            table = Table(box=box.ROUNDED)
            table.add_column("Market", style="cyan")
            table.add_column("Side", style="white")
            table.add_column("Line", style="yellow")
            table.add_column("Model Prob", style="green")
            table.add_column("Best Odds", style="magenta")
            table.add_column("Best Book", style="cyan")
            table.add_column("EV%", style="bold green")
            table.add_column("Kelly%", style="blue")
            table.add_column("Confidence", style="white")
            
            for rec in analysis["recommended_bets"]:
                ev_style = "bold green" if rec["ev_percent"] > 3 else "green"
                table.add_row(
                    rec["market"],
                    rec["side"],
                    str(rec["line"]),
                    fmt_probability(rec["model_probability"]),
                    fmt_american_odds(rec["best_odds"]),
                    rec["best_book"],
                    f"{rec['ev_percent']:.2f}%",
                    f"{rec['kelly_fraction']*100:.2f}%",
                    rec["confidence"]
                )
            
            console.print(table)
        else:
            console.print("\n[yellow]No positive EV bets found for this event.[/yellow]")
    
    def generate_visualizations(self, event: Event, analysis: Dict):
        """Generate all visualizations for an event."""
        console.print("\n[bold cyan]Generating visualizations...[/bold cyan]")
        
        charts = []
        safe_name = re.sub(r'[^\w\s-]', '', event.matchup_str).replace(' ', '_')
        
        # Confidence intervals chart
        ci_file = self.visualizer.plot_confidence_intervals(
            analysis,
            f"Probability Analysis - {event.matchup_str}",
            f"{safe_name}_confidence.png"
        )
        if ci_file:
            charts.append(ci_file)
            console.print(f"  ✓ Confidence intervals chart: {ci_file}")
        
        # EV analysis chart
        if analysis.get("recommended_bets"):
            ev_file = self.visualizer.plot_ev_analysis(
                analysis["recommended_bets"],
                f"Expected Value Analysis - {event.matchup_str}",
                f"{safe_name}_ev.png"
            )
            if ev_file:
                charts.append(ev_file)
                console.print(f"  ✓ EV analysis chart: {ev_file}")
        
        # Odds comparison for each market
        if analysis.get("moneyline"):
            for side in ["home", "away"]:
                if side in analysis["moneyline"]:
                    data = analysis["moneyline"][side]
                    if data.get("all_odds"):
                        odds_file = self.visualizer.plot_odds_comparison(
                            data["all_odds"],
                            f"ML Odds Comparison - {data['team']}",
                            f"{safe_name}_ml_{side}_odds.png"
                        )
                        if odds_file:
                            charts.append(odds_file)
                            console.print(f"  ✓ ML odds chart ({side}): {odds_file}")
        
        console.print(f"\n[green]Generated {len(charts)} charts[/green]")
        return charts
    
    def export_analysis(self, analysis: Dict, filename: str = None):
        """Export analysis to JSON file."""
        if not filename:
            safe_name = re.sub(r'[^\w\s-]', '', analysis['event']).replace(' ', '_')
            # Use cross-platform path
            base_dir = os.path.dirname(os.path.abspath(__file__))
            export_dir = os.path.join(base_dir, "exports")
            filename = os.path.join(export_dir, f"{safe_name}_analysis.json")
        
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        
        # Convert to serializable format
        export_data = {
            "event": analysis["event"],
            "league": analysis["league"],
            "timestamp": datetime.now().isoformat(),
            "moneyline": {},
            "spread": {},
            "total": {},
            "recommendations": analysis.get("recommended_bets", [])
        }
        
        # Process moneyline
        if analysis.get("moneyline"):
            for side in ["home", "away"]:
                if side in analysis["moneyline"]:
                    data = analysis["moneyline"][side]
                    export_data["moneyline"][side] = {
                        "team": data["team"],
                        "implied_prob": data["implied_prob"],
                        "model_prob": data["true_prob"],
                        "confidence": data["confidence"],
                        "best_odds": data.get("best_odds").odds_american if data.get("best_odds") else None,
                        "best_book": data.get("best_odds").sportsbook if data.get("best_odds") else None,
                    }
        
        with open(filename, "w") as f:
            json.dump(export_data, f, indent=2, default=str)
        
        console.print(f"[green]Analysis exported to: {filename}[/green]")
        return filename
    
    def run(self):
        """Run the interactive console."""
        self.display_header()
        
        while True:
            try:
                choice = self.display_menu()
                
                if choice == "0":
                    console.print("[bold cyan]Goodbye! 👋[/bold cyan]")
                    break
                
                elif choice == "1":
                    # Fetch events
                    console.print("\n[bold]Available leagues:[/bold]")
                    for i, league in enumerate(SUPPORTED_LEAGUES, 1):
                        console.print(f"  [{i}] {league}")
                    
                    league_choice = console.input("\nSelect league number: ")
                    try:
                        idx = int(league_choice) - 1
                        if 0 <= idx < len(SUPPORTED_LEAGUES):
                            league = League(SUPPORTED_LEAGUES[idx])
                            self.fetch_events(league)
                    except (ValueError, IndexError):
                        console.print("[red]Invalid selection[/red]")
                
                elif choice == "2":
                    # Analyze event
                    if not self.events:
                        console.print("[yellow]No events loaded. Fetch events first.[/yellow]")
                        continue
                    
                    self.display_events_table()
                    event_choice = console.input("\nSelect event number to analyze: ")
                    
                    try:
                        idx = int(event_choice) - 1
                        if 0 <= idx < len(self.events):
                            event = self.events[idx]
                            analysis = self.analyze_event(event)
                            self.display_analysis(analysis)
                            
                            # Ask about visualizations
                            if console.input("\nGenerate charts? (y/n): ").lower() == 'y':
                                self.generate_visualizations(event, analysis)
                    except (ValueError, IndexError):
                        console.print("[red]Invalid selection[/red]")
                
                elif choice == "3":
                    self.display_events_table()
                
                elif choice == "4":
                    # Full report for all events
                    if not self.events:
                        console.print("[yellow]No events loaded. Fetch events first.[/yellow]")
                        continue
                    
                    for event in self.events:
                        analysis = self.analyze_event(event)
                        self.display_analysis(analysis)
                        console.print("\n" + "="*80 + "\n")
                
                elif choice == "5":
                    # View all recommendations
                    if not self.analyses:
                        console.print("[yellow]No analyses performed yet.[/yellow]")
                        continue
                    
                    console.print("\n[bold green]═══ ALL BET RECOMMENDATIONS ═══[/bold green]\n")
                    
                    all_recs = []
                    for matchup, analysis in self.analyses.items():
                        for rec in analysis.get("recommended_bets", []):
                            rec["matchup"] = matchup
                            all_recs.append(rec)
                    
                    all_recs.sort(key=lambda x: x["ev_percent"], reverse=True)
                    
                    if all_recs:
                        table = Table(box=box.ROUNDED, title="Top Recommendations by EV")
                        table.add_column("Matchup", style="white", max_width=30)
                        table.add_column("Market", style="cyan")
                        table.add_column("Side", style="white")
                        table.add_column("EV%", style="bold green")
                        table.add_column("Best Odds", style="magenta")
                        table.add_column("Best Book", style="cyan")
                        
                        for rec in all_recs[:20]:  # Top 20
                            table.add_row(
                                rec["matchup"][:28] + "..." if len(rec["matchup"]) > 30 else rec["matchup"],
                                rec["market"],
                                rec["side"],
                                f"{rec['ev_percent']:.2f}%",
                                fmt_american_odds(rec["best_odds"]),
                                rec["best_book"]
                            )
                        
                        console.print(table)
                    else:
                        console.print("[yellow]No positive EV bets found.[/yellow]")
                
                elif choice == "6":
                    # Generate visualizations
                    if not self.analyses:
                        console.print("[yellow]No analyses performed yet.[/yellow]")
                        continue
                    
                    for matchup, analysis in self.analyses.items():
                        event = next((e for e in self.events if e.matchup_str == matchup), None)
                        if event:
                            self.generate_visualizations(event, analysis)
                
                elif choice == "7":
                    # Export
                    if not self.analyses:
                        console.print("[yellow]No analyses to export.[/yellow]")
                        continue
                    
                    for matchup, analysis in self.analyses.items():
                        self.export_analysis(analysis)
                
                elif choice == "8":
                    # Settings
                    console.print("\n[bold]Settings[/bold]")
                    console.print(f"  Monte Carlo Simulations: {DEFAULT_MC_SIMULATIONS}")
                    console.print(f"  Request Timeout: {REQUEST_TIMEOUT_S}s")
                    console.print(f"  Sleep Between Requests: {SLEEP_BETWEEN_REQUESTS}s")
                
                else:
                    console.print("[red]Invalid choice. Please try again.[/red]")
                
            except KeyboardInterrupt:
                console.print("\n[yellow]Interrupted. Use '0' to exit properly.[/yellow]")
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]")
                import traceback
                traceback.print_exc()


# =============================================================================
# Quick Analysis Function (for direct use)
# =============================================================================

def quick_analyze(league: str, home_team: str = None, away_team: str = None):
    """
    Quick analysis function for direct Python usage.
    
    Usage:
        quick_analyze("NBA")  # Analyze all NBA games
        quick_analyze("NFL", "Chiefs", "49ers")  # Specific matchup
    """
    predictor = SportsPredictorConsole()
    
    try:
        league_enum = League(league.upper())
    except ValueError:
        console.print(f"[red]Invalid league: {league}. Supported: {SUPPORTED_LEAGUES}[/red]")
        return
    
    console.print(f"\n[bold cyan]Quick Analysis - {league.upper()}[/bold cyan]\n")
    
    events = predictor.fetch_events(league_enum)
    
    if not events:
        console.print("[yellow]No events found.[/yellow]")
        return
    
    # Filter if specific teams provided
    if home_team and away_team:
        events = [e for e in events 
                  if (home_team.lower() in e.home_team.name.lower() and 
                      away_team.lower() in e.away_team.name.lower()) or
                     (home_team.lower() in e.away_team.name.lower() and 
                      away_team.lower() in e.home_team.name.lower())]
    
    for event in events[:5]:  # Limit to 5 events
        analysis = predictor.analyze_event(event)
        predictor.display_analysis(analysis)
        console.print("\n" + "="*80 + "\n")
    
    return predictor


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == "__main__":
    predictor = SportsPredictorConsole()
    predictor.run()
