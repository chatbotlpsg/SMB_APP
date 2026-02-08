from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class TeamStats:
    name: str
    win_pct: Optional[float] = None
    streak: Optional[int] = None
    home_adv: Optional[float] = None
    away_disadv: Optional[float] = None
    offense_rating: Optional[float] = None
    defense_rating: Optional[float] = None
    pace: Optional[float] = None
    injuries_index: Optional[float] = None
    rest_days: Optional[int] = None
    lineup_out: Optional[int] = None
    lineup_questionable: Optional[int] = None
    lineup_probable: Optional[int] = None


@dataclass
class EventOdds:
    moneyline: Dict[str, int] = field(default_factory=dict)
    spread: Dict[str, float] = field(default_factory=dict)
    total: Optional[float] = None
    total_over_odds: Optional[int] = None
    total_under_odds: Optional[int] = None
    sportsbook_prices: Dict[str, Dict[str, int]] = field(default_factory=dict)


@dataclass
class EventData:
    league: str
    event_id: str
    home: TeamStats
    away: TeamStats
    odds: EventOdds
    last_updated: str
    notes: List[str] = field(default_factory=list)


@dataclass
class PropRecommendation:
    prop: str
    selection: str
    fair_price_american: int
    best_book: Optional[str] = None
    best_book_price: Optional[int] = None
