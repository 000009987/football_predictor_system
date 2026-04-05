"""
Football Predictor - Value Bet Detection & Market Analysis
==========================================================
Modules:
  - Value bet detection (EV calculation)
  - Closing Line Value (CLV) analysis
  - Steam move detection
  - Market efficiency analysis
  - Bet scoring system (A+ / A / B / C)
  - Kelly criterion stake sizing
  - Parlay builder
"""

import logging
import math
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# DATA STRUCTURES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class MarketOdds:
    """Odds snapshot for a market."""
    bookmaker: str
    market: str          # "1X2" | "over_under" | "btts"
    home_odds: Optional[float] = None
    draw_odds: Optional[float] = None
    away_odds: Optional[float] = None
    line: Optional[float] = None    # e.g. 2.5 for over/under
    yes_odds: Optional[float] = None
    no_odds: Optional[float] = None
    timestamp: Optional[str] = None

    def implied_prob_home(self) -> Optional[float]:
        if self.home_odds and self.home_odds > 1:
            return 1 / self.home_odds
        return None

    def implied_prob_draw(self) -> Optional[float]:
        if self.draw_odds and self.draw_odds > 1:
            return 1 / self.draw_odds
        return None

    def implied_prob_away(self) -> Optional[float]:
        if self.away_odds and self.away_odds > 1:
            return 1 / self.away_odds
        return None

    def margin(self) -> float:
        """Bookmaker margin (overround)."""
        probs = [
            self.implied_prob_home(),
            self.implied_prob_draw(),
            self.implied_prob_away(),
        ]
        probs = [p for p in probs if p is not None]
        return sum(probs) - 1.0 if probs else 0.0

    def no_vig_prob_home(self) -> Optional[float]:
        """Remove bookmaker margin from home probability."""
        m = self.margin()
        raw = self.implied_prob_home()
        if raw is None:
            return None
        total_implied = (raw + (self.implied_prob_draw() or 0) +
                        (self.implied_prob_away() or 0))
        if total_implied <= 0:
            return raw
        return raw / total_implied


@dataclass
class ValueBet:
    """A detected value betting opportunity."""
    match_id: int
    home_team: str
    away_team: str
    league: str
    date: str
    market: str
    selection: str          # "home" | "draw" | "away" | "over2.5" | "btts_yes"
    model_prob: float       # model's probability
    market_prob: float      # implied probability (no-vig)
    odds: float
    ev: float               # Expected Value
    edge: float             # model_prob - market_prob
    score: float = 0.0
    grade: str = "C"        # A+ / A / B / C
    stake_pct: float = 0.0
    clv: Optional[float] = None
    notes: list[str] = field(default_factory=list)

    def __str__(self):
        return (
            f"[{self.grade}] {self.home_team} vs {self.away_team} | "
            f"{self.market} {self.selection} @ {self.odds:.2f} | "
            f"Model:{self.model_prob:.1%} Market:{self.market_prob:.1%} | "
            f"EV:{self.ev:+.2%} | Stake:{self.stake_pct:.1%}"
        )


# ══════════════════════════════════════════════════════════════════════════════
# VALUE BET DETECTOR
# ══════════════════════════════════════════════════════════════════════════════

class ValueBetDetector:
    """
    Compares model probabilities against market odds to find value bets.
    """

    def __init__(self, config: dict = None):
        from config.settings import VALUE_BET_CONFIG
        self.cfg = config or VALUE_BET_CONFIG

    def detect(
        self,
        match_id: int,
        home_team: str,
        away_team: str,
        league: str,
        date: str,
        model_probs: dict,      # keys: prob_home, prob_draw, prob_away, prob_over25...
        market_odds: list[MarketOdds],
    ) -> list[ValueBet]:
        """
        Run value detection for all markets and return list of value bets.
        """
        value_bets = []

        for odds in market_odds:
            if odds.market == "1X2":
                bets = self._detect_1x2(
                    match_id, home_team, away_team, league, date,
                    model_probs, odds
                )
                value_bets.extend(bets)

            elif odds.market in ("over_under", "over25", "under25"):
                bets = self._detect_ou(
                    match_id, home_team, away_team, league, date,
                    model_probs, odds
                )
                value_bets.extend(bets)

            elif odds.market == "btts":
                bets = self._detect_btts(
                    match_id, home_team, away_team, league, date,
                    model_probs, odds
                )
                value_bets.extend(bets)

        return value_bets

    def _detect_1x2(self, match_id, home, away, league, date,
                    model_probs, odds: MarketOdds) -> list[ValueBet]:
        bets = []
        checks = [
            ("home", model_probs.get("prob_home", 0), odds.home_odds),
            ("draw", model_probs.get("prob_draw", 0), odds.draw_odds),
            ("away", model_probs.get("prob_away", 0), odds.away_odds),
        ]
        # Remove vig from market odds
        total_implied = sum(
            1 / o for o in [odds.home_odds, odds.draw_odds, odds.away_odds]
            if o and o > 1
        )

        for selection, model_prob, odd in checks:
            if not odd or odd < self.cfg["min_odds"] or odd > self.cfg["max_odds"]:
                continue
            if not model_prob or model_prob < self.cfg["min_probability"]:
                continue

            market_prob_raw = 1 / odd
            market_prob = market_prob_raw / total_implied if total_implied > 0 else market_prob_raw

            edge = model_prob - market_prob
            ev = model_prob * odd - 1

            if ev >= self.cfg["min_ev"] and edge >= self.cfg["min_edge"]:
                bets.append(ValueBet(
                    match_id=match_id,
                    home_team=home, away_team=away,
                    league=league, date=date,
                    market="1X2", selection=selection,
                    model_prob=round(model_prob, 4),
                    market_prob=round(market_prob, 4),
                    odds=round(odd, 2),
                    ev=round(ev, 4),
                    edge=round(edge, 4),
                ))
        return bets

    def _detect_ou(self, match_id, home, away, league, date,
                   model_probs, odds: MarketOdds) -> list[ValueBet]:
        bets = []
        line = odds.line or 2.5
        over_key = f"prob_over{str(line).replace('.', '')}"
        under_key = f"prob_under{str(line).replace('.', '')}"

        checks = [
            (f"over{line}", model_probs.get(over_key, model_probs.get("prob_over25", 0)),
             odds.yes_odds or odds.home_odds),
            (f"under{line}", model_probs.get(under_key, model_probs.get("prob_under25", 0)),
             odds.no_odds or odds.away_odds),
        ]

        for selection, model_prob, odd in checks:
            if not odd or odd < self.cfg["min_odds"] or odd > self.cfg["max_odds"]:
                continue
            if not model_prob or model_prob < self.cfg["min_probability"]:
                continue

            market_prob = 1 / odd
            ev = model_prob * odd - 1
            edge = model_prob - market_prob

            if ev >= self.cfg["min_ev"] and edge >= self.cfg["min_edge"]:
                bets.append(ValueBet(
                    match_id=match_id,
                    home_team=home, away_team=away,
                    league=league, date=date,
                    market=f"OU_{line}", selection=selection,
                    model_prob=round(model_prob, 4),
                    market_prob=round(market_prob, 4),
                    odds=round(odd, 2),
                    ev=round(ev, 4),
                    edge=round(edge, 4),
                ))
        return bets

    def _detect_btts(self, match_id, home, away, league, date,
                     model_probs, odds: MarketOdds) -> list[ValueBet]:
        bets = []
        checks = [
            ("yes", model_probs.get("prob_btts", 0), odds.yes_odds),
            ("no", 1 - model_probs.get("prob_btts", 0), odds.no_odds),
        ]

        for selection, model_prob, odd in checks:
            if not odd or odd < self.cfg["min_odds"]:
                continue
            if not model_prob:
                continue

            market_prob = 1 / odd
            ev = model_prob * odd - 1
            edge = model_prob - market_prob

            if ev >= self.cfg["min_ev"] and edge >= self.cfg["min_edge"]:
                bets.append(ValueBet(
                    match_id=match_id,
                    home_team=home, away_team=away,
                    league=league, date=date,
                    market="BTTS", selection=selection,
                    model_prob=round(model_prob, 4),
                    market_prob=round(market_prob, 4),
                    odds=round(odd, 2),
                    ev=round(ev, 4),
                    edge=round(edge, 4),
                ))
        return bets


# ══════════════════════════════════════════════════════════════════════════════
# BET SCORING SYSTEM
# ══════════════════════════════════════════════════════════════════════════════

class BetScorer:
    """
    Multi-factor scoring system to classify bets A+ / A / B / C.
    """

    WEIGHTS = {
        "ev": 25,
        "edge": 20,
        "model_consistency": 15,
        "mc_agreement": 15,
        "market_efficiency": 10,
        "form": 10,
        "context": 5,
    }

    def __init__(self):
        from config.settings import SCORING_THRESHOLDS
        self.thresholds = SCORING_THRESHOLDS

    def score(
        self,
        bet: ValueBet,
        model_consistency: float = 0.8,  # 0-1: agreement between models
        mc_agreement: float = 0.8,       # 0-1: MC supports the bet
        market_efficiency: float = 0.5,  # 0-1: 1=efficient, 0=inefficient
        form_factor: float = 0.6,        # 0-1: supporting contextual form
        context_factor: float = 0.8,     # 0-1: no major injuries, etc.
    ) -> tuple[float, str]:
        """
        Compute composite score (0-100) and grade.
        Returns (score, grade).
        """
        # 1. EV component (0-100)
        ev_score = min(100, max(0, bet.ev * 500))  # 20% EV → 100 pts

        # 2. Edge component
        edge_score = min(100, max(0, bet.edge * 500))  # 20% edge → 100 pts

        # 3. Model consistency (0-100)
        consistency_score = model_consistency * 100

        # 4. Monte Carlo agreement (0-100)
        mc_score = mc_agreement * 100

        # 5. Market inefficiency (inverse of efficiency = opportunity)
        market_score = (1 - market_efficiency) * 100

        # 6. Form support
        form_score = form_factor * 100

        # 7. Context
        context_score = context_factor * 100

        # Weighted total
        total = (
            self.WEIGHTS["ev"] * ev_score / 100 +
            self.WEIGHTS["edge"] * edge_score / 100 +
            self.WEIGHTS["model_consistency"] * consistency_score / 100 +
            self.WEIGHTS["mc_agreement"] * mc_score / 100 +
            self.WEIGHTS["market_efficiency"] * market_score / 100 +
            self.WEIGHTS["form"] * form_score / 100 +
            self.WEIGHTS["context"] * context_score / 100
        )

        # Grade
        grade = "C"
        if total >= self.thresholds["A+"]:
            grade = "A+"
        elif total >= self.thresholds["A"]:
            grade = "A"
        elif total >= self.thresholds["B"]:
            grade = "B"

        return round(total, 1), grade


# ══════════════════════════════════════════════════════════════════════════════
# KELLY CRITERION
# ══════════════════════════════════════════════════════════════════════════════

class KellySizer:
    """Fractional Kelly criterion for stake sizing."""

    def __init__(self, fraction: float = 0.25,
                 max_stake: float = 0.05,
                 min_stake: float = 0.005):
        self.fraction = fraction
        self.max_stake = max_stake
        self.min_stake = min_stake

    def kelly(self, prob: float, odds: float) -> float:
        """
        Full Kelly fraction.
        f = (p * b - q) / b  where b = decimal_odds - 1
        """
        b = odds - 1
        q = 1 - prob
        if b <= 0:
            return 0.0
        f = (prob * b - q) / b
        return max(0.0, f)

    def fractional_kelly(self, prob: float, odds: float) -> float:
        """Fractional Kelly (safer)."""
        full = self.kelly(prob, odds)
        stake = full * self.fraction
        return max(self.min_stake, min(self.max_stake, stake))

    def grade_stake(self, grade: str, base_stake: float) -> float:
        """Adjust stake based on bet grade."""
        multipliers = {"A+": 1.5, "A": 1.0, "B": 0.6, "C": 0.3}
        mult = multipliers.get(grade, 0.3)
        stake = base_stake * mult
        return max(self.min_stake, min(self.max_stake, stake))


# ══════════════════════════════════════════════════════════════════════════════
# CLV ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

class CLVAnalyzer:
    """
    Closing Line Value analysis.
    Compares opening/bet odds vs closing odds to measure model sharpness.
    """

    def __init__(self):
        self.records: list[dict] = []

    def record(self, bet: ValueBet, closing_odds: float):
        """Record a bet with its closing odds for CLV calculation."""
        if not closing_odds or closing_odds <= 1:
            return

        # CLV = (bet_odds / closing_odds) - 1
        clv = (bet.odds / closing_odds) - 1
        self.records.append({
            "match": f"{bet.home_team} vs {bet.away_team}",
            "market": bet.market,
            "selection": bet.selection,
            "bet_odds": bet.odds,
            "closing_odds": closing_odds,
            "clv": round(clv, 4),
            "clv_positive": clv > 0,
        })
        return clv

    def summary(self) -> dict:
        """Aggregate CLV metrics."""
        if not self.records:
            return {"n_bets": 0, "avg_clv": 0.0, "pct_positive": 0.0}

        clvs = [r["clv"] for r in self.records]
        return {
            "n_bets": len(clvs),
            "avg_clv": round(float(np.mean(clvs)), 4),
            "median_clv": round(float(np.median(clvs)), 4),
            "pct_positive": round(sum(r["clv_positive"] for r in self.records) / len(clvs), 3),
            "std_clv": round(float(np.std(clvs)), 4),
        }


# ══════════════════════════════════════════════════════════════════════════════
# STEAM MOVE DETECTOR
# ══════════════════════════════════════════════════════════════════════════════

class SteamMoveDetector:
    """
    Detects significant odds movements (steam moves) that indicate
    sharp money or new information entering the market.
    """

    def __init__(self, threshold: float = 0.08, time_window_minutes: int = 30):
        """
        threshold: minimum relative odds change to flag as steam
        time_window_minutes: look for changes within this window
        """
        self.threshold = threshold
        self.time_window = time_window_minutes
        self.odds_history: dict = {}  # {match_id+market: [(timestamp, odds)]}

    def record_odds(self, key: str, odds_value: float, timestamp: str):
        """Record an odds observation."""
        if key not in self.odds_history:
            self.odds_history[key] = []
        self.odds_history[key].append((timestamp, odds_value))

    def detect_steam(self, key: str) -> Optional[dict]:
        """Check if there's a steam move for given market key."""
        history = self.odds_history.get(key, [])
        if len(history) < 2:
            return None

        # Compare latest vs opening
        opening = history[0][1]
        latest = history[-1][1]

        if opening <= 0 or latest <= 0:
            return None

        change = (latest - opening) / opening
        abs_change = abs(change)

        if abs_change >= self.threshold:
            direction = "shortening" if change < 0 else "drifting"
            return {
                "key": key,
                "opening_odds": round(opening, 2),
                "current_odds": round(latest, 2),
                "change_pct": round(change * 100, 1),
                "direction": direction,
                "is_steam": True,
                "signal": "sharp_money" if direction == "shortening" else "weak_team",
            }
        return None

    def get_all_steam_moves(self) -> list[dict]:
        moves = []
        for key in self.odds_history:
            m = self.detect_steam(key)
            if m:
                moves.append(m)
        return moves


# ══════════════════════════════════════════════════════════════════════════════
# MARKET EFFICIENCY ANALYSER
# ══════════════════════════════════════════════════════════════════════════════

class MarketEfficiencyAnalyzer:
    """
    Analyses historical accuracy of bookmaker odds vs actual outcomes.
    Identifies leagues/markets where bookmakers make systematic errors.
    """

    def analyse(self, historical_df) -> dict:
        """
        historical_df: DataFrame with columns
          odds_home, odds_draw, odds_away, result (H/D/A),
          over25_odds, under25_odds, over25_result (1/0), etc.
        """
        if historical_df.empty:
            return {}

        results = {}

        # ── 1X2 efficiency ────────────────────────────────────────────
        df = historical_df.dropna(subset=["odds_home", "odds_draw", "odds_away", "result"])
        if not df.empty:
            # Compute calibration error per selection
            for selection, odds_col, result_val in [
                ("home", "odds_home", "H"),
                ("draw", "odds_draw", "D"),
                ("away", "odds_away", "A"),
            ]:
                sub = df[df[odds_col] > 1].copy()
                if sub.empty:
                    continue
                sub["implied"] = 1 / sub[odds_col]
                sub["actual"] = (sub["result"] == result_val).astype(float)

                # Bin by implied probability
                bins = np.linspace(0, 1, 11)
                digitised = np.digitize(sub["implied"].values, bins)
                calibration_error = []
                for bin_id in range(1, len(bins)):
                    mask = digitised == bin_id
                    if mask.sum() < 10:
                        continue
                    mean_implied = sub["implied"].values[mask].mean()
                    mean_actual = sub["actual"].values[mask].mean()
                    calibration_error.append(mean_actual - mean_implied)

                if calibration_error:
                    bias = float(np.mean(calibration_error))
                    results[f"1x2_{selection}_bias"] = round(bias, 4)

            # Overall draw bias
            draw_implied = df["odds_draw"].apply(lambda x: 1/x if x > 1 else 0).mean()
            draw_actual = (df["result"] == "D").mean()
            results["draw_market_bias"] = round(float(draw_actual - draw_implied), 4)

        # ── Over/Under efficiency ─────────────────────────────────────
        ou_cols = ["over25_implied", "over25_actual"]
        ou_df = historical_df.copy()
        if "odds_over25" in ou_df.columns and "over25" in ou_df.columns:
            ou_df = ou_df.dropna(subset=["odds_over25", "over25"])
            if not ou_df.empty:
                ou_df["implied"] = 1 / ou_df["odds_over25"]
                bias = float((ou_df["over25"] - ou_df["implied"]).mean())
                results["ou25_bias"] = round(bias, 4)

        return results

    def efficiency_score(self, league: str, market: str) -> float:
        """
        Return 0-1 efficiency score for a league/market combo.
        1 = perfectly efficient, 0 = highly inefficient.
        Stored from previous analysis runs.
        """
        # Default moderate efficiency if no data
        default_scores = {
            "premier_league_1X2": 0.85,
            "laliga_1X2": 0.82,
            "bundesliga_1X2": 0.80,
            "eredivisie_1X2": 0.72,  # Less liquid = less efficient
            "eliteserien_1X2": 0.65,
            "premier_league_over25": 0.78,
            "laliga_over25": 0.76,
        }
        key = f"{league}_{market}"
        return default_scores.get(key, 0.75)


# ══════════════════════════════════════════════════════════════════════════════
# PARLAY BUILDER
# ══════════════════════════════════════════════════════════════════════════════

class ParlayBuilder:
    """
    Constructs optimised parlays from value bets.
    Minimises correlation risk, maximises combined EV.
    """

    def __init__(self, max_legs: int = 4, min_combined_odds: float = 3.0):
        self.max_legs = max_legs
        self.min_combined_odds = min_combined_odds

    def build(self, value_bets: list[ValueBet]) -> list[dict]:
        """
        Build parlay suggestions from detected value bets.
        Returns list of parlay dicts sorted by combined EV.
        """
        # Filter: only A+ and A bets
        strong_bets = [b for b in value_bets if b.grade in ("A+", "A")]

        if len(strong_bets) < 2:
            return []

        from itertools import combinations

        parlays = []
        for size in range(2, min(self.max_legs + 1, len(strong_bets) + 1)):
            for combo in combinations(strong_bets, size):
                # Check: no two bets from the same match
                match_ids = [b.match_id for b in combo]
                if len(match_ids) != len(set(match_ids)):
                    continue

                # Combined odds
                combined_odds = 1.0
                for b in combo:
                    combined_odds *= b.odds
                if combined_odds < self.min_combined_odds:
                    continue

                # Combined probability
                combined_prob = 1.0
                for b in combo:
                    combined_prob *= b.model_prob

                # Parlay EV
                parlay_ev = combined_prob * combined_odds - 1

                if parlay_ev > 0:
                    parlays.append({
                        "legs": [str(b) for b in combo],
                        "n_legs": size,
                        "combined_odds": round(combined_odds, 2),
                        "combined_prob": round(combined_prob, 4),
                        "parlay_ev": round(parlay_ev, 4),
                        "grades": [b.grade for b in combo],
                        "matches": [f"{b.home_team} vs {b.away_team}" for b in combo],
                    })

        # Sort by EV descending
        parlays.sort(key=lambda x: x["parlay_ev"], reverse=True)
        return parlays[:10]  # Top 10 parlays
