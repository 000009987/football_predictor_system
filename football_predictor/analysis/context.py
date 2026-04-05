"""
Football Predictor - Context Analyser
========================================
Analyses contextual factors that can affect match outcomes:
  - Player injuries and suspensions
  - Squad rotation / fatigue (fixture congestion)
  - Home/away travel burden
  - European competition schedule
  - Probable lineups
  - Relative importance of match (title race, relegation)
"""

import logging
import math
from datetime import datetime, timedelta
from typing import Optional
import sqlite3
import os

log = logging.getLogger(__name__)


class ContextAnalyser:
    """
    Produces adjustment multipliers for expected goals based on 
    contextual factors. Values:
      > 1.0 → team expected to perform better than base model suggests
      < 1.0 → team expected to perform worse
      = 1.0 → no adjustment
    """

    def __init__(self, db_path: str = None):
        if db_path is None:
            from config.settings import DB_PATH
            db_path = DB_PATH
        self.db_path = db_path

    # ─── FIXTURE CONGESTION / FATIGUE ─────────────────────────────────────────

    def days_since_last_match(self, team: str, before_date: str) -> Optional[int]:
        """Returns number of days since team's last match."""
        try:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            cur.execute("""
                SELECT MAX(date) FROM matches
                WHERE (home_team = ? OR away_team = ?)
                  AND date < ?
                  AND home_goals IS NOT NULL
            """, (team, team, before_date))
            row = cur.fetchone()
            conn.close()

            if row and row[0]:
                last_date = datetime.strptime(row[0], "%Y-%m-%d")
                match_date = datetime.strptime(before_date, "%Y-%m-%d")
                return (match_date - last_date).days
        except Exception as exc:
            log.debug("Days-since-last-match error: %s", exc)
        return None

    def matches_in_last_n_days(self, team: str, before_date: str, n: int = 14) -> int:
        """Count matches played by team in last n days."""
        try:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            start_date = (datetime.strptime(before_date, "%Y-%m-%d") - timedelta(days=n)).strftime("%Y-%m-%d")
            cur.execute("""
                SELECT COUNT(*) FROM matches
                WHERE (home_team = ? OR away_team = ?)
                  AND date >= ? AND date < ?
                  AND home_goals IS NOT NULL
            """, (team, team, start_date, before_date))
            count = cur.fetchone()[0]
            conn.close()
            return count
        except Exception:
            return 0

    def fatigue_factor(self, team: str, date: str) -> float:
        """
        Returns a multiplier [0.85 - 1.0] based on fixture congestion.
        More matches recently = more fatigue = lower factor.
        """
        days_rest = self.days_since_last_match(team, date)
        matches_14d = self.matches_in_last_n_days(team, date, 14)

        factor = 1.0

        # Rest days penalty
        if days_rest is not None:
            if days_rest <= 3:
                factor *= 0.88   # Severe fatigue (midweek + weekend)
            elif days_rest <= 5:
                factor *= 0.93   # Moderate fatigue
            elif days_rest <= 7:
                factor *= 0.97   # Mild fatigue

        # Fixture pile-up (e.g., 3+ games in 14 days)
        if matches_14d >= 4:
            factor *= 0.90
        elif matches_14d == 3:
            factor *= 0.95

        return round(max(0.80, factor), 4)

    # ─── INJURY / SUSPENSION IMPACT ──────────────────────────────────────────

    def injury_factor(self, team: str, date: str) -> float:
        """
        Returns a multiplier based on known injuries/suspensions.
        Key player missing → larger penalty.
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            cur.execute("""
                SELECT player, status, importance FROM injuries
                WHERE team = ? AND (return_date IS NULL OR return_date >= ?)
            """, (team, date))
            injuries = cur.fetchall()
            conn.close()
        except Exception:
            return 1.0

        factor = 1.0
        for player, status, importance in injuries:
            if importance == "key":
                factor *= 0.92
            elif importance == "regular":
                factor *= 0.97

        return round(max(0.70, factor), 4)

    # ─── RECENT FORM ─────────────────────────────────────────────────────────

    def recent_form(self, team: str, before_date: str, n: int = 6) -> dict:
        """
        Recent form: points/game, goals scored/conceded, xG in last n matches.
        Returns dict with form metrics.
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            cur.execute("""
                SELECT home_team, away_team, home_goals, away_goals,
                       home_xg, away_xg, result, date
                FROM matches
                WHERE (home_team = ? OR away_team = ?)
                  AND date < ?
                  AND home_goals IS NOT NULL
                ORDER BY date DESC LIMIT ?
            """, (team, team, before_date, n))
            rows = cur.fetchall()
            conn.close()
        except Exception as exc:
            log.debug("Form query error: %s", exc)
            return {}

        if not rows:
            return {"form_pts": 1.5, "goals_scored": 1.3, "goals_conceded": 1.3,
                    "xg_scored": 1.2, "xg_conceded": 1.2, "n": 0}

        pts = 0
        goals_scored = []
        goals_conceded = []
        xg_scored = []
        xg_conceded = []

        for row in rows:
            home, away, hg, ag, hxg, axg, result, _ = row
            is_home = (home == team)
            if is_home:
                gs, gc = hg or 0, ag or 0
                xs, xc = hxg or gs, axg or gc
                if result == "H":
                    pts += 3
                elif result == "D":
                    pts += 1
            else:
                gs, gc = ag or 0, hg or 0
                xs, xc = axg or gs, hxg or gc
                if result == "A":
                    pts += 3
                elif result == "D":
                    pts += 1

            goals_scored.append(gs)
            goals_conceded.append(gc)
            xg_scored.append(xs)
            xg_conceded.append(xc)

        n_games = len(rows)
        return {
            "form_pts": round(pts / n_games, 3),
            "goals_scored": round(sum(goals_scored) / n_games, 3),
            "goals_conceded": round(sum(goals_conceded) / n_games, 3),
            "xg_scored": round(sum(xg_scored) / n_games, 3),
            "xg_conceded": round(sum(xg_conceded) / n_games, 3),
            "n": n_games,
            "last_results": [
                "W" if (r == "H" and h == team) or (r == "A" and a == team)
                else "D" if r == "D" else "L"
                for h, a, hg, ag, hxg, axg, r, _ in rows
            ]
        }

    def form_factor(self, form: dict) -> float:
        """
        Convert form metrics to a lambda multiplier.
        High form → multiplier > 1, poor form → < 1.
        """
        if not form or form.get("n", 0) == 0:
            return 1.0

        # Normalise pts/game (max 3 = perfect form)
        pts_norm = form.get("form_pts", 1.5) / 3.0
        # Scale to [0.90, 1.10]
        factor = 0.90 + pts_norm * 0.20

        return round(max(0.85, min(1.15, factor)), 4)

    # ─── COMBINED CONTEXT FACTOR ─────────────────────────────────────────────

    def get_context(self, home: str, away: str, date: str) -> dict:
        """
        Compute all contextual factors for a match.
        Returns dict with context_home and context_away multipliers.
        """
        home_form = self.recent_form(home, date)
        away_form = self.recent_form(away, date)

        home_fatigue = self.fatigue_factor(home, date)
        away_fatigue = self.fatigue_factor(away, date)

        home_injury = self.injury_factor(home, date)
        away_injury = self.injury_factor(away, date)

        home_form_mult = self.form_factor(home_form)
        away_form_mult = self.form_factor(away_form)

        # Combined context multipliers
        context_home = home_form_mult * home_fatigue * home_injury
        context_away = away_form_mult * away_fatigue * away_injury

        return {
            "context_home": round(context_home, 4),
            "context_away": round(context_away, 4),
            "home_form": home_form,
            "away_form": away_form,
            "home_fatigue": home_fatigue,
            "away_fatigue": away_fatigue,
            "home_injury": home_injury,
            "away_injury": away_injury,
            "xg_home_recent": home_form.get("xg_scored", 1.2),
            "xg_away_recent": away_form.get("xg_scored", 1.0),
            "form_home": home_form.get("form_pts", 1.5),
            "form_away": away_form.get("form_pts", 1.5),
        }
