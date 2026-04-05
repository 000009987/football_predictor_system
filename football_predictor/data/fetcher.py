"""
Football Predictor - Data Acquisition
======================================
Fetches historical and upcoming match data from free sources:
  - football-data.co.uk  (historical results + odds)
  - Understat             (expected goals xG)
  - FBref                 (advanced stats via scraping)
  - Sofascore / Transfermarkt (injuries, lineups)
"""

import os
import time
import json
import logging
import sqlite3
from datetime import datetime, timedelta
from typing import Optional

import requests
import pandas as pd
from bs4 import BeautifulSoup

# Add parent dir to path when running standalone
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import (
    DATA_DIR, PROCESSED_DIR, DB_PATH,
    LEAGUES, FD_BASE_URL, UNDERSTAT_BASE_URL
)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}


# ─── DATABASE INITIALISATION ───────────────────────────────────────────────────

def init_database():
    """Create SQLite schema if not exists."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.executescript("""
        CREATE TABLE IF NOT EXISTS matches (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            league           TEXT NOT NULL,
            season           TEXT NOT NULL,
            date             TEXT NOT NULL,
            home_team        TEXT NOT NULL,
            away_team        TEXT NOT NULL,
            home_goals       INTEGER,
            away_goals       INTEGER,
            home_xg          REAL,
            away_xg          REAL,
            home_shots       INTEGER,
            away_shots       INTEGER,
            home_shots_target INTEGER,
            away_shots_target INTEGER,
            home_possession  REAL,
            away_possession  REAL,
            result           TEXT,          -- H / D / A
            source           TEXT,
            created_at       TEXT DEFAULT (datetime('now')),
            UNIQUE(league, season, date, home_team, away_team)
        );

        CREATE TABLE IF NOT EXISTS odds (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            match_id     INTEGER REFERENCES matches(id),
            bookmaker    TEXT,
            market       TEXT,              -- 1X2 / over25 / btts / etc
            home_odds    REAL,
            draw_odds    REAL,
            away_odds    REAL,
            line         REAL,              -- for over/under lines
            yes_odds     REAL,              -- for BTTS / over
            no_odds      REAL,
            opening_odds TEXT,             -- JSON string of opening odds
            closing_odds TEXT,             -- JSON string of closing odds
            recorded_at  TEXT DEFAULT (datetime('now')),
            UNIQUE(match_id, bookmaker, market)
        );

        CREATE TABLE IF NOT EXISTS team_ratings (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            team           TEXT NOT NULL,
            league         TEXT NOT NULL,
            season         TEXT NOT NULL,
            attack_rating  REAL,
            defense_rating REAL,
            elo_rating     REAL DEFAULT 1500,
            bayes_attack_alpha REAL DEFAULT 1.0,
            bayes_attack_beta  REAL DEFAULT 1.0,
            bayes_defense_alpha REAL DEFAULT 1.0,
            bayes_defense_beta  REAL DEFAULT 1.0,
            matches_played INTEGER DEFAULT 0,
            updated_at     TEXT DEFAULT (datetime('now')),
            UNIQUE(team, league, season)
        );

        CREATE TABLE IF NOT EXISTS predictions (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            match_id       INTEGER REFERENCES matches(id),
            model          TEXT,
            prob_home      REAL,
            prob_draw      REAL,
            prob_away      REAL,
            lambda_home    REAL,
            lambda_away    REAL,
            meta_prob_home REAL,
            meta_prob_draw REAL,
            meta_prob_away REAL,
            created_at     TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS value_bets (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            match_id       INTEGER REFERENCES matches(id),
            market         TEXT,
            selection      TEXT,
            model_prob     REAL,
            market_prob    REAL,
            odds           REAL,
            ev             REAL,
            clv            REAL,
            score          REAL,
            grade          TEXT,           -- A+ / A / B / C
            stake_pct      REAL,
            result         TEXT,           -- W / L / P (pending)
            created_at     TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS injuries (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            team       TEXT NOT NULL,
            player     TEXT NOT NULL,
            status     TEXT,               -- injured / suspended / doubt
            return_date TEXT,
            importance TEXT,               -- key / regular / squad
            source     TEXT,
            updated_at TEXT DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS idx_matches_league  ON matches(league);
        CREATE INDEX IF NOT EXISTS idx_matches_teams   ON matches(home_team, away_team);
        CREATE INDEX IF NOT EXISTS idx_matches_date    ON matches(date);
        CREATE INDEX IF NOT EXISTS idx_value_bets_date ON value_bets(created_at);
    """)

    conn.commit()
    conn.close()
    log.info("Database initialised at %s", DB_PATH)


# ─── FOOTBALL-DATA.CO.UK ───────────────────────────────────────────────────────

def fetch_fd_season(league_key: str, season: str) -> pd.DataFrame:
    """
    Download one season from football-data.co.uk.

    season format: '2324' for 2023/2024
    """
    league = LEAGUES.get(league_key)
    if not league or not league.get("fd_code"):
        log.warning("No football-data code for %s", league_key)
        return pd.DataFrame()

    url = f"{FD_BASE_URL}/{season}/{league['fd_code']}.csv"
    log.info("Fetching %s", url)

    try:
        resp = requests.get(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        from io import StringIO
        df = pd.read_csv(StringIO(resp.text), on_bad_lines='skip')
        df["_league"] = league_key
        df["_season"] = season
        return df
    except Exception as exc:
        log.error("Failed to fetch %s: %s", url, exc)
        return pd.DataFrame()


def parse_fd_dataframe(df: pd.DataFrame, league_key: str, season: str) -> list[dict]:
    """Parse raw football-data CSV into normalised match dicts."""
    records = []
    col_map = {
        "Date": "date", "HomeTeam": "home_team", "AwayTeam": "away_team",
        "FTHG": "home_goals", "FTAG": "away_goals", "FTR": "result",
        "HS": "home_shots", "AS": "away_shots",
        "HST": "home_shots_target", "AST": "away_shots_target",
        # odds columns (multiple bookmakers - take first available)
        "B365H": "b365_home", "B365D": "b365_draw", "B365A": "b365_away",
        "BWH": "bw_home", "BWD": "bw_draw", "BWA": "bw_away",
        "B365>2.5": "b365_over25", "B365<2.5": "b365_under25",
        "B365AH": "b365_ah_home", "B365AHA": "b365_ah_away",
    }

    df = df.rename(columns=col_map)
    required = ["date", "home_team", "away_team", "home_goals", "away_goals"]
    df = df.dropna(subset=required)

    for _, row in df.iterrows():
        rec = {
            "league": league_key,
            "season": season,
            "date": _parse_date(str(row.get("date", ""))),
            "home_team": str(row.get("home_team", "")).strip(),
            "away_team": str(row.get("away_team", "")).strip(),
            "home_goals": _safe_int(row.get("home_goals")),
            "away_goals": _safe_int(row.get("away_goals")),
            "home_shots": _safe_int(row.get("home_shots")),
            "away_shots": _safe_int(row.get("away_shots")),
            "home_shots_target": _safe_int(row.get("home_shots_target")),
            "away_shots_target": _safe_int(row.get("away_shots_target")),
            "result": str(row.get("result", "")).strip() or None,
            "source": "football-data",
            # odds
            "odds_b365_home": _safe_float(row.get("b365_home")),
            "odds_b365_draw": _safe_float(row.get("b365_draw")),
            "odds_b365_away": _safe_float(row.get("b365_away")),
            "odds_over25": _safe_float(row.get("b365_over25")),
            "odds_under25": _safe_float(row.get("b365_under25")),
        }
        if rec["date"] and rec["home_team"] and rec["away_team"]:
            records.append(rec)
    return records


def store_matches(records: list[dict]):
    """Upsert match records into the database."""
    if not records:
        return

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    inserted = 0
    for rec in records:
        try:
            cur.execute("""
                INSERT OR IGNORE INTO matches
                    (league, season, date, home_team, away_team,
                     home_goals, away_goals, home_shots, away_shots,
                     home_shots_target, away_shots_target, result, source)
                VALUES (?,?,?,?,?, ?,?,?,?,?,?,?,?)
            """, (
                rec["league"], rec["season"], rec["date"],
                rec["home_team"], rec["away_team"],
                rec["home_goals"], rec["away_goals"],
                rec.get("home_shots"), rec.get("away_shots"),
                rec.get("home_shots_target"), rec.get("away_shots_target"),
                rec.get("result"), rec.get("source"),
            ))
            if cur.rowcount:
                match_id = cur.lastrowid
                # Store B365 odds if available
                if rec.get("odds_b365_home"):
                    cur.execute("""
                        INSERT OR IGNORE INTO odds
                            (match_id, bookmaker, market, home_odds, draw_odds, away_odds)
                        VALUES (?,?,?,?,?,?)
                    """, (match_id, "B365", "1X2",
                          rec["odds_b365_home"], rec.get("odds_b365_draw"),
                          rec.get("odds_b365_away")))
                if rec.get("odds_over25"):
                    cur.execute("""
                        INSERT OR IGNORE INTO odds
                            (match_id, bookmaker, market, line, yes_odds, no_odds)
                        VALUES (?,?,?,?,?,?)
                    """, (match_id, "B365", "over_under", 2.5,
                          rec["odds_over25"], rec.get("odds_under25")))
                inserted += 1
        except sqlite3.IntegrityError:
            pass

    conn.commit()
    conn.close()
    log.info("Stored %d new records", inserted)


# ─── UNDERSTAT XG FETCHER ──────────────────────────────────────────────────────

def fetch_understat_league(league_key: str, season: int) -> pd.DataFrame:
    """
    Fetch xG data from Understat for a league and season.
    Uses JSON embedded in the HTML page.
    season: integer year, e.g. 2023 for 2023/2024
    """
    league = LEAGUES.get(league_key)
    if not league or not league.get("understat_name"):
        log.warning("No Understat mapping for %s", league_key)
        return pd.DataFrame()

    url = f"{UNDERSTAT_BASE_URL}/league/{league['understat_name']}/{season}"
    log.info("Fetching Understat: %s", url)
    time.sleep(1.5)  # polite crawling

    try:
        resp = requests.get(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        # Understat embeds data as JSON inside <script> tags
        for script in soup.find_all("script"):
            text = script.string or ""
            if "datesData" in text:
                # Extract JSON between JSON.parse(' ... ')
                start = text.find("JSON.parse('") + 12
                end = text.find("')", start)
                raw = text[start:end]
                # unescape
                raw = raw.encode().decode("unicode_escape")
                data = json.loads(raw)
                rows = []
                for match in data:
                    rows.append({
                        "date": match.get("datetime", "")[:10],
                        "home_team": match.get("h", {}).get("title", ""),
                        "away_team": match.get("a", {}).get("title", ""),
                        "home_goals": _safe_int(match.get("goals", {}).get("h")),
                        "away_goals": _safe_int(match.get("goals", {}).get("a")),
                        "home_xg": _safe_float(match.get("xG", {}).get("h")),
                        "away_xg": _safe_float(match.get("xG", {}).get("a")),
                        "forecast_home": _safe_float(match.get("forecast", {}).get("w")),
                        "forecast_draw": _safe_float(match.get("forecast", {}).get("d")),
                        "forecast_away": _safe_float(match.get("forecast", {}).get("l")),
                    })
                return pd.DataFrame(rows)

    except Exception as exc:
        log.error("Understat fetch error: %s", exc)

    return pd.DataFrame()


def merge_xg_into_db(xg_df: pd.DataFrame, league_key: str, season: str):
    """Update xG columns in the matches table from Understat data."""
    if xg_df.empty:
        return

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    updated = 0

    for _, row in xg_df.iterrows():
        cur.execute("""
            UPDATE matches SET home_xg = ?, away_xg = ?
            WHERE league = ? AND date = ? AND home_team LIKE ? AND away_team LIKE ?
        """, (
            row.get("home_xg"), row.get("away_xg"),
            league_key, row.get("date"),
            f"%{row.get('home_team', '')}%",
            f"%{row.get('away_team', '')}%",
        ))
        updated += cur.rowcount

    conn.commit()
    conn.close()
    log.info("Updated xG for %d matches", updated)


# ─── INJURIES & LINEUPS (Sofascore / Transfermarkt scraping) ──────────────────

def fetch_injuries_transfermarkt(team_name: str) -> list[dict]:
    """
    Scrape injury/suspension data from Transfermarkt.
    Returns list of {player, status, return_date, importance}
    """
    # Transfermarkt uses team slugs - simplified lookup
    slug = team_name.lower().replace(" ", "-").replace(".", "")
    url = f"https://www.transfermarkt.com/{slug}/sperrenundstrafen/verein/0"

    injuries = []
    try:
        resp = requests.get(url, headers=HEADERS, timeout=20)
        if resp.status_code != 200:
            return []
        soup = BeautifulSoup(resp.text, "html.parser")
        table = soup.find("table", {"class": "items"})
        if not table:
            return []
        for row in table.find_all("tr", {"class": ["odd", "even"]}):
            cells = row.find_all("td")
            if len(cells) >= 4:
                injuries.append({
                    "team": team_name,
                    "player": cells[1].get_text(strip=True),
                    "status": "suspended",
                    "return_date": cells[-1].get_text(strip=True),
                    "importance": "unknown",
                    "source": "transfermarkt",
                })
    except Exception as exc:
        log.debug("Injury fetch error for %s: %s", team_name, exc)

    return injuries


def fetch_upcoming_fixtures(league_key: str) -> list[dict]:
    """
    Fetch upcoming fixtures from football-data.co.uk fixtures page.
    Returns list of {date, home_team, away_team, league}
    """
    league = LEAGUES.get(league_key)
    if not league or not league.get("fd_code"):
        return []

    url = f"https://www.football-data.co.uk/fixtures.csv"
    log.info("Fetching upcoming fixtures from %s", url)

    try:
        resp = requests.get(url, headers=HEADERS, timeout=20)
        resp.raise_for_status()
        from io import StringIO
        df = pd.read_csv(StringIO(resp.text), on_bad_lines='skip')
        df.columns = df.columns.str.strip()

        fixtures = []
        for _, row in df.iterrows():
            # Filter by division/league code
            div = str(row.get("Div", "")).strip()
            if div != league["fd_code"]:
                continue
            date_str = _parse_date(str(row.get("Date", "")))
            if not date_str:
                continue
            fixtures.append({
                "league": league_key,
                "date": date_str,
                "home_team": str(row.get("HomeTeam", "")).strip(),
                "away_team": str(row.get("AwayTeam", "")).strip(),
                "odds_home": _safe_float(row.get("B365H")),
                "odds_draw": _safe_float(row.get("B365D")),
                "odds_away": _safe_float(row.get("B365A")),
                "odds_over25": _safe_float(row.get("B365>2.5")),
                "odds_under25": _safe_float(row.get("B365<2.5")),
            })
        return fixtures

    except Exception as exc:
        log.error("Fixture fetch error: %s", exc)
        return []


# ─── BATCH DATA UPDATE ─────────────────────────────────────────────────────────

def update_all_leagues(seasons: list[str] = None):
    """
    Download latest data for all supported leagues.
    seasons: list like ['2223', '2324'] - defaults to last 3 seasons
    """
    if seasons is None:
        current_year = datetime.now().year % 100
        seasons = [
            f"{current_year - 3}{current_year - 2:02d}",
            f"{current_year - 2}{current_year - 1:02d}",
            f"{current_year - 1}{current_year:02d}",
        ]

    init_database()

    for league_key in LEAGUES:
        league = LEAGUES[league_key]
        if not league.get("fd_code"):
            continue

        for season in seasons:
            log.info("Updating %s season %s", league_key, season)
            raw_df = fetch_fd_season(league_key, season)
            if not raw_df.empty:
                records = parse_fd_dataframe(raw_df, league_key, season)
                store_matches(records)
            time.sleep(0.5)  # polite delay


def update_xg_data(season_year: int = None):
    """Update xG from Understat for all supported leagues."""
    if season_year is None:
        season_year = datetime.now().year - 1  # conservative default

    for league_key in LEAGUES:
        xg_df = fetch_understat_league(league_key, season_year)
        if not xg_df.empty:
            season_str = f"{str(season_year)[-2:]}{str(season_year + 1)[-2:]}"
            merge_xg_into_db(xg_df, league_key, season_str)
        time.sleep(2)


# ─── LOAD DATA FOR MODELLING ───────────────────────────────────────────────────

def load_matches(
    league_key: Optional[str] = None,
    seasons: Optional[list] = None,
    min_date: Optional[str] = None,
) -> pd.DataFrame:
    """Load match data from SQLite into a DataFrame for modelling."""
    conn = sqlite3.connect(DB_PATH)

    query = "SELECT * FROM matches WHERE home_goals IS NOT NULL"
    params = []

    if league_key:
        query += " AND league = ?"
        params.append(league_key)
    if seasons:
        placeholders = ",".join("?" * len(seasons))
        query += f" AND season IN ({placeholders})"
        params.extend(seasons)
    if min_date:
        query += " AND date >= ?"
        params.append(min_date)

    query += " ORDER BY date ASC"

    df = pd.read_sql_query(query, conn, params=params)
    conn.close()

    # Derived columns
    df["date"] = pd.to_datetime(df["date"])
    df["total_goals"] = df["home_goals"] + df["away_goals"]
    df["over25"] = (df["total_goals"] > 2.5).astype(int)
    df["btts"] = ((df["home_goals"] > 0) & (df["away_goals"] > 0)).astype(int)
    df["home_win"] = (df["result"] == "H").astype(int)
    df["draw"] = (df["result"] == "D").astype(int)
    df["away_win"] = (df["result"] == "A").astype(int)

    return df


def load_odds(match_id: int) -> pd.DataFrame:
    """Load odds for a specific match."""
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT * FROM odds WHERE match_id = ?", conn, params=(match_id,)
    )
    conn.close()
    return df


# ─── UTILITY FUNCTIONS ─────────────────────────────────────────────────────────

def _parse_date(date_str: str) -> Optional[str]:
    """Try multiple date formats and return ISO 8601 string."""
    for fmt in ("%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d", "%d-%m-%Y", "%d.%m.%Y"):
        try:
            return datetime.strptime(date_str.strip(), fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def _safe_int(val) -> Optional[int]:
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


def _safe_float(val) -> Optional[float]:
    try:
        f = float(val)
        return f if f > 0 else None
    except (TypeError, ValueError):
        return None


# ─── CLI ENTRY POINT ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Football data updater")
    parser.add_argument("--init-db", action="store_true", help="Initialise database")
    parser.add_argument("--update-all", action="store_true", help="Download all leagues")
    parser.add_argument("--update-xg", type=int, metavar="YEAR", help="Update xG for season year")
    parser.add_argument("--seasons", nargs="+", help="Season codes e.g. 2324 2425")
    args = parser.parse_args()

    if args.init_db:
        init_database()
    if args.update_all:
        update_all_leagues(args.seasons)
    if args.update_xg:
        update_xg_data(args.update_xg)
