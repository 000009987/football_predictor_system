"""
Football Predictor System - Configuration
=========================================
Central configuration for leagues, models, and system parameters.
"""

# ─── SUPPORTED LEAGUES ─────────────────────────────────────────────────────────
LEAGUES = {
    "premier_league": {
        "name": "Premier League",
        "country": "England",
        "fd_code": "E0",          # football-data.co.uk code
        "understat_name": "EPL",
        "avg_goals": 2.7,
    },
    "laliga": {
        "name": "LaLiga",
        "country": "Spain",
        "fd_code": "SP1",
        "understat_name": "La_liga",
        "avg_goals": 2.5,
    },
    "bundesliga": {
        "name": "Bundesliga",
        "country": "Germany",
        "fd_code": "D1",
        "understat_name": "Bundesliga",
        "avg_goals": 2.9,
    },
    "ligue1": {
        "name": "Ligue 1",
        "country": "France",
        "fd_code": "F1",
        "understat_name": "Ligue_1",
        "avg_goals": 2.5,
    },
    "eredivisie": {
        "name": "Eredivisie",
        "country": "Netherlands",
        "fd_code": "N1",
        "understat_name": "Eredivisie",
        "avg_goals": 3.1,
    },
    "primeira_liga": {
        "name": "Primeira Liga",
        "country": "Portugal",
        "fd_code": "P1",
        "understat_name": "RPL",
        "avg_goals": 2.6,
    },
    "eliteserien": {
        "name": "Eliteserien",
        "country": "Norway",
        "fd_code": "No",
        "understat_name": None,
        "avg_goals": 2.8,
    },
    "saudi_league": {
        "name": "Saudi Pro League",
        "country": "Saudi Arabia",
        "fd_code": None,
        "understat_name": None,
        "avg_goals": 2.6,
    },
    "champions_league": {
        "name": "UEFA Champions League",
        "country": "Europe",
        "fd_code": None,
        "understat_name": None,
        "avg_goals": 2.8,
    },
    "europa_league": {
        "name": "UEFA Europa League",
        "country": "Europe",
        "fd_code": None,
        "understat_name": None,
        "avg_goals": 2.6,
    },
}

# ─── MODEL PARAMETERS ──────────────────────────────────────────────────────────
MODEL_CONFIG = {
    # Poisson / Dixon-Coles
    "home_advantage": 0.25,          # log-scale advantage for home team
    "decay_factor": 0.0065,          # time-decay for historical matches (per day)
    "min_matches_rating": 5,         # minimum matches before trusting ratings
    "recent_form_window": 6,         # matches to consider for recent form

    # Dixon-Coles correction
    "dc_rho": -0.13,                 # initial Dixon-Coles rho correlation

    # ELO system
    "elo_k_factor": 32,
    "elo_initial": 1500,
    "elo_home_bonus": 60,
    "elo_weight": 400,               # denominator in ELO probability formula

    # Bayesian updating
    "bayes_prior_alpha": 1.0,        # prior shape for offensive strength (Gamma)
    "bayes_prior_beta": 1.0,         # prior rate for offensive strength
    "bayes_learning_rate": 0.15,     # how much new data updates priors

    # Monte Carlo
    "mc_simulations": 10_000,        # number of virtual matches to simulate
    "mc_max_goals": 10,              # maximum goals to consider per team

    # Meta-model
    "meta_model_type": "xgboost",    # xgboost | logistic | random_forest
    "meta_test_size": 0.2,

    # Shot quality model
    "shot_quality_features": [
        "distance", "angle", "shot_type", "assist_type",
        "situation", "is_counter", "body_part"
    ],
}

# ─── VALUE BET THRESHOLDS ──────────────────────────────────────────────────────
VALUE_BET_CONFIG = {
    "min_ev": 0.03,               # minimum Expected Value to flag a bet
    "min_probability": 0.30,      # minimum model probability
    "max_probability": 0.90,      # maximum model probability (avoid certainties)
    "min_odds": 1.30,             # minimum acceptable odds
    "max_odds": 12.0,             # maximum acceptable odds
    "min_edge": 0.04,             # minimum probability edge over market
}

# ─── KELLY CRITERION ───────────────────────────────────────────────────────────
KELLY_CONFIG = {
    "fraction": 0.25,     # fractional Kelly (0.25 = Quarter Kelly, conservative)
    "max_stake_pct": 0.05,  # never bet more than 5% of bankroll
    "min_stake_pct": 0.005,  # minimum 0.5% of bankroll
}

# ─── SCORING THRESHOLDS ────────────────────────────────────────────────────────
SCORING_THRESHOLDS = {
    "A+": 85,
    "A":  70,
    "B":  55,
    "C":  40,
}

# ─── DATA PATHS ────────────────────────────────────────────────────────────────
import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
DB_PATH = os.path.join(BASE_DIR, "data", "football.db")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
MODELS_DIR = os.path.join(BASE_DIR, "models", "saved")

for _dir in [DATA_DIR, PROCESSED_DIR, REPORTS_DIR, MODELS_DIR]:
    os.makedirs(_dir, exist_ok=True)

# ─── FOOTBALL-DATA BASE URLs ───────────────────────────────────────────────────
FD_BASE_URL = "https://www.football-data.co.uk/mmz4281"
UNDERSTAT_BASE_URL = "https://understat.com"
FBREF_BASE_URL = "https://fbref.com/en"
