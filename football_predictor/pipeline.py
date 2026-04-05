"""
Football Predictor - Main Prediction Pipeline
==============================================
Orchestrates all modules to produce daily betting recommendations.

Usage:
    python pipeline.py --predict-today
    python pipeline.py --match "Arsenal" "Chelsea" --league premier_league
    python pipeline.py --update-data
    python pipeline.py --backtest --league premier_league
"""

import os
import sys
import json
import logging
import sqlite3
import argparse
from datetime import date, datetime
from typing import Optional

import pandas as pd
import numpy as np

# ─── Add parent directory to path ─────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.settings import (
    LEAGUES, DB_PATH, REPORTS_DIR, MODELS_DIR, MODEL_CONFIG
)
from data.fetcher import (
    init_database, load_matches, fetch_upcoming_fixtures,
    update_all_leagues, update_xg_data,
)
from models.statistical import (
    TeamRatings, EloRatings, BayesianTeamModel,
    PoissonModel, DixonColesModel, MonteCarloSimulator,
    estimate_lambdas,
)
from models.meta_model import MetaModel
from analysis.value_detection import (
    ValueBetDetector, BetScorer, KellySizer,
    ParlayBuilder, MarketOdds, CLVAnalyzer,
)
from analysis.context import ContextAnalyser
from analysis.backtesting import Backtester, compute_model_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(REPORTS_DIR, "pipeline.log")),
    ]
)
log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# PREDICTOR (core per-match prediction engine)
# ══════════════════════════════════════════════════════════════════════════════

class FootballPredictor:
    """
    Core predictor that wraps all statistical models.
    Call .fit() once, then .predict() for any match.
    """

    def __init__(self, league_key: Optional[str] = None):
        self.league_key = league_key
        self.ratings = TeamRatings(
            decay_factor=MODEL_CONFIG["decay_factor"],
            home_advantage=MODEL_CONFIG["home_advantage"],
        )
        self.elo = EloRatings(
            k=MODEL_CONFIG["elo_k_factor"],
            initial=MODEL_CONFIG["elo_initial"],
            home_bonus=MODEL_CONFIG["elo_home_bonus"],
        )
        self.bayesian = BayesianTeamModel(
            prior_alpha=MODEL_CONFIG["bayes_prior_alpha"],
            prior_beta=MODEL_CONFIG["bayes_prior_beta"],
            learning_rate=MODEL_CONFIG["bayes_learning_rate"],
        )
        self.poisson = PoissonModel(max_goals=MODEL_CONFIG["mc_max_goals"])
        self.dc_model = DixonColesModel(
            rho=MODEL_CONFIG["dc_rho"],
            max_goals=MODEL_CONFIG["mc_max_goals"],
        )
        self.mc = MonteCarloSimulator(
            n_sims=MODEL_CONFIG["mc_simulations"],
            max_goals=MODEL_CONFIG["mc_max_goals"],
        )
        self.meta = MetaModel(model_type=MODEL_CONFIG["meta_model_type"])
        self.context = ContextAnalyser()
        self.is_fitted = False
        self.league_avg = 2.7
        self._training_data = None

    def fit(self, min_date: Optional[str] = None, seasons: Optional[list] = None):
        """Load data and fit all models."""
        log.info("Loading training data...")
        df = load_matches(
            league_key=self.league_key,
            seasons=seasons,
            min_date=min_date,
        )

        if df.empty:
            log.warning("No training data found!")
            return self

        log.info("Loaded %d matches for training", len(df))
        self._training_data = df
        self.league_avg = df["total_goals"].mean()

        # Fit each model
        log.info("Fitting MLE team ratings...")
        self.ratings.fit(df, league=self.league_key or "all")

        log.info("Fitting ELO ratings...")
        self.elo.fit(df)

        log.info("Fitting Bayesian team model...")
        self.bayesian.fit(df, decay_factor=MODEL_CONFIG["decay_factor"])

        # Fit Dixon-Coles rho
        log.info("Fitting Dixon-Coles rho...")
        self.dc_model.fit_rho(df)

        # Build meta-model training features
        log.info("Training meta-model...")
        self._fit_meta_model(df)

        self.is_fitted = True
        log.info("All models fitted successfully")
        return self

    def _fit_meta_model(self, df: pd.DataFrame):
        """Build feature matrix and train meta-model on historical data."""
        if len(df) < 200:
            log.warning("Too few matches for meta-model training (%d)", len(df))
            return

        features = []
        labels = []

        # Use subset for speed (last N matches)
        sample = df.tail(2000).copy()

        for _, row in sample.iterrows():
            try:
                preds = self._base_predictions(
                    home=row["home_team"],
                    away=row["away_team"],
                    date=str(row["date"].date()) if hasattr(row["date"], "date") else str(row["date"])[:10],
                )
                feat = self.meta.build_features(preds)
                features.append(feat)

                # Label: 0=home, 1=draw, 2=away
                result = row.get("result", "")
                label = {"H": 0, "D": 1, "A": 2}.get(result, -1)
                if label >= 0:
                    labels.append(label)
                else:
                    features.pop()  # discard

            except Exception as exc:
                log.debug("Meta feature error: %s", exc)
                continue

        if features and labels:
            X = np.array(features)
            y = np.array(labels)
            self.meta.fit(X, y)

    def _base_predictions(self, home: str, away: str, date: str) -> dict:
        """Run all base models and return prediction dict for meta-model."""
        # Context adjustments
        ctx = self.context.get_context(home, away, date)

        # Lambda estimates
        lam_dict = estimate_lambdas(
            home=home, away=away,
            ratings=self.ratings,
            bayesian=self.bayesian,
            elo=self.elo,
            recent_home_xg=ctx.get("xg_home_recent"),
            recent_away_xg=ctx.get("xg_away_recent"),
            league_avg=self.league_avg,
            context_home=ctx.get("context_home", 1.0),
            context_away=ctx.get("context_away", 1.0),
        )
        lam_h = lam_dict["lambda_home"]
        lam_a = lam_dict["lambda_away"]

        # Poisson classic
        ph, pd_, pa = self.poisson.probabilities_1x2(lam_h, lam_a)
        poisson_probs = {"prob_home": ph, "prob_draw": pd_, "prob_away": pa}

        # Dixon-Coles
        dc_mat = self.dc_model.score_matrix(lam_h, lam_a)
        dc_home = float(np.tril(dc_mat, -1).sum())
        dc_draw = float(np.trace(dc_mat))
        dc_away = float(np.triu(dc_mat, 1).sum())
        dc_probs = {"prob_home": dc_home, "prob_draw": dc_draw, "prob_away": dc_away}

        # Monte Carlo
        mc_results = self.mc.simulate(lam_h, lam_a)

        # ELO
        elo_ph, elo_pd, elo_pa = self.elo.win_prob_three_way(home, away)
        elo_probs = {
            "prob_home": elo_ph, "prob_draw": elo_pd, "prob_away": elo_pa,
            "p_home_win": elo_ph,
            "elo_home": self.elo.get(home),
            "elo_away": self.elo.get(away),
        }

        return {
            "poisson": poisson_probs,
            "poisson_xg": poisson_probs,  # in full system, would use xG-adjusted λ
            "dixon_coles": dc_probs,
            "monte_carlo": mc_results,
            "elo": elo_probs,
            "lambdas": lam_dict,
            "context": ctx,
        }

    def predict(self, home: str, away: str,
                date: Optional[str] = None,
                market_odds: Optional[list] = None) -> dict:
        """
        Full prediction pipeline for a single match.
        Returns comprehensive prediction with value bets.
        """
        if date is None:
            date = str(datetime.now().date())

        log.info("Predicting: %s vs %s (%s)", home, away, date)

        # Get base model predictions
        base_preds = self._base_predictions(home, away, date)

        # Meta-model ensemble
        meta_probs = self.meta.predict(base_preds)

        # Combine lambda estimates for market probability generation
        lam_dict = base_preds["lambdas"]
        lam_h = lam_dict["lambda_home"]
        lam_a = lam_dict["lambda_away"]

        # Generate all market probabilities from Dixon-Coles (best calibrated)
        dc_mat = self.dc_model.score_matrix(lam_h, lam_a)
        mc_results = base_preds["monte_carlo"]

        # 1X2 - use meta-model
        prob_home = meta_probs["meta_prob_home"]
        prob_draw = meta_probs["meta_prob_draw"]
        prob_away = meta_probs["meta_prob_away"]

        # Over/Under - from MC simulation (better for totals)
        prob_over25 = mc_results.get("prob_over25", 0)
        prob_under25 = mc_results.get("prob_under25", 0)
        prob_over15 = mc_results.get("prob_over15", 0)
        prob_over35 = mc_results.get("prob_over35", 0)
        prob_btts = mc_results.get("prob_btts", 0)

        # Build model_probs dict for value detection
        model_probs = {
            "prob_home": prob_home,
            "prob_draw": prob_draw,
            "prob_away": prob_away,
            "prob_over25": prob_over25,
            "prob_under25": prob_under25,
            "prob_over15": prob_over15,
            "prob_over35": prob_over35,
            "prob_btts": prob_btts,
            "prob_over05": mc_results.get("prob_over05", 0),
        }

        # Value bet detection
        value_bets = []
        if market_odds:
            detector = ValueBetDetector()
            value_bets = detector.detect(
                match_id=0,
                home_team=home, away_team=away,
                league=self.league_key or "unknown",
                date=date,
                model_probs=model_probs,
                market_odds=market_odds,
            )

            # Score and size each bet
            scorer = BetScorer()
            sizer = KellySizer()
            for bet in value_bets:
                mc_agrees = (
                    mc_results.get("prob_home", 0)
                    if bet.selection == "home"
                    else mc_results.get("prob_away", 0)
                    if bet.selection == "away"
                    else mc_results.get("prob_draw", 0)
                )
                model_consistency = _model_consistency(base_preds, bet.selection)
                bet.score, bet.grade = scorer.score(
                    bet,
                    model_consistency=model_consistency,
                    mc_agreement=min(mc_agrees / max(bet.model_prob, 0.01), 1.0),
                )
                stake = sizer.fractional_kelly(bet.model_prob, bet.odds)
                bet.stake_pct = sizer.grade_stake(bet.grade, stake)

        # Exact score predictions (top 10)
        exact_scores = sorted(
            mc_results.get("exact_scores", {}).items(),
            key=lambda x: x[1], reverse=True
        )[:10]

        # Asian handicap approximation
        elo_diff = self.elo.get(home) + MODEL_CONFIG["elo_home_bonus"] - self.elo.get(away)
        ah_line = round(elo_diff / 200 * 0.5) * 0.5  # rough AH estimate

        return {
            "match": f"{home} vs {away}",
            "home_team": home,
            "away_team": away,
            "league": self.league_key,
            "date": date,

            # Main probabilities
            "prob_home": round(prob_home, 4),
            "prob_draw": round(prob_draw, 4),
            "prob_away": round(prob_away, 4),

            # Over/Under
            "prob_over05": round(prob_over05 if (prob_over05 := mc_results.get("prob_over05", 0)) else 0, 4),
            "prob_over15": round(prob_over15, 4),
            "prob_over25": round(prob_over25, 4),
            "prob_over35": round(prob_over35, 4),
            "prob_under25": round(prob_under25, 4),

            # BTTS
            "prob_btts": round(prob_btts, 4),
            "prob_no_btts": round(1 - prob_btts, 4),

            # Expected goals
            "lambda_home": round(lam_h, 3),
            "lambda_away": round(lam_a, 3),

            # Asian handicap
            "asian_handicap_line": ah_line,

            # Top exact scores
            "exact_scores": {k: round(v, 4) for k, v in exact_scores},

            # Model breakdown
            "model_breakdown": {
                "poisson": base_preds["poisson"],
                "dixon_coles": base_preds["dixon_coles"],
                "elo": {
                    "prob_home": round(base_preds["elo"]["prob_home"], 4),
                    "prob_draw": round(base_preds["elo"]["prob_draw"], 4),
                    "prob_away": round(base_preds["elo"]["prob_away"], 4),
                    "elo_home": round(self.elo.get(home), 1),
                    "elo_away": round(self.elo.get(away), 1),
                },
                "monte_carlo": {
                    k: v for k, v in mc_results.items()
                    if k not in ("exact_scores",)
                },
                "meta_model": meta_probs,
            },

            # Context
            "context": base_preds["context"],

            # Value bets
            "value_bets": [
                {
                    "market": b.market,
                    "selection": b.selection,
                    "odds": b.odds,
                    "model_prob": b.model_prob,
                    "market_prob": b.market_prob,
                    "ev": b.ev,
                    "edge": b.edge,
                    "score": b.score,
                    "grade": b.grade,
                    "stake_pct": b.stake_pct,
                }
                for b in sorted(value_bets, key=lambda x: x.score, reverse=True)
            ],
        }


# ══════════════════════════════════════════════════════════════════════════════
# DAILY PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

class DailyPipeline:
    """
    Full daily pipeline: update data → fit models → analyse fixtures → report.
    """

    def __init__(self):
        self.predictors: dict[str, FootballPredictor] = {}
        self.clv_analyzer = CLVAnalyzer()
        self.parlay_builder = ParlayBuilder()

    def run(
        self,
        update_data: bool = True,
        target_date: Optional[str] = None,
        bankroll: float = 1000.0,
    ) -> dict:
        """Execute full daily pipeline."""
        log.info("=" * 60)
        log.info("DAILY PIPELINE STARTED %s", datetime.now().isoformat())
        log.info("=" * 60)

        if target_date is None:
            target_date = str(date.today())

        # Step 1: Update data
        if update_data:
            log.info("Step 1: Updating data...")
            try:
                update_all_leagues()
            except Exception as exc:
                log.warning("Data update failed: %s", exc)

        # Step 2: Fit models per league
        log.info("Step 2: Fitting models...")
        all_value_bets = []
        all_predictions = []

        for league_key in LEAGUES:
            log.info("Processing league: %s", league_key)
            try:
                predictor = FootballPredictor(league_key=league_key)
                predictor.fit()

                if not predictor.is_fitted:
                    continue

                self.predictors[league_key] = predictor

                # Step 3: Get upcoming fixtures
                fixtures = fetch_upcoming_fixtures(league_key)
                log.info("Found %d upcoming fixtures for %s", len(fixtures), league_key)

                for fixture in fixtures:
                    if fixture["date"] < target_date:
                        continue  # skip past matches

                    # Build market odds from fixture data
                    odds_list = []
                    if fixture.get("odds_home") and fixture.get("odds_draw") and fixture.get("odds_away"):
                        odds_list.append(MarketOdds(
                            bookmaker="B365",
                            market="1X2",
                            home_odds=fixture["odds_home"],
                            draw_odds=fixture["odds_draw"],
                            away_odds=fixture["odds_away"],
                        ))
                    if fixture.get("odds_over25") and fixture.get("odds_under25"):
                        odds_list.append(MarketOdds(
                            bookmaker="B365",
                            market="over_under",
                            line=2.5,
                            yes_odds=fixture["odds_over25"],
                            no_odds=fixture["odds_under25"],
                        ))

                    # Step 4-5: Predict
                    result = predictor.predict(
                        home=fixture["home_team"],
                        away=fixture["away_team"],
                        date=fixture["date"],
                        market_odds=odds_list,
                    )
                    result["league_name"] = LEAGUES[league_key]["name"]
                    all_predictions.append(result)

                    # Collect value bets
                    for vb in result.get("value_bets", []):
                        vb["match"] = result["match"]
                        vb["date"] = result["date"]
                        vb["league"] = LEAGUES[league_key]["name"]
                        all_value_bets.append(vb)

            except Exception as exc:
                log.error("Error processing %s: %s", league_key, exc, exc_info=True)

        # Step 6: Build parlays
        log.info("Step 6: Building parlays...")
        from analysis.value_detection import ValueBet
        vb_objects = [
            ValueBet(
                match_id=i,
                home_team=v["match"].split(" vs ")[0] if " vs " in v["match"] else "",
                away_team=v["match"].split(" vs ")[1] if " vs " in v["match"] else "",
                league=v.get("league", ""),
                date=v.get("date", ""),
                market=v["market"],
                selection=v["selection"],
                model_prob=v["model_prob"],
                market_prob=v["market_prob"],
                odds=v["odds"],
                ev=v["ev"],
                edge=v["edge"],
                score=v.get("score", 0),
                grade=v.get("grade", "C"),
                stake_pct=v.get("stake_pct", 0.01),
            )
            for i, v in enumerate(all_value_bets)
        ]
        parlays = self.parlay_builder.build(vb_objects)

        # Step 7: Generate report
        log.info("Step 7: Generating report...")
        report = self._generate_report(
            all_predictions, all_value_bets, parlays, target_date, bankroll
        )

        # Save report
        report_path = self._save_report(report, target_date)
        log.info("Report saved to %s", report_path)
        log.info("=" * 60)
        log.info("PIPELINE COMPLETE - %d value bets found", len(all_value_bets))
        log.info("=" * 60)

        return report

    def _generate_report(
        self,
        predictions: list,
        value_bets: list,
        parlays: list,
        target_date: str,
        bankroll: float,
    ) -> dict:
        """Build the daily report structure."""
        # Sort value bets by score descending
        value_bets_sorted = sorted(value_bets, key=lambda x: x.get("score", 0), reverse=True)

        # Top picks
        top_picks = [b for b in value_bets_sorted if b.get("grade") in ("A+", "A")]
        strong_picks = [b for b in value_bets_sorted if b.get("grade") == "B"]

        return {
            "report_date": target_date,
            "generated_at": datetime.now().isoformat(),
            "bankroll": bankroll,
            "summary": {
                "total_fixtures_analysed": len(predictions),
                "total_value_bets": len(value_bets),
                "top_picks": len(top_picks),
                "leagues": list({p.get("league_name", "") for p in predictions}),
            },
            "top_picks": top_picks[:10],
            "all_value_bets": value_bets_sorted,
            "parlays": parlays[:5],
            "predictions": predictions,
        }

    def _save_report(self, report: dict, date_str: str) -> str:
        """Save report as JSON and human-readable text."""
        os.makedirs(REPORTS_DIR, exist_ok=True)

        json_path = os.path.join(REPORTS_DIR, f"report_{date_str}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)

        # Human-readable text report
        txt_path = os.path.join(REPORTS_DIR, f"report_{date_str}.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(format_report(report))

        return txt_path


# ══════════════════════════════════════════════════════════════════════════════
# REPORT FORMATTER
# ══════════════════════════════════════════════════════════════════════════════

def format_report(report: dict) -> str:
    """Format report as readable text."""
    lines = []
    lines.append("=" * 70)
    lines.append(f"  FOOTBALL PREDICTOR - DAILY REPORT")
    lines.append(f"  Date: {report['report_date']}")
    lines.append(f"  Generated: {report['generated_at']}")
    lines.append("=" * 70)

    s = report.get("summary", {})
    lines.append(f"\n📊 SUMMARY")
    lines.append(f"  Fixtures analysed: {s.get('total_fixtures_analysed', 0)}")
    lines.append(f"  Value bets found:  {s.get('total_value_bets', 0)}")
    lines.append(f"  Top picks (A/A+):  {s.get('top_picks', 0)}")
    lines.append(f"  Leagues: {', '.join(s.get('leagues', []))}")

    top = report.get("top_picks", [])
    if top:
        lines.append(f"\n🏆 TOP PICKS")
        lines.append("-" * 70)
        for i, bet in enumerate(top, 1):
            lines.append(
                f"  {i:2d}. [{bet.get('grade','?')}] {bet.get('match','?')}"
            )
            lines.append(
                f"      {bet.get('league','?')} | "
                f"{bet.get('market','?')} → {bet.get('selection','?')} "
                f"@ {bet.get('odds', 0):.2f}"
            )
            lines.append(
                f"      Model: {bet.get('model_prob', 0):.1%} | "
                f"Market: {bet.get('market_prob', 0):.1%} | "
                f"EV: {bet.get('ev', 0):+.2%} | "
                f"Stake: {bet.get('stake_pct', 0):.1%}"
            )
            lines.append(f"      Score: {bet.get('score', 0):.1f}/100")
            lines.append("")

    parlays = report.get("parlays", [])
    if parlays:
        lines.append(f"\n🎯 SUGGESTED PARLAYS")
        lines.append("-" * 70)
        for i, p in enumerate(parlays[:3], 1):
            lines.append(f"  Parlay {i} ({p['n_legs']} legs)")
            for m in p.get("matches", []):
                lines.append(f"    • {m}")
            lines.append(
                f"    Combined odds: {p['combined_odds']:.2f} | "
                f"Prob: {p['combined_prob']:.2%} | "
                f"EV: {p['parlay_ev']:+.2%}"
            )
            lines.append("")

    lines.append("=" * 70)
    lines.append("  ⚠️  For entertainment analysis only. Bet responsibly.")
    lines.append("=" * 70)

    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _model_consistency(base_preds: dict, selection: str) -> float:
    """Measure agreement between models on a specific selection."""
    key = f"prob_{selection}"
    probs = []

    for model_name in ("poisson", "dixon_coles"):
        p = base_preds.get(model_name, {}).get(key, None)
        if p is not None:
            probs.append(float(p))

    mc = base_preds.get("monte_carlo", {}).get(key, None)
    if mc is not None:
        probs.append(float(mc))

    elo = base_preds.get("elo", {}).get(key, None)
    if elo is not None:
        probs.append(float(elo))

    if not probs:
        return 0.5

    std = float(np.std(probs))
    # Consistency = inverse of std, capped at 1.0
    return max(0.0, min(1.0, 1.0 - std * 5))


def single_match_predict(
    home: str,
    away: str,
    league_key: str,
    date: Optional[str] = None,
    home_odds: Optional[float] = None,
    draw_odds: Optional[float] = None,
    away_odds: Optional[float] = None,
    over25_odds: Optional[float] = None,
    under25_odds: Optional[float] = None,
    bankroll: float = 1000.0,
) -> dict:
    """
    Convenience function: predict a single match and print full analysis.
    """
    predictor = FootballPredictor(league_key=league_key)
    predictor.fit()

    if not predictor.is_fitted:
        return {"error": "Could not fit model - not enough data"}

    # Build odds
    odds_list = []
    if home_odds and draw_odds and away_odds:
        odds_list.append(MarketOdds(
            bookmaker="manual",
            market="1X2",
            home_odds=home_odds,
            draw_odds=draw_odds,
            away_odds=away_odds,
        ))
    if over25_odds and under25_odds:
        odds_list.append(MarketOdds(
            bookmaker="manual",
            market="over_under",
            line=2.5,
            yes_odds=over25_odds,
            no_odds=under25_odds,
        ))

    result = predictor.predict(
        home=home, away=away,
        date=date or str(datetime.now().date()),
        market_odds=odds_list,
    )

    # Print pretty output
    print(format_single_match(result, bankroll))
    return result


def format_single_match(result: dict, bankroll: float = 1000.0) -> str:
    """Format a single match prediction for CLI output."""
    lines = []
    lines.append("=" * 65)
    lines.append(f"  {result['home_team'].upper()} vs {result['away_team'].upper()}")
    lines.append(f"  {result.get('league', '')} | {result.get('date', '')}")
    lines.append("=" * 65)

    lines.append("\n📈 PROBABILITIES")
    lines.append(f"  Home win:   {result['prob_home']:.1%}")
    lines.append(f"  Draw:       {result['prob_draw']:.1%}")
    lines.append(f"  Away win:   {result['prob_away']:.1%}")

    lines.append("\n⚽ EXPECTED GOALS")
    lines.append(f"  λ home = {result['lambda_home']:.2f}")
    lines.append(f"  λ away = {result['lambda_away']:.2f}")

    lines.append("\n🎲 MARKETS")
    lines.append(f"  Over 2.5:  {result['prob_over25']:.1%} | Under 2.5: {result['prob_under25']:.1%}")
    lines.append(f"  Over 1.5:  {result['prob_over15']:.1%}")
    lines.append(f"  Over 3.5:  {result['prob_over35']:.1%}")
    lines.append(f"  BTTS Yes:  {result['prob_btts']:.1%} | BTTS No: {result['prob_no_btts']:.1%}")

    lines.append("\n🔢 TOP EXACT SCORES")
    for score, prob in list(result.get("exact_scores", {}).items())[:5]:
        lines.append(f"  {score}: {prob:.2%}")

    ctx = result.get("context", {})
    if ctx:
        lines.append("\n📋 CONTEXT")
        hf = ctx.get("home_form", {})
        af = ctx.get("away_form", {})
        if hf:
            lines.append(f"  {result['home_team']} form: {hf.get('last_results', [])} | xG/game: {hf.get('xg_scored', 0):.2f}")
        if af:
            lines.append(f"  {result['away_team']} form: {af.get('last_results', [])} | xG/game: {af.get('xg_scored', 0):.2f}")
        lines.append(f"  Fatigue: home={ctx.get('home_fatigue', 1):.2f} away={ctx.get('away_fatigue', 1):.2f}")

    vbs = result.get("value_bets", [])
    if vbs:
        lines.append(f"\n💰 VALUE BETS DETECTED ({len(vbs)})")
        lines.append("-" * 65)
        for b in vbs:
            stake_abs = bankroll * b.get("stake_pct", 0.01)
            lines.append(
                f"  [{b['grade']}] {b['market']} → {b['selection']} @ {b['odds']:.2f}"
            )
            lines.append(
                f"       Model: {b['model_prob']:.1%} | Market: {b['market_prob']:.1%} | "
                f"EV: {b['ev']:+.2%}"
            )
            lines.append(
                f"       Stake: {b['stake_pct']:.1%} = £{stake_abs:.0f} | "
                f"Score: {b.get('score', 0):.1f}/100"
            )
    else:
        lines.append("\n  No value bets detected at current odds")

    lines.append("\n" + "=" * 65)
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Football Predictor - Main Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full daily pipeline
  python pipeline.py --predict-today

  # Predict a specific match
  python pipeline.py --match Arsenal Chelsea --league premier_league \\
      --odds 2.10 3.40 3.80 --over25 1.85 2.05

  # Update all data
  python pipeline.py --update-data

  # Backtest Premier League
  python pipeline.py --backtest --league premier_league

  # Initialise database
  python pipeline.py --init-db
        """
    )

    parser.add_argument("--init-db", action="store_true", help="Initialise database")
    parser.add_argument("--update-data", action="store_true", help="Update all league data")
    parser.add_argument("--predict-today", action="store_true", help="Run full daily pipeline")
    parser.add_argument("--date", type=str, help="Target date (YYYY-MM-DD)")
    parser.add_argument("--bankroll", type=float, default=1000.0, help="Bankroll size")
    parser.add_argument(
        "--match", nargs=2, metavar=("HOME", "AWAY"),
        help="Predict specific match: --match Arsenal Chelsea"
    )
    parser.add_argument("--league", type=str, default="premier_league", help="League key")
    parser.add_argument(
        "--odds", nargs=3, type=float, metavar=("HOME", "DRAW", "AWAY"),
        help="Market odds for 1X2: --odds 2.10 3.40 3.80"
    )
    parser.add_argument(
        "--over25", nargs=2, type=float, metavar=("OVER", "UNDER"),
        help="Over/Under 2.5 odds: --over25 1.85 2.05"
    )
    parser.add_argument("--backtest", action="store_true", help="Run backtesting")
    parser.add_argument("--no-update", action="store_true", help="Skip data update in pipeline")

    args = parser.parse_args()

    if args.init_db:
        init_database()
        print("✅ Database initialised")

    elif args.update_data:
        init_database()
        print("📥 Updating data...")
        update_all_leagues()
        print("✅ Data updated")

    elif args.predict_today:
        pipeline = DailyPipeline()
        report = pipeline.run(
            update_data=not args.no_update,
            target_date=args.date,
            bankroll=args.bankroll,
        )
        # Print summary
        print(format_report(report))

    elif args.match:
        init_database()
        home, away = args.match
        home_odds, draw_odds, away_odds = (args.odds or [None, None, None])
        over_odds, under_odds = (args.over25 or [None, None])
        result = single_match_predict(
            home=home,
            away=away,
            league_key=args.league,
            date=args.date,
            home_odds=home_odds,
            draw_odds=draw_odds,
            away_odds=away_odds,
            over25_odds=over_odds,
            under25_odds=under_odds,
            bankroll=args.bankroll,
        )

    elif args.backtest:
        print("Running backtest...")
        predictor = FootballPredictor(league_key=args.league)
        predictor.fit()
        df = load_matches(league_key=args.league)
        bt = Backtester(bankroll=args.bankroll)

        def simple_predictor(row):
            return []  # placeholder

        results = bt.run_historical(df, simple_predictor)
        print(json.dumps(results, indent=2))

    else:
        parser.print_help()
