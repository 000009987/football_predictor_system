"""
Football Predictor - Example Demo
===================================
Demonstrates the system with synthetic data (no internet required).
Shows a complete prediction for Arsenal vs Chelsea.

Run with:
    python example_demo.py
"""

import sys
import os
import math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def run_demo():
    """Full demonstration of the prediction pipeline with synthetic data."""
    print("=" * 65)
    print("  FOOTBALL PREDICTOR SYSTEM - LIVE DEMO")
    print("  Demonstrating: Arsenal vs Chelsea, Premier League")
    print("=" * 65)

    # ── 1. Direct model usage (no database needed) ────────────────────────
    from models.statistical import (
        PoissonModel, DixonColesModel, MonteCarloSimulator,
        TeamRatings, EloRatings, BayesianTeamModel
    )
    from models.meta_model import MetaModel
    from analysis.value_detection import (
        ValueBetDetector, BetScorer, KellySizer,
        ParlayBuilder, MarketOdds
    )

    print("\n📊 Step 1: Define team strengths")
    print("-" * 45)

    # Synthetic team ratings (would normally come from fitted model)
    # Arsenal: strong attack, solid defence
    # Chelsea: moderate attack, moderate defence
    lambda_home = 1.72   # Arsenal expected goals (home + form advantage)
    lambda_away = 1.18   # Chelsea expected goals

    print(f"  Arsenal xG (home): {lambda_home}")
    print(f"  Chelsea xG (away): {lambda_away}")

    # ── 2. Poisson model ───────────────────────────────────────────────────
    print("\n📐 Step 2: Poisson model probabilities")
    print("-" * 45)
    poisson = PoissonModel(max_goals=10)
    p_h, p_d, p_a = poisson.probabilities_1x2(lambda_home, lambda_away)
    print(f"  Arsenal win: {p_h:.1%}")
    print(f"  Draw:        {p_d:.1%}")
    print(f"  Chelsea win: {p_a:.1%}")

    p_over25, p_under25 = poisson.prob_over_under(lambda_home, lambda_away, 2.5)
    p_btts_yes, p_btts_no = poisson.prob_btts(lambda_home, lambda_away)
    print(f"  Over 2.5:    {p_over25:.1%}")
    print(f"  BTTS Yes:    {p_btts_yes:.1%}")

    # ── 3. Dixon-Coles correction ──────────────────────────────────────────
    print("\n🔬 Step 3: Dixon-Coles correction (rho = -0.13)")
    print("-" * 45)
    dc = DixonColesModel(rho=-0.13, max_goals=10)
    dc_mat = dc.score_matrix(lambda_home, lambda_away)
    dc_h = float(np.tril(dc_mat, -1).sum())
    dc_d = float(np.trace(dc_mat))
    dc_a = float(np.triu(dc_mat, 1).sum())
    print(f"  Arsenal win: {dc_h:.1%} (Δ from Poisson: {dc_h - p_h:+.2%})")
    print(f"  Draw:        {dc_d:.1%} (Δ from Poisson: {dc_d - p_d:+.2%})")
    print(f"  Chelsea win: {dc_a:.1%} (Δ from Poisson: {dc_a - p_a:+.2%})")
    print(f"  [DC adjusts probabilities for 0-0, 1-0, 0-1, 1-1 scorelines]")

    # ── 4. ELO ratings ────────────────────────────────────────────────────
    print("\n♟️  Step 4: ELO ratings")
    print("-" * 45)
    elo = EloRatings()
    # Synthetic ELO based on current form
    elo.ratings = {
        "Arsenal": 1680, "Chelsea": 1560,
        "Manchester City": 1780, "Liverpool": 1720,
    }
    elo_ph, elo_pd, elo_pa = elo.win_prob_three_way("Arsenal", "Chelsea")
    print(f"  Arsenal ELO: {elo.get('Arsenal'):.0f}")
    print(f"  Chelsea ELO: {elo.get('Chelsea'):.0f}")
    print(f"  ELO Arsenal win prob: {elo_ph:.1%}")
    print(f"  ELO Draw prob:        {elo_pd:.1%}")
    print(f"  ELO Chelsea win prob: {elo_pa:.1%}")

    # ── 5. Bayesian model ─────────────────────────────────────────────────
    print("\n🧮 Step 5: Bayesian team strengths")
    print("-" * 45)
    bayes = BayesianTeamModel()
    # Feed in some synthetic historical results
    synthetic_matches = [
        ("Arsenal", "Chelsea", 2, 0),
        ("Chelsea", "Arsenal", 1, 2),
        ("Arsenal", "Tottenham", 3, 1),
        ("Chelsea", "Liverpool", 0, 2),
        ("Arsenal", "Manchester City", 1, 1),
        ("Chelsea", "Manchester City", 0, 3),
    ]
    for h, a, hg, ag in synthetic_matches:
        bayes.update(h, a, hg, ag)

    ars_str = bayes.get_strength("Arsenal")
    che_str = bayes.get_strength("Chelsea")
    print(f"  Arsenal  - attack: {ars_str['attack']:.3f}, defense: {ars_str['defense']:.3f}")
    print(f"  Chelsea  - attack: {che_str['attack']:.3f}, defense: {che_str['defense']:.3f}")

    lam_h_b, lam_a_b = bayes.get_lambda("Arsenal", "Chelsea", league_avg=2.7)
    print(f"  Bayesian λ_home={lam_h_b:.2f}, λ_away={lam_a_b:.2f}")

    # ── 6. Monte Carlo simulation ──────────────────────────────────────────
    print("\n🎲 Step 6: Monte Carlo simulation (10,000 matches)")
    print("-" * 45)
    mc = MonteCarloSimulator(n_sims=10_000)
    mc_results = mc.simulate(lambda_home, lambda_away)
    print(f"  Arsenal win:  {mc_results['prob_home']:.1%}")
    print(f"  Draw:         {mc_results['prob_draw']:.1%}")
    print(f"  Chelsea win:  {mc_results['prob_away']:.1%}")
    print(f"  Over 2.5:     {mc_results['prob_over25']:.1%}")
    print(f"  BTTS Yes:     {mc_results['prob_btts']:.1%}")
    print("\n  Top exact scores:")
    scores = sorted(mc_results["exact_scores"].items(), key=lambda x: x[1], reverse=True)
    for score, prob in scores[:6]:
        bar = "█" * int(prob * 200)
        print(f"    {score}: {prob:.2%} {bar}")

    # ── 7. Meta-model ensemble ────────────────────────────────────────────
    print("\n🤖 Step 7: Meta-model ensemble (soft voting fallback)")
    print("-" * 45)
    meta = MetaModel()
    all_preds = {
        "poisson": {"prob_home": p_h, "prob_draw": p_d, "prob_away": p_a},
        "poisson_xg": {"prob_home": p_h, "prob_draw": p_d, "prob_away": p_a},
        "dixon_coles": {"prob_home": dc_h, "prob_draw": dc_d, "prob_away": dc_a},
        "monte_carlo": mc_results,
        "elo": {
            "prob_home": elo_ph, "prob_draw": elo_pd, "prob_away": elo_pa,
            "p_home_win": elo_ph, "elo_home": elo.get("Arsenal"),
            "elo_away": elo.get("Chelsea"),
        },
        "lambdas": {"lambda_home": lambda_home, "lambda_away": lambda_away},
        "context": {
            "xg_home_recent": 1.68, "xg_away_recent": 1.12,
            "form_home": 2.2, "form_away": 1.4,
        },
    }
    meta_probs = meta.predict(all_preds)
    print(f"  [ENSEMBLE] Arsenal win: {meta_probs['meta_prob_home']:.1%}")
    print(f"  [ENSEMBLE] Draw:        {meta_probs['meta_prob_draw']:.1%}")
    print(f"  [ENSEMBLE] Chelsea win: {meta_probs['meta_prob_away']:.1%}")

    # ── 8. Value bet detection ────────────────────────────────────────────
    print("\n💰 Step 8: Value bet detection")
    print("-" * 45)
    final_prob_home = meta_probs["meta_prob_home"]
    final_prob_draw = meta_probs["meta_prob_draw"]
    final_prob_away = meta_probs["meta_prob_away"]

    # Market odds (realistic B365 example)
    market_odds_1x2 = MarketOdds(
        bookmaker="B365",
        market="1X2",
        home_odds=2.10,
        draw_odds=3.40,
        away_odds=3.80,
    )
    market_odds_ou = MarketOdds(
        bookmaker="B365",
        market="over_under",
        line=2.5,
        yes_odds=1.85,
        no_odds=2.05,
    )

    model_probs_full = {
        "prob_home": final_prob_home,
        "prob_draw": final_prob_draw,
        "prob_away": final_prob_away,
        "prob_over25": mc_results["prob_over25"],
        "prob_under25": mc_results["prob_under25"],
        "prob_btts": mc_results["prob_btts"],
    }

    detector = ValueBetDetector()
    vbets = detector.detect(
        match_id=1,
        home_team="Arsenal", away_team="Chelsea",
        league="premier_league", date="2024-04-06",
        model_probs=model_probs_full,
        market_odds=[market_odds_1x2, market_odds_ou],
    )

    scorer = BetScorer()
    sizer = KellySizer()
    bankroll = 1000.0

    if vbets:
        for bet in vbets:
            bet.score, bet.grade = scorer.score(
                bet,
                model_consistency=0.82,
                mc_agreement=0.85,
                market_efficiency=0.80,  # Premier League is fairly efficient
            )
            bet.stake_pct = sizer.grade_stake(
                bet.grade,
                sizer.fractional_kelly(bet.model_prob, bet.odds)
            )

        vbets.sort(key=lambda x: x.score, reverse=True)

        print(f"  Market margin (B365 1X2): {market_odds_1x2.margin():.1%}")
        print()
        for bet in vbets:
            stake_abs = bankroll * bet.stake_pct
            print(f"  [{bet.grade}] {bet.market} → {bet.selection} @ {bet.odds:.2f}")
            print(f"       Model: {bet.model_prob:.1%} | Market (no-vig): {bet.market_prob:.1%}")
            print(f"       EV: {bet.ev:+.2%} | Edge: {bet.edge:+.2%}")
            print(f"       Score: {bet.score:.1f}/100 | Stake: {bet.stake_pct:.1%} = £{stake_abs:.0f}")
            print()
    else:
        print("  No value bets detected at these odds")

    # ── 9. Kelly criterion demo ───────────────────────────────────────────
    print("📐 Kelly Criterion demo")
    print("-" * 45)
    kelly = KellySizer(fraction=0.25)
    # Full Kelly for Arsenal at 2.10 with model prob 52%
    full_k = kelly.kelly(0.52, 2.10)
    frac_k = kelly.fractional_kelly(0.52, 2.10)
    print(f"  Full Kelly:      {full_k:.2%} of bankroll")
    print(f"  Quarter Kelly:   {frac_k:.2%} of bankroll")
    print(f"  On £{bankroll:.0f} bankroll: £{frac_k * bankroll:.0f} stake")

    # ── 10. Model comparison table ───────────────────────────────────────
    print("\n📋 Step 9: Model comparison")
    print("-" * 65)
    print(f"  {'Model':<22} {'Home':>8} {'Draw':>8} {'Away':>8}")
    print(f"  {'-'*22} {'-'*8} {'-'*8} {'-'*8}")
    models = [
        ("Poisson Classic", p_h, p_d, p_a),
        ("Dixon-Coles", dc_h, dc_d, dc_a),
        ("ELO", elo_ph, elo_pd, elo_pa),
        ("Monte Carlo", mc_results["prob_home"], mc_results["prob_draw"], mc_results["prob_away"]),
        ("META-ENSEMBLE", final_prob_home, final_prob_draw, final_prob_away),
    ]
    for name, ph, pd_, pa in models:
        bold = "→ " if "META" in name else "  "
        print(f"  {bold}{name:<20} {ph:>7.1%} {pd_:>8.1%} {pa:>8.1%}")

    print("\n" + "=" * 65)
    print("  ✅ Demo complete! Install dependencies and run:")
    print("     python pipeline.py --init-db")
    print("     python pipeline.py --update-data")
    print("     python pipeline.py --predict-today")
    print("=" * 65)


if __name__ == "__main__":
    run_demo()
