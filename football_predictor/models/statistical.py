"""
Football Predictor - Statistical Models
=========================================
Implements:
  1. Poisson model (classic + xG-enhanced)
  2. Dixon-Coles correction for low-scoring outcomes
  3. Dynamic ELO rating system
  4. Bayesian attack/defense parameter updater
  5. Monte Carlo simulation engine
"""

import math
import logging
from typing import Optional
import numpy as np
from scipy import stats, optimize
from scipy.special import factorial

log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# 1. TEAM RATINGS ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class TeamRatings:
    """
    Maintains dynamic attack/defense ratings updated after each match.
    Uses time-decay so older matches have less influence.
    """

    def __init__(self, decay_factor: float = 0.0065, home_advantage: float = 0.25):
        self.decay_factor = decay_factor
        self.home_advantage = home_advantage
        # {team: {"attack": float, "defense": float, "matches": int}}
        self.ratings: dict = {}
        self.league_avg_goals: dict = {}

    def initialise_team(self, team: str, attack: float = 1.0, defense: float = 1.0):
        if team not in self.ratings:
            self.ratings[team] = {
                "attack": attack, "defense": defense, "matches": 0
            }

    def fit(self, matches_df, league: str = "all"):
        """
        Fit attack/defense ratings via MLE on Poisson log-likelihood.
        matches_df must have: home_team, away_team, home_goals, away_goals, date
        """
        import pandas as pd

        df = matches_df.copy().sort_values("date")
        if df.empty:
            return self

        # Compute league average goals
        self.league_avg_goals[league] = df["home_goals"].mean() + df["away_goals"].mean()

        teams = list(set(df["home_team"].tolist() + df["away_team"].tolist()))
        team_idx = {t: i for i, t in enumerate(teams)}

        n = len(teams)
        # Initial params: [attack_0..n, defense_0..n, home_adv]
        x0 = np.ones(2 * n + 1)
        x0[-1] = self.home_advantage

        today = df["date"].max()
        weights = df["date"].apply(
            lambda d: math.exp(-self.decay_factor * (today - d).days)
        ).values

        def neg_log_likelihood(params):
            attacks = params[:n]
            defenses = params[n:2*n]
            home_adv = params[-1]

            ll = 0.0
            for i, (_, row) in enumerate(df.iterrows()):
                hi = team_idx[row["home_team"]]
                ai = team_idx[row["away_team"]]

                lam_h = math.exp(attacks[hi] - defenses[ai] + home_adv)
                lam_a = math.exp(attacks[ai] - defenses[hi])

                # Poisson log-likelihood
                lh = row["home_goals"] * math.log(lam_h + 1e-9) - lam_h
                la = row["away_goals"] * math.log(lam_a + 1e-9) - lam_a
                ll += weights[i] * (lh + la)

            return -ll

        # Constraint: sum of attack ratings = 0 (identifiability)
        constraints = [{"type": "eq", "fun": lambda p: np.sum(p[:n])}]
        bounds = [(-3, 3)] * (2 * n) + [(-0.1, 1.5)]

        result = optimize.minimize(
            neg_log_likelihood, x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 500, "ftol": 1e-8},
        )

        if result.success:
            attacks_opt = result.x[:n]
            defenses_opt = result.x[n:2*n]
            self.home_advantage = result.x[-1]

            for team, idx in team_idx.items():
                self.ratings[team] = {
                    "attack": float(attacks_opt[idx]),
                    "defense": float(defenses_opt[idx]),
                    "matches": int((df["home_team"] == team).sum() +
                                   (df["away_team"] == team).sum()),
                }
            log.info("Fitted ratings for %d teams (league=%s)", n, league)
        else:
            log.warning("Rating optimisation did not converge for %s", league)

        return self

    def get_lambda(self, home: str, away: str) -> tuple[float, float]:
        """
        Estimate expected goals (λ_home, λ_away).
        Returns (lambda_home, lambda_away).
        """
        hr = self.ratings.get(home, {"attack": 0.0, "defense": 0.0})
        ar = self.ratings.get(away, {"attack": 0.0, "defense": 0.0})

        lam_h = math.exp(hr["attack"] - ar["defense"] + self.home_advantage)
        lam_a = math.exp(ar["attack"] - hr["defense"])

        # Clamp to reasonable range
        lam_h = max(0.3, min(5.0, lam_h))
        lam_a = max(0.3, min(5.0, lam_a))

        return lam_h, lam_a


# ══════════════════════════════════════════════════════════════════════════════
# 2. ELO RATING SYSTEM
# ══════════════════════════════════════════════════════════════════════════════

class EloRatings:
    """Football-adapted ELO with home advantage."""

    def __init__(self, k: float = 32, initial: float = 1500,
                 home_bonus: float = 60, weight: float = 400):
        self.k = k
        self.initial = initial
        self.home_bonus = home_bonus
        self.weight = weight
        self.ratings: dict = {}

    def get(self, team: str) -> float:
        return self.ratings.get(team, self.initial)

    def expected(self, home: str, away: str) -> tuple[float, float]:
        """Return (p_home, p_away) - probability home wins (no draw)."""
        r_h = self.get(home) + self.home_bonus
        r_a = self.get(away)
        p_h = 1 / (1 + 10 ** ((r_a - r_h) / self.weight))
        return p_h, 1 - p_h

    def update(self, home: str, away: str,
               home_goals: int, away_goals: int):
        """Update ELO after a match result."""
        p_h, p_a = self.expected(home, away)

        if home_goals > away_goals:
            s_h, s_a = 1.0, 0.0
        elif home_goals < away_goals:
            s_h, s_a = 0.0, 1.0
        else:
            s_h, s_a = 0.5, 0.5

        # Goal difference multiplier
        goal_diff = abs(home_goals - away_goals)
        if goal_diff <= 1:
            mult = 1.0
        elif goal_diff == 2:
            mult = 1.5
        else:
            mult = 1.75 + (goal_diff - 3) * 0.1

        self.ratings[home] = self.get(home) + self.k * mult * (s_h - p_h)
        self.ratings[away] = self.get(away) + self.k * mult * (s_a - p_a)

    def fit(self, matches_df):
        """Replay historical matches to build ELO ratings."""
        df = matches_df.sort_values("date")
        for _, row in df.iterrows():
            self.update(
                row["home_team"], row["away_team"],
                int(row["home_goals"]), int(row["away_goals"])
            )
        return self

    def win_prob_three_way(self, home: str, away: str) -> tuple[float, float, float]:
        """
        Convert ELO head-to-head probability into 1X2 using a draw model.
        Uses Bradley-Terry with draw zone.
        """
        p_h, p_a = self.expected(home, away)
        # Empirical draw probability based on ELO difference
        elo_diff = abs(self.get(home) + self.home_bonus - self.get(away))
        draw_prob = 0.25 * math.exp(-elo_diff / 500)
        draw_prob = max(0.05, min(0.35, draw_prob))

        p_h2 = p_h * (1 - draw_prob)
        p_a2 = p_a * (1 - draw_prob)
        return p_h2, draw_prob, p_a2


# ══════════════════════════════════════════════════════════════════════════════
# 3. BAYESIAN ATTACK / DEFENSE UPDATER
# ══════════════════════════════════════════════════════════════════════════════

class BayesianTeamModel:
    """
    Bayesian hierarchical model for team strengths.
    Uses Gamma conjugate prior for Poisson rate parameters.
    
    For team attack: goals_scored ~ Poisson(attack * opponent_defense * league_avg)
    Prior: attack ~ Gamma(alpha, beta)
    Posterior update after observing k goals: Gamma(alpha + k, beta + exposure)
    """

    def __init__(self, prior_alpha: float = 2.0, prior_beta: float = 2.0,
                 learning_rate: float = 0.15):
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.lr = learning_rate

        # {team: {"atk_alpha": float, "atk_beta": float,
        #         "def_alpha": float, "def_beta": float}}
        self.params: dict = {}

    def _init_team(self, team: str):
        if team not in self.params:
            self.params[team] = {
                "atk_alpha": self.prior_alpha,
                "atk_beta": self.prior_beta,
                "def_alpha": self.prior_alpha,
                "def_beta": self.prior_beta,
            }

    def update(self, home: str, away: str,
               home_goals: int, away_goals: int, weight: float = 1.0):
        """Bayesian update after observing a match."""
        self._init_team(home)
        self._init_team(away)

        # Update home attack (based on home goals scored)
        w = self.lr * weight
        self.params[home]["atk_alpha"] += w * home_goals
        self.params[home]["atk_beta"] += w

        # Update home defense (based on away goals conceded)
        self.params[home]["def_alpha"] += w * away_goals
        self.params[home]["def_beta"] += w

        # Update away attack
        self.params[away]["atk_alpha"] += w * away_goals
        self.params[away]["atk_beta"] += w

        # Update away defense
        self.params[away]["def_alpha"] += w * home_goals
        self.params[away]["def_beta"] += w

    def get_strength(self, team: str) -> dict:
        """Return posterior mean attack/defense strengths."""
        self._init_team(team)
        p = self.params[team]
        return {
            "attack": p["atk_alpha"] / p["atk_beta"],
            "defense": p["def_alpha"] / p["def_beta"],
            "atk_uncertainty": math.sqrt(p["atk_alpha"]) / p["atk_beta"],
            "def_uncertainty": math.sqrt(p["def_alpha"]) / p["def_beta"],
        }

    def get_lambda(self, home: str, away: str,
                   league_avg: float = 2.7,
                   home_advantage: float = 1.2) -> tuple[float, float]:
        """Compute expected goals using Bayesian strength estimates."""
        self._init_team(home)
        self._init_team(away)

        h_str = self.get_strength(home)
        a_str = self.get_strength(away)

        # Expected goals: attack × opponent_defensive_weakness × base_rate
        base = league_avg / 2
        lam_h = h_str["attack"] / a_str["defense"] * base * home_advantage
        lam_a = a_str["attack"] / h_str["defense"] * base

        lam_h = max(0.3, min(5.0, lam_h))
        lam_a = max(0.3, min(5.0, lam_a))
        return lam_h, lam_a

    def fit(self, matches_df, decay_factor: float = 0.0065):
        """Replay historical matches with time-decay weights."""
        import pandas as pd
        df = matches_df.sort_values("date")
        today = df["date"].max()

        for _, row in df.iterrows():
            age_days = (today - row["date"]).days
            weight = math.exp(-decay_factor * age_days)
            self.update(
                row["home_team"], row["away_team"],
                int(row["home_goals"]), int(row["away_goals"]),
                weight=weight,
            )
        return self


# ══════════════════════════════════════════════════════════════════════════════
# 4. POISSON MODELS
# ══════════════════════════════════════════════════════════════════════════════

def poisson_pmf(lam: float, k: int) -> float:
    """P(X = k) for Poisson(lambda)."""
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


class PoissonModel:
    """Classic Poisson match result model."""

    def __init__(self, max_goals: int = 10):
        self.max_goals = max_goals

    def score_matrix(self, lam_h: float, lam_a: float) -> np.ndarray:
        """
        Compute (max_goals+1) x (max_goals+1) probability matrix.
        matrix[i][j] = P(home=i, away=j)
        """
        m = self.max_goals + 1
        mat = np.zeros((m, m))
        for i in range(m):
            for j in range(m):
                mat[i][j] = poisson_pmf(lam_h, i) * poisson_pmf(lam_a, j)
        return mat

    def probabilities_1x2(self, lam_h: float, lam_a: float) -> tuple[float, float, float]:
        mat = self.score_matrix(lam_h, lam_a)
        p_home = float(np.tril(mat, -1).sum())
        p_draw = float(np.trace(mat))
        p_away = float(np.triu(mat, 1).sum())
        return p_home, p_draw, p_away

    def prob_over_under(self, lam_h: float, lam_a: float, line: float = 2.5) -> tuple[float, float]:
        mat = self.score_matrix(lam_h, lam_a)
        m = self.max_goals + 1
        p_over = sum(
            mat[i][j]
            for i in range(m) for j in range(m)
            if i + j > line
        )
        return float(p_over), float(1 - p_over)

    def prob_btts(self, lam_h: float, lam_a: float) -> tuple[float, float]:
        p_h0 = poisson_pmf(lam_h, 0)
        p_a0 = poisson_pmf(lam_a, 0)
        p_btts = (1 - p_h0) * (1 - p_a0)
        return float(p_btts), float(1 - p_btts)


# ══════════════════════════════════════════════════════════════════════════════
# 5. DIXON-COLES MODEL
# ══════════════════════════════════════════════════════════════════════════════

class DixonColesModel(PoissonModel):
    """
    Poisson model with Dixon-Coles correction for low-scoring matches.
    The correction τ (tau) adjusts probabilities for (0,0), (1,0), (0,1), (1,1).
    """

    def __init__(self, rho: float = -0.13, max_goals: int = 10):
        super().__init__(max_goals)
        self.rho = rho

    def tau(self, x: int, y: int, lam_h: float, lam_a: float) -> float:
        """Dixon-Coles correction factor."""
        if x == 0 and y == 0:
            return 1 - lam_h * lam_a * self.rho
        elif x == 1 and y == 0:
            return 1 + lam_a * self.rho
        elif x == 0 and y == 1:
            return 1 + lam_h * self.rho
        elif x == 1 and y == 1:
            return 1 - self.rho
        return 1.0

    def score_matrix(self, lam_h: float, lam_a: float) -> np.ndarray:
        """Corrected score matrix."""
        mat = super().score_matrix(lam_h, lam_a)
        for i in range(min(2, self.max_goals + 1)):
            for j in range(min(2, self.max_goals + 1)):
                mat[i][j] *= self.tau(i, j, lam_h, lam_a)
        # Renormalise
        total = mat.sum()
        if total > 0:
            mat /= total
        return mat

    def fit_rho(self, matches_df) -> float:
        def safe_int(value, default=0):
            try:
                if value is None:
                    return default
                return int(value)
            except:
                return default

        def safe_float(value, default=1.0):
            try:
                if value is None:
                    return default
                return float(value)
            except:
                return default

        def neg_ll(rho):
            self.rho = float(rho[0])
            ll = 0.0

            for _, row in matches_df.iterrows():
                home_goals = safe_int(row.get("home_goals"), 0)
                away_goals = safe_int(row.get("away_goals"), 0)

                home_xg = safe_float(row.get("home_xg"), home_goals or 1)
                away_xg = safe_float(row.get("away_xg"), away_goals or 1)

                home_xg = max(0.1, home_xg)
                away_xg = max(0.1, away_xg)

                p = self.tau(
                    home_goals,
                    away_goals,
                    home_xg,
                    away_xg,
                )

                ll += math.log(max(p, 1e-9))

            return -ll

        result = optimize.minimize(
            neg_ll,
            [-0.13],
            method="Nelder-Mead",
            bounds=[(-0.5, 0.0)]
        )

        if result.success:
            self.rho = float(result.x[0])
            log.info("Dixon-Coles rho fitted: %.4f", self.rho)
        else:
            log.warning("Optimization failed, using default rho: %.4f", self.rho)

        return self.rho


# ══════════════════════════════════════════════════════════════════════════════
# 6. MONTE CARLO SIMULATION
# ══════════════════════════════════════════════════════════════════════════════

class MonteCarloSimulator:
    """Simulate n_sims virtual matches to estimate result probabilities."""

    def __init__(self, n_sims: int = 10_000, max_goals: int = 10):
        self.n_sims = n_sims
        self.max_goals = max_goals

    def simulate(self, lam_h: float, lam_a: float,
                 use_dc_correction: bool = True,
                 rho: float = -0.13) -> dict:
        """
        Run Monte Carlo simulation and return probability dict.
        """
        rng = np.random.default_rng()
        home_goals = rng.poisson(lam_h, self.n_sims)
        away_goals = rng.poisson(lam_a, self.n_sims)

        # Clip to max
        home_goals = np.clip(home_goals, 0, self.max_goals)
        away_goals = np.clip(away_goals, 0, self.max_goals)

        # 1X2
        p_home = float((home_goals > away_goals).mean())
        p_draw = float((home_goals == away_goals).mean())
        p_away = float((home_goals < away_goals).mean())

        # Over/Under
        total = home_goals + away_goals
        p_over05 = float((total > 0.5).mean())
        p_over15 = float((total > 1.5).mean())
        p_over25 = float((total > 2.5).mean())
        p_over35 = float((total > 3.5).mean())

        # BTTS
        p_btts = float(((home_goals > 0) & (away_goals > 0)).mean())

        # Exact scores (most common)
        from collections import Counter
        score_counts = Counter(zip(home_goals.tolist(), away_goals.tolist()))
        total_sims = self.n_sims
        exact_scores = {
            f"{h}-{a}": count / total_sims
            for (h, a), count in score_counts.most_common(20)
        }

        # Expected goals from simulation
        avg_home = float(home_goals.mean())
        avg_away = float(away_goals.mean())

        return {
            "prob_home": p_home,
            "prob_draw": p_draw,
            "prob_away": p_away,
            "prob_over05": p_over05,
            "prob_over15": p_over15,
            "prob_over25": p_over25,
            "prob_over35": p_over35,
            "prob_btts": p_btts,
            "prob_under25": 1 - p_over25,
            "exact_scores": exact_scores,
            "avg_home_goals": avg_home,
            "avg_away_goals": avg_away,
            "n_sims": self.n_sims,
        }


# ══════════════════════════════════════════════════════════════════════════════
# 7. SHOT QUALITY MODEL
# ══════════════════════════════════════════════════════════════════════════════

class ShotQualityModel:
    """
    Estimates goal probability per shot based on shot characteristics.
    Uses logistic regression trained on shot-level data.
    Integrates with Understat shot data format.
    """

    def __init__(self):
        self.model = None
        self.is_fitted = False

    def _features(self, shots_df):
        """Extract features from shot DataFrame."""
        import pandas as pd
        df = shots_df.copy()

        # Distance from goal (metres), angle (degrees)
        features = []
        for _, row in df.iterrows():
            dist = float(row.get("distance", 15))
            angle = float(row.get("angle", 0.3))  # radians if from Understat
            is_header = 1 if str(row.get("shot_type", "")).lower() == "head" else 0
            is_counter = 1 if str(row.get("situation", "")).lower() == "counter" else 0
            is_set_piece = 1 if str(row.get("situation", "")).lower() in [
                "freekick", "corner", "penalty"] else 0

            features.append([
                dist, angle,
                dist ** 2,
                math.cos(angle) if angle else 0,
                is_header, is_counter, is_set_piece,
            ])
        return np.array(features)

    def fit(self, shots_df):
        """Train logistic regression on shot data."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        if shots_df.empty or "is_goal" not in shots_df.columns:
            log.warning("Cannot fit shot quality model: missing data")
            return self

        X = self._features(shots_df)
        y = shots_df["is_goal"].astype(int).values

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        self.model = LogisticRegression(max_iter=500, C=1.0)
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        log.info("Shot quality model fitted on %d shots", len(shots_df))
        return self

    def predict_xg(self, shots_df) -> float:
        """Predict total xG for a set of shots."""
        if not self.is_fitted or shots_df.empty:
            # Fallback: use shot count * average conversion rate
            return len(shots_df) * 0.1

        X = self._features(shots_df)
        X_scaled = self.scaler.transform(X)
        probs = self.model.predict_proba(X_scaled)[:, 1]
        return float(probs.sum())

    def team_shot_quality(self, shots_df, team: str) -> dict:
        """Aggregate shot quality metrics for a team."""
        team_shots = shots_df[shots_df["team"] == team] if "team" in shots_df.columns else shots_df

        if team_shots.empty:
            return {"xg_total": 0.0, "xg_per_shot": 0.0, "n_shots": 0}

        xg = self.predict_xg(team_shots)
        n = len(team_shots)
        return {
            "xg_total": round(xg, 3),
            "xg_per_shot": round(xg / max(n, 1), 4),
            "n_shots": n,
            "high_quality_shots": int(sum(
                1 for _, r in team_shots.iterrows()
                if float(r.get("distance", 20)) < 12 and
                float(r.get("angle", 0)) > 0.3
            )),
        }


# ══════════════════════════════════════════════════════════════════════════════
# 8. LAMBDA ESTIMATOR (combines all models)
# ══════════════════════════════════════════════════════════════════════════════

def estimate_lambdas(
    home: str,
    away: str,
    ratings: TeamRatings,
    bayesian: BayesianTeamModel,
    elo: EloRatings,
    recent_home_xg: Optional[float] = None,
    recent_away_xg: Optional[float] = None,
    league_avg: float = 2.7,
    home_advantage: float = 1.2,
    context_home: float = 1.0,
    context_away: float = 1.0,
) -> dict:
    """
    Estimate lambda (expected goals) combining multiple model signals.
    
    context_home/away: multiplier for contextual factors (injuries, fatigue)
      Values < 1 reduce expected goals (missing key players)
      Values > 1 increase expected goals (opponent fatigue, etc.)
    """
    # MLE ratings
    lam_h_mle, lam_a_mle = ratings.get_lambda(home, away)

    # Bayesian ratings
    lam_h_bayes, lam_a_bayes = bayesian.get_lambda(
        home, away, league_avg=league_avg, home_advantage=home_advantage
    )

    # ELO-based (convert to expected goals via league avg)
    p_h_elo, _, p_a_elo = elo.win_prob_three_way(home, away)
    # Rough conversion: stronger team scores ~league_avg * advantage
    lam_h_elo = league_avg * 0.5 * (1 + p_h_elo - (1 - p_h_elo))
    lam_a_elo = league_avg * 0.5 * (1 + p_a_elo - (1 - p_a_elo))
    lam_h_elo = max(0.3, min(5.0, lam_h_elo))
    lam_a_elo = max(0.3, min(5.0, lam_a_elo))

    # xG-based (recent form)
    lam_h_xg = recent_home_xg if recent_home_xg and recent_home_xg > 0 else lam_h_mle
    lam_a_xg = recent_away_xg if recent_away_xg and recent_away_xg > 0 else lam_a_mle

    # Ensemble average (weighted)
    weights = {"mle": 0.35, "bayes": 0.30, "elo": 0.15, "xg": 0.20}

    lam_h = (
        weights["mle"] * lam_h_mle +
        weights["bayes"] * lam_h_bayes +
        weights["elo"] * lam_h_elo +
        weights["xg"] * lam_h_xg
    )
    lam_a = (
        weights["mle"] * lam_a_mle +
        weights["bayes"] * lam_a_bayes +
        weights["elo"] * lam_a_elo +
        weights["xg"] * lam_a_xg
    )

    # Apply contextual adjustments
    lam_h *= context_home
    lam_a *= context_away

    # Final clamp
    lam_h = max(0.3, min(5.0, lam_h))
    lam_a = max(0.3, min(5.0, lam_a))

    return {
        "lambda_home": round(lam_h, 4),
        "lambda_away": round(lam_a, 4),
        "components": {
            "mle": (round(lam_h_mle, 4), round(lam_a_mle, 4)),
            "bayes": (round(lam_h_bayes, 4), round(lam_a_bayes, 4)),
            "elo": (round(lam_h_elo, 4), round(lam_a_elo, 4)),
            "xg": (round(lam_h_xg, 4), round(lam_a_xg, 4)),
        }
    }
