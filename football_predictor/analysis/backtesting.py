"""
Football Predictor - Backtesting Engine
=========================================
Evaluates model performance on historical seasons.
Metrics: ROI, yield, accuracy, Brier score, log loss, CLV.
"""

import logging
import math
from typing import Optional
import numpy as np

log = logging.getLogger(__name__)

try:
    from sklearn.metrics import brier_score_loss, log_loss
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


class Backtester:
    """
    Walk-forward backtester for football prediction models.
    Simulates betting with a fixed bankroll over historical data.
    """

    def __init__(self, bankroll: float = 1000.0, stake_pct: float = 0.02):
        self.initial_bankroll = bankroll
        self.bankroll = bankroll
        self.stake_pct = stake_pct
        self.bets: list[dict] = []
        self.equity_curve: list[float] = [bankroll]

    def reset(self):
        self.bankroll = self.initial_bankroll
        self.bets = []
        self.equity_curve = [self.initial_bankroll]

    def simulate_bet(
        self,
        model_prob: float,
        market_odds: float,
        actual_outcome: int,  # 1 = won, 0 = lost
        selection: str,
        match_info: str = "",
        stake_override: Optional[float] = None,
    ) -> dict:
        """Simulate placing one bet and update bankroll."""
        stake = stake_override or (self.bankroll * self.stake_pct)
        stake = max(1.0, min(stake, self.bankroll * 0.10))

        profit = stake * (market_odds - 1) if actual_outcome else -stake
        self.bankroll += profit
        self.equity_curve.append(self.bankroll)

        bet_record = {
            "match": match_info,
            "selection": selection,
            "model_prob": round(model_prob, 4),
            "odds": round(market_odds, 2),
            "stake": round(stake, 2),
            "profit": round(profit, 2),
            "outcome": "W" if actual_outcome else "L",
            "bankroll_after": round(self.bankroll, 2),
            "ev": round(model_prob * market_odds - 1, 4),
        }
        self.bets.append(bet_record)
        return bet_record

    def results(self) -> dict:
        """Compute aggregate performance metrics."""
        if not self.bets:
            return {"error": "No bets recorded"}

        total_staked = sum(b["stake"] for b in self.bets)
        total_profit = sum(b["profit"] for b in self.bets)
        wins = sum(1 for b in self.bets if b["outcome"] == "W")
        n = len(self.bets)

        roi = total_profit / self.initial_bankroll if self.initial_bankroll > 0 else 0
        yield_ = total_profit / total_staked if total_staked > 0 else 0
        accuracy = wins / n if n > 0 else 0

        # Max drawdown
        eq = np.array(self.equity_curve)
        rolling_max = np.maximum.accumulate(eq)
        drawdowns = (eq - rolling_max) / rolling_max
        max_drawdown = float(drawdowns.min())

        # Sharpe-like ratio (profit / std of bets)
        profits = np.array([b["profit"] for b in self.bets])
        sharpe = (profits.mean() / profits.std() * math.sqrt(n)
                  if profits.std() > 0 else 0)

        # EV accuracy
        expected_wins = sum(b["ev"] + 1 for b in self.bets) / n  # avg model prob
        actual_win_rate = accuracy

        return {
            "n_bets": n,
            "wins": wins,
            "losses": n - wins,
            "win_rate": round(accuracy, 4),
            "total_staked": round(total_staked, 2),
            "total_profit": round(total_profit, 2),
            "roi": round(roi, 4),
            "yield": round(yield_, 4),
            "max_drawdown": round(max_drawdown, 4),
            "sharpe_ratio": round(sharpe, 3),
            "final_bankroll": round(self.bankroll, 2),
            "avg_odds": round(sum(b["odds"] for b in self.bets) / n, 2),
            "avg_ev": round(sum(b["ev"] for b in self.bets) / n, 4),
            "positive_ev_bets": sum(1 for b in self.bets if b["ev"] > 0),
        }

    def run_historical(
        self,
        matches_df,
        predictor,           # callable: match_row → {model_prob, odds, selection}
        min_ev: float = 0.03,
    ) -> dict:
        """
        Run full backtest over historical matches DataFrame.
        predictor: function that takes a match row and returns betting signals.
        """
        self.reset()
        df = matches_df.sort_values("date")

        for _, row in df.iterrows():
            try:
                signals = predictor(row)
            except Exception as exc:
                log.debug("Predictor error: %s", exc)
                continue

            if not signals:
                continue

            for sig in (signals if isinstance(signals, list) else [signals]):
                if sig.get("ev", 0) < min_ev:
                    continue
                if not sig.get("odds") or sig["odds"] <= 1:
                    continue

                self.simulate_bet(
                    model_prob=sig["model_prob"],
                    market_odds=sig["odds"],
                    actual_outcome=int(sig.get("won", 0)),
                    selection=sig.get("selection", ""),
                    match_info=f"{row.get('home_team')} vs {row.get('away_team')}",
                    stake_override=sig.get("stake"),
                )

        return self.results()

    def per_league_breakdown(self) -> dict:
        """Breakdown performance by league."""
        from collections import defaultdict
        breakdown = defaultdict(list)

        for bet in self.bets:
            league = bet.get("league", "unknown")
            breakdown[league].append(bet)

        result = {}
        for league, bets in breakdown.items():
            total_staked = sum(b["stake"] for b in bets)
            total_profit = sum(b["profit"] for b in bets)
            wins = sum(1 for b in bets if b["outcome"] == "W")
            n = len(bets)
            result[league] = {
                "n_bets": n,
                "win_rate": round(wins / n, 3) if n else 0,
                "yield": round(total_profit / total_staked, 3) if total_staked else 0,
                "roi": round(total_profit / self.initial_bankroll, 3),
            }

        return result


# ─── PROBABILITY METRICS ──────────────────────────────────────────────────────

def compute_model_metrics(
    probs: list[tuple[float, float, float]],  # (p_home, p_draw, p_away) predictions
    results: list[str],                        # H / D / A
) -> dict:
    """Compute calibration and accuracy metrics for a batch of predictions."""
    if not probs or not results:
        return {}

    label_map = {"H": 0, "D": 1, "A": 2}
    y_true = [label_map.get(r, -1) for r in results]
    y_true = [y for y in y_true if y >= 0]

    valid_probs = [p for p, r in zip(probs, results) if r in label_map]
    if not valid_probs:
        return {}

    probs_arr = np.array(valid_probs)
    y_arr = np.array(y_true)

    # Accuracy (predicted = argmax)
    predicted = probs_arr.argmax(axis=1)
    accuracy = float((predicted == y_arr).mean())

    # Brier score (multiclass)
    y_onehot = np.zeros_like(probs_arr)
    for i, label in enumerate(y_arr):
        y_onehot[i, label] = 1
    brier = float(np.mean((probs_arr - y_onehot) ** 2))

    metrics = {
        "n_matches": len(y_arr),
        "accuracy": round(accuracy, 4),
        "brier_score": round(brier, 4),
    }

    if HAS_SKLEARN:
        try:
            ll = float(log_loss(y_arr, probs_arr, labels=[0, 1, 2]))
            metrics["log_loss"] = round(ll, 4)
        except Exception:
            pass

    # Per-class metrics
    for cls_name, cls_id in [("home", 0), ("draw", 1), ("away", 2)]:
        y_binary = (y_arr == cls_id).astype(int)
        p_cls = probs_arr[:, cls_id]
        mean_pred = float(p_cls.mean())
        mean_actual = float(y_binary.mean())
        metrics[f"{cls_name}_pred_freq"] = round(mean_pred, 4)
        metrics[f"{cls_name}_actual_freq"] = round(mean_actual, 4)
        metrics[f"{cls_name}_calibration_error"] = round(mean_actual - mean_pred, 4)

    return metrics
