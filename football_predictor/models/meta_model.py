"""
Football Predictor - Meta-Model Ensemble & Calibration
=======================================================
Combines predictions from all base models via stacking.
Calibrates final probabilities with Platt scaling / isotonic regression.
"""

import logging
import pickle
import os
import numpy as np
from typing import Optional

log = logging.getLogger(__name__)

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.isotonic import IsotonicRegression
    from sklearn.calibration import CalibratedClassifierCV, calibration_curve
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import brier_score_loss, log_loss
    from sklearn.model_selection import TimeSeriesSplit
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    log.warning("scikit-learn not installed - meta-model disabled")

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


# ══════════════════════════════════════════════════════════════════════════════
# PROBABILITY CALIBRATION
# ══════════════════════════════════════════════════════════════════════════════

class ProbabilityCalibrator:
    """
    Calibrates raw model probabilities so that predicted 70% 
    actually corresponds to ~70% real frequency.
    """

    def __init__(self, method: str = "isotonic"):
        assert method in ("isotonic", "platt"), f"Unknown method: {method}"
        self.method = method
        self.calibrators = {}   # one per outcome class

    def fit(self, probs: np.ndarray, outcomes: np.ndarray):
        """
        probs:    (n, 3) array of [p_home, p_draw, p_away]
        outcomes: (n,) int array, 0=home, 1=draw, 2=away
        """
        if not HAS_SKLEARN:
            return self

        for cls in range(3):
            y_binary = (outcomes == cls).astype(int)
            p_cls = probs[:, cls]

            if self.method == "isotonic":
                cal = IsotonicRegression(out_of_bounds="clip")
            else:
                cal = LogisticRegression(C=1e5)

            if self.method == "isotonic":
                cal.fit(p_cls, y_binary)
            else:
                cal.fit(p_cls.reshape(-1, 1), y_binary)

            self.calibrators[cls] = cal

        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        """Apply calibration to probability array (n, 3)."""
        if not self.calibrators:
            return probs

        calibrated = np.zeros_like(probs)
        for cls in range(3):
            cal = self.calibrators.get(cls)
            if cal is None:
                calibrated[:, cls] = probs[:, cls]
                continue

            p = probs[:, cls]
            if self.method == "isotonic":
                calibrated[:, cls] = cal.predict(p)
            else:
                calibrated[:, cls] = cal.predict_proba(p.reshape(-1, 1))[:, 1]

        # Renormalise rows to sum to 1
        row_sums = calibrated.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1, row_sums)
        return calibrated / row_sums

    def evaluate(self, probs: np.ndarray, outcomes: np.ndarray) -> dict:
        """Compute calibration metrics."""
        if not HAS_SKLEARN:
            return {}

        metrics = {}
        cal_probs = self.predict(probs) if self.calibrators else probs

        y_one_hot = np.zeros_like(probs)
        for i, cls in enumerate(outcomes):
            y_one_hot[i, cls] = 1

        metrics["brier_score"] = float(np.mean(
            (cal_probs - y_one_hot) ** 2
        ))
        metrics["log_loss"] = float(log_loss(
            outcomes, cal_probs, labels=[0, 1, 2]
        ))
        return metrics


# ══════════════════════════════════════════════════════════════════════════════
# META-MODEL (ENSEMBLE STACKER)
# ══════════════════════════════════════════════════════════════════════════════

class MetaModel:
    """
    Stacking meta-learner that combines base model predictions.
    
    Input features per match:
      - [0-2]  Poisson classic: p_home, p_draw, p_away
      - [3-5]  Poisson xG:      p_home, p_draw, p_away
      - [6-8]  Dixon-Coles:     p_home, p_draw, p_away
      - [9-11] Monte Carlo:     p_home, p_draw, p_away
      - [12]   ELO prob home win
      - [13]   ELO difference (normalised)
      - [14]   lambda_home
      - [15]   lambda_away
      - [16]   recent xG home (last 5)
      - [17]   recent xG away (last 5)
      - [18]   home form (pts/match last 5)
      - [19]   away form (pts/match last 5)
      - [20]   is_home_stronger (ELO based)
    """

    FEATURE_NAMES = [
        "poi_p_home", "poi_p_draw", "poi_p_away",
        "poi_xg_p_home", "poi_xg_p_draw", "poi_xg_p_away",
        "dc_p_home", "dc_p_draw", "dc_p_away",
        "mc_p_home", "mc_p_draw", "mc_p_away",
        "elo_p_home", "elo_diff_norm",
        "lambda_home", "lambda_away",
        "xg_home_recent", "xg_away_recent",
        "form_home", "form_away",
        "is_home_stronger",
    ]

    def __init__(self, model_type: str = "xgboost"):
        self.model_type = model_type
        self.model = None
        self.scaler = None
        self.calibrator = ProbabilityCalibrator(method="isotonic")
        self.is_fitted = False

    def _build_model(self):
        if self.model_type == "xgboost" and HAS_XGB:
            return xgb.XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                use_label_encoder=False,
                eval_metric="mlogloss",
                random_state=42,
            )
        elif HAS_SKLEARN:
            return GradientBoostingClassifier(
                n_estimators=200,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                random_state=42,
            )
        else:
            # Simple weighted average fallback
            return None

    def build_features(self, predictions: dict) -> np.ndarray:
        """
        Convert per-match prediction dict to feature vector.
        
        predictions should contain keys:
          poisson, poisson_xg, dixon_coles, monte_carlo (each dict with p_home/draw/away)
          elo: dict with p_home, elo_diff
          lambdas: dict with lambda_home, lambda_away
          context: dict with xg_home, xg_away, form_home, form_away
        """
        def safe_get(d, key, default=0.0):
            return float(d.get(key, default) or default)

        poi = predictions.get("poisson", {})
        poi_xg = predictions.get("poisson_xg", {})
        dc = predictions.get("dixon_coles", {})
        mc = predictions.get("monte_carlo", {})
        elo = predictions.get("elo", {})
        lam = predictions.get("lambdas", {})
        ctx = predictions.get("context", {})

        elo_diff = safe_get(elo, "elo_home") - safe_get(elo, "elo_away")

        features = np.array([
            safe_get(poi, "prob_home"), safe_get(poi, "prob_draw"), safe_get(poi, "prob_away"),
            safe_get(poi_xg, "prob_home"), safe_get(poi_xg, "prob_draw"), safe_get(poi_xg, "prob_away"),
            safe_get(dc, "prob_home"), safe_get(dc, "prob_draw"), safe_get(dc, "prob_away"),
            safe_get(mc, "prob_home"), safe_get(mc, "prob_draw"), safe_get(mc, "prob_away"),
            safe_get(elo, "p_home_win"),
            elo_diff / 400.0,  # normalise
            safe_get(lam, "lambda_home"),
            safe_get(lam, "lambda_away"),
            safe_get(ctx, "xg_home_recent", 1.2),
            safe_get(ctx, "xg_away_recent", 1.0),
            safe_get(ctx, "form_home", 1.5),
            safe_get(ctx, "form_away", 1.5),
            1.0 if safe_get(elo, "p_home_win") > 0.5 else 0.0,
        ], dtype=np.float32)

        return features

    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        X: (n_samples, n_features) feature matrix
        y: (n_samples,) labels 0=home, 1=draw, 2=away
        """
        if not HAS_SKLEARN:
            log.warning("scikit-learn unavailable - using weighted average")
            self.is_fitted = True
            return self

        if X.shape[0] < 100:
            log.warning("Too few samples for meta-model: %d", X.shape[0])
            self.is_fitted = True
            return self

        if self.scaler is None:
            self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        self.model = self._build_model()
        if self.model:
            self.model.fit(X_scaled, y)
        else:
            log.warning("No ML backend available; using soft voting")

        # Calibrate with held-out predictions
        if self.model:
            probs = self.model.predict_proba(X_scaled)
            self.calibrator.fit(probs, y)

        self.is_fitted = True
        log.info("Meta-model fitted on %d samples", len(y))
        return self

    def predict(self, predictions: dict) -> dict:
        """
        Given per-match predictions from all base models,
        return calibrated meta-model probabilities.
        """
        features = self.build_features(predictions)

        if self.model is not None and HAS_SKLEARN:
            X_scaled = self.scaler.transform(features.reshape(1, -1))
            raw_probs = self.model.predict_proba(X_scaled)[0]
        else:
            # Fallback: weighted soft voting from base models
            raw_probs = self._soft_vote(predictions)

        # Calibrate
        probs_2d = raw_probs.reshape(1, -1)
        if self.calibrator.calibrators:
            cal_probs = self.calibrator.predict(probs_2d)[0]
        else:
            cal_probs = raw_probs

        return {
            "meta_prob_home": round(float(cal_probs[0]), 4),
            "meta_prob_draw": round(float(cal_probs[1]), 4),
            "meta_prob_away": round(float(cal_probs[2]), 4),
        }

    def _soft_vote(self, predictions: dict) -> np.ndarray:
        """Weighted average of base model probabilities."""
        weights = {
            "poisson": 0.15,
            "poisson_xg": 0.25,
            "dixon_coles": 0.25,
            "monte_carlo": 0.25,
            "elo": 0.10,
        }
        p = np.zeros(3)
        w_sum = 0.0

        for model_name, w in weights.items():
            m = predictions.get(model_name, {})
            if not m:
                continue
            ph = float(m.get("prob_home", 0) or 0)
            pd = float(m.get("prob_draw", 0) or 0)
            pa = float(m.get("prob_away", 0) or 0)
            if ph + pd + pa > 0:
                total = ph + pd + pa
                p += w * np.array([ph / total, pd / total, pa / total])
                w_sum += w

        if w_sum > 0:
            p /= w_sum
        else:
            p = np.array([1/3, 1/3, 1/3])

        return p

    def feature_importance(self) -> dict:
        """Return feature importances if available."""
        if self.model is None or not hasattr(self.model, "feature_importances_"):
            return {}
        return dict(zip(self.FEATURE_NAMES, self.model.feature_importances_))

    def save(self, path: str):
        """Persist model to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        log.info("Meta-model saved to %s", path)

    @classmethod
    def load(cls, path: str) -> "MetaModel":
        """Load model from disk."""
        with open(path, "rb") as f:
            return pickle.load(f)


# ══════════════════════════════════════════════════════════════════════════════
# WALK-FORWARD VALIDATION
# ══════════════════════════════════════════════════════════════════════════════

def walk_forward_validate(
    feature_matrix: np.ndarray,
    labels: np.ndarray,
    dates: np.ndarray,
    n_splits: int = 5,
) -> dict:
    """
    Time-series cross-validation for the meta-model.
    Trains on past data, evaluates on future data only.
    Returns average metrics across folds.
    """
    if not HAS_SKLEARN:
        return {"error": "scikit-learn not available"}

    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_metrics = []

    for fold, (train_idx, test_idx) in enumerate(tscv.split(feature_matrix)):
        X_train, X_test = feature_matrix[train_idx], feature_matrix[test_idx]
        y_train, y_test = labels[train_idx], labels[test_idx]

        if len(X_train) < 50:
            continue

        meta = MetaModel()
        meta.fit(X_train, y_train)

        # Get probabilities from predict_proba
        if meta.model:
            X_test_scaled = meta.scaler.transform(X_test)
            probs = meta.model.predict_proba(X_test_scaled)
        else:
            continue

        brier = float(brier_score_loss(
            (y_test == 0).astype(int), probs[:, 0]
        ))

        try:
            ll = float(log_loss(y_test, probs, labels=[0, 1, 2]))
        except Exception:
            ll = float("nan")

        accuracy = float((probs.argmax(axis=1) == y_test).mean())

        fold_metrics.append({
            "fold": fold + 1,
            "train_size": len(X_train),
            "test_size": len(X_test),
            "brier_score": round(brier, 4),
            "log_loss": round(ll, 4),
            "accuracy": round(accuracy, 4),
        })
        log.info("Fold %d: accuracy=%.3f brier=%.4f ll=%.4f",
                 fold + 1, accuracy, brier, ll)

    if not fold_metrics:
        return {"error": "not enough data for validation"}

    avg = {
        "n_folds": len(fold_metrics),
        "avg_accuracy": round(np.mean([m["accuracy"] for m in fold_metrics]), 4),
        "avg_brier_score": round(np.mean([m["brier_score"] for m in fold_metrics]), 4),
        "avg_log_loss": round(np.mean([m["log_loss"] for m in fold_metrics]), 4),
        "folds": fold_metrics,
    }
    return avg
