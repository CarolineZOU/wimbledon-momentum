"""Predict each point from what was known before it, scoring on matches left out of training."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PRIOR_RATE = 0.65      # starting guess for points won on serve, typical for men on tour
PRIOR_POINTS = 30      # how many points that guess counts for
STRENGTH = ["server_form", "returner_form"]
MOMENTUM = ["recent", "streak", "last_five", "just_broke", "just_broken"]
SCORE = ["set_lead", "game_lead", "break_point", "set_no", "second_half"]
MODELS = {
    "Overall serve rate only": [],
    "Players' serve and return so far": STRENGTH,
    "The same, plus momentum": STRENGTH + MOMENTUM,
    "Random forest with everything": STRENGTH + MOMENTUM + SCORE,
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """One row per point, seen from the server's side. Nothing here uses the point itself."""
    rows = []
    for match, (_, points) in enumerate(df.groupby("match_id", sort=False)):
        served, serve_won = [0, 0], [0, 0]
        recent, history, last_game = 0.0, [], None
        previous_set = 1
        for r in points.itertuples():
            s, o = r.server - 1, 2 - r.server
            if r.set_no != previous_set:
                last_game, previous_set = None, r.set_no
            rate = [(serve_won[k] + PRIOR_POINTS * PRIOR_RATE) / (served[k] + PRIOR_POINTS) for k in (0, 1)]
            side = 1 if s == 0 else -1
            streak = 0
            for w in reversed(history):
                if w != history[-1]:
                    break
                streak += 1
            if history:
                streak *= 1 if history[-1] == s else -1
            games, sets = (r.p1_games, r.p2_games), (r.p1_sets, r.p2_sets)
            rows.append({
                "match": match, "server_won": int(r.server == r.point_victor),
                "server_form": rate[s], "returner_form": rate[o],
                "recent": side * recent, "streak": streak,
                "last_five": sum(1 if w == s else -1 for w in history[-5:]),
                "just_broke": int(last_game == ("break", s)), "just_broken": int(last_game == ("break", o)),
                "set_lead": sets[s] - sets[o], "game_lead": games[s] - games[o],
                "break_point": int(r.p1_break_pt or r.p2_break_pt), "set_no": r.set_no,
                "second_half": int(sum(games) >= 6),
            })
            w = r.point_victor - 1
            expected1 = rate[0] if s == 0 else 1 - rate[1]
            recent = 0.8 * recent + ((w == 0) - expected1)
            history.append(w)
            served[s] += 1
            serve_won[s] += w == s
            if r.game_victor:
                broke = r.game_victor != r.server and not r.tiebreak
                last_game = ("break", w) if broke else ("hold", w)
    return pd.DataFrame(rows)


def make_model(name: str, seed: int = 0):
    if name.startswith("Random forest"):
        return RandomForestClassifier(n_estimators=400, min_samples_leaf=40, max_features=0.5,
                                      n_jobs=-1, random_state=seed)
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0))


def out_of_match_predictions(features: pd.DataFrame) -> pd.DataFrame:
    y = features.server_won.to_numpy()
    out = features[["match", "server_won"]].copy()
    for name, columns in MODELS.items():
        predicted = np.empty(len(y))
        for train, test in LeaveOneGroupOut().split(features, y, features.match):
            if columns:
                model = make_model(name).fit(features.iloc[train][columns], y[train])
                predicted[test] = model.predict_proba(features.iloc[test][columns])[:, 1]
            else:
                predicted[test] = y[train].mean()
        out[name] = predicted
    return out


def log_loss_per_point(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    return -np.where(y == 1, np.log(p), np.log(1 - p))


def score(predictions: pd.DataFrame, resamples: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Log loss and AUC, with an interval for the change from the strength-only model."""
    y, match = predictions.server_won.to_numpy(), predictions.match.to_numpy()
    reference = "Players' serve and return so far"
    base = log_loss_per_point(y, predictions[reference].to_numpy())
    size = np.bincount(match)
    picks = np.random.default_rng(seed).integers(0, len(size), (resamples, len(size)))
    rows = []
    for name in MODELS:
        p = predictions[name].to_numpy()
        loss = log_loss_per_point(y, p)
        change = np.bincount(match, loss - base)
        boot = change[picks].sum(1) / size[picks].sum(1)   # resample whole matches
        low, high = np.percentile(boot, [2.5, 97.5])
        rows.append({"model": name, "log_loss": loss.mean(),
                     "auc": roc_auc_score(y, p) if np.ptp(p) > 0.05 else np.nan,
                     "change": loss.mean() - base.mean(), "change_low": low, "change_high": high})
    return pd.DataFrame(rows)
