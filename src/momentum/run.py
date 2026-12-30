"""Run the whole analysis and write results/: python -m momentum.run"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, predict
from .measures import LABELS, measure, surprise
from .simulate import play_all

RESULTS = Path(__file__).resolve().parents[2] / "results"
BOOSTS = (0.01, 0.02, 0.03, 0.04)


def _batch(job) -> list[dict]:
    seed, count, matches, know_server, boost = job
    rng = np.random.default_rng(seed)
    return [measure(play_all(rng, matches, know_server, boost), know_server) for _ in range(count)]


def simulate(pool, matches: pd.DataFrame, total: int, seed: int, know_server=True, boost=0.0) -> pd.DataFrame:
    chunk = 50
    seeds = np.random.SeedSequence(seed).spawn(total // chunk)
    jobs = [(s, chunk, matches, know_server, boost) for s in seeds]
    return pd.DataFrame([row for part in pool.map(_batch, jobs) for row in part])


def p_value(simulated: np.ndarray, observed: float) -> float:
    n = len(simulated)
    upper, lower = (simulated >= observed).sum() + 1, (simulated <= observed).sum() + 1
    return min(1.0, 2 * min(upper, lower) / (n + 1))


def effect_size(null: pd.Series, planted: dict[float, float], observed: float) -> dict[str, float]:
    """Turn the carry-over correlation into a change in the chance of winning the next point.

    The planted simulations give the correlation that a known boost produces; it is close to a
    straight line, so I read the observed value off that line. The interval is 1.96 simulated
    standard deviations either side.
    """
    boosts = np.array(list(planted))
    slope = (boosts @ (np.array(list(planted.values())) - null.mean())) / (boosts @ boosts)
    estimate, margin = (observed - null.mean()) / slope, 1.96 * null.std() / slope
    return {"estimate": estimate, "low": estimate - margin, "high": estimate + margin}


def final_swing(points: data.Points, matches: pd.DataFrame, total: int = 2000) -> dict[str, float]:
    """How large the swings in the final were, and how often chance gives swings that large."""
    i = len(matches) - 1

    def swing(p: data.Points, match: int) -> float:
        running = np.cumsum(surprise(p)[p.match == match])
        return float(np.ptp(running) / np.sqrt(len(running)))

    observed, rng = swing(points, i), np.random.default_rng(30)
    simulated = np.array([swing(play_all(rng, matches.iloc[[i]]), 0) for _ in range(total)])
    return {"observed": round(observed, 3), "share_of_simulations_as_large": round(float((simulated >= observed).mean()), 3)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulations", type=int, default=4000)
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)

    df = data.read()
    matches, points = data.match_table(df), data.to_points(df)
    print(f"{len(matches)} matches, {len(df)} points, {data.score_errors(df)} scoring errors")

    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool:
        null = {True: simulate(pool, matches, args.simulations, seed=1),
                False: simulate(pool, matches, args.simulations // 2, seed=2, know_server=False)}
        planted = {b: simulate(pool, matches, args.simulations // 4, seed=10 + i, boost=b)
                   for i, b in enumerate(BOOSTS)}

    rows = []
    for know_server, sims in null.items():
        observed = measure(points, know_server)
        for k in LABELS:
            low, high = np.percentile(sims[k], [2.5, 97.5])
            rows.append({"allows_for_serve": know_server, "measure": k, "observed": observed[k],
                         "expected": sims[k].mean(), "low": low, "high": high,
                         "z": (observed[k] - sims[k].mean()) / sims[k].std(),
                         "p_value": p_value(sims[k].to_numpy(), observed[k])})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "momentum_tests.csv", index=False, float_format="%.4f")

    fair = table[table.allows_for_serve].set_index("measure")
    power = pd.DataFrame([{"boost_per_100": round(100 * b),
                           **{k: ((sims[k] < fair.low[k]) | (sims[k] > fair.high[k])).mean() for k in LABELS}}
                          for b, sims in planted.items()])
    power.to_csv(RESULTS / "power.csv", index=False, float_format="%.3f")
    size = effect_size(null[True].carry_over, {b: s.carry_over.mean() for b, s in planted.items()},
                       fair.observed["carry_over"])

    predictions = predict.out_of_match_predictions(predict.build_features(df))
    scores = predict.score(predictions)
    scores.to_csv(RESULTS / "prediction_scores.csv", index=False, float_format="%.4f")
    (RESULTS / "summary.json").write_text(json.dumps({
        "matches": len(matches), "points": len(df), "simulations": args.simulations,
        "server_wins_point": round(float((df.server == df.point_victor).mean()), 4),
        "service_games_held": round(float(held_rate(df)), 4),
        "boost_per_100_points": {k: round(100 * v, 2) for k, v in size.items()},
        "final_swing": final_swing(points, matches),
    }, indent=2) + "\n")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.round(3).to_string(index=False), power.round(2).to_string(index=False), size,
              scores.round(4).to_string(index=False), sep="\n\n")


def held_rate(df: pd.DataFrame) -> float:
    ends = df[(df.game_victor > 0) & ~df.tiebreak]
    return (ends.game_victor == ends.server).mean()


if __name__ == "__main__":
    main()
