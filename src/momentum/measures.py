"""Five ways momentum could show up in a match."""
from __future__ import annotations

import numpy as np

from .data import Points

LABELS = {
    "carry_over": "Carry-over from one point to the next (correlation)",
    "after_three": "Extra points won after winning 3 or more in a row (per 100 points)",
    "longest_run": "Longest run of points, average per match",
    "swing": "Size of the slow swings within a match",
    "hold_after_break": "Service games held right after breaking serve (%)",
}


def surprise(p: Points, know_server: bool = True) -> np.ndarray:
    """Player 1's result on each point minus the result expected from their rates in that match.

    With know_server the expectation differs between serving and returning. Without it, it is
    just the share of all points player 1 won.
    """
    cell = p.match * 2 + (p.server if know_server else 0)
    won1 = (p.winner == 0).astype(float)
    rate = np.bincount(cell, won1) / np.maximum(np.bincount(cell), 1)
    return won1 - rate[cell]


def run_length(match: np.ndarray, winner: np.ndarray) -> np.ndarray:
    """Points in a row won by the same player, up to and including each point."""
    n = len(match)
    new_run = np.r_[True, (match[1:] != match[:-1]) | (winner[1:] != winner[:-1])]
    start = np.maximum.accumulate(np.where(new_run, np.arange(n), 0))
    return np.arange(n) - start + 1


def measure(p: Points, know_server: bool = True) -> dict[str, float]:
    x = surprise(p, know_server)
    same_match = p.match[1:] == p.match[:-1]
    first = np.flatnonzero(np.r_[True, ~same_match])
    size = np.diff(np.r_[first, len(p)])
    out = {"carry_over": (x[1:] * x[:-1])[same_match].sum() / (x ** 2).sum()}

    run = run_length(p.match, p.winner)
    hot = np.flatnonzero(same_match & (run[:-1] >= 3)) + 1
    sign = np.where(p.winner[hot - 1] == 0, 1, -1)   # from the side of the player on the run
    out["after_three"] = 100 * (sign * x[hot]).mean()
    out["longest_run"] = np.maximum.reduceat(run, first).mean()

    total = np.cumsum(x)
    total -= np.repeat(total[first] - x[first], size)
    spread = np.maximum.reduceat(total, first) - np.minimum.reduceat(total, first)
    out["swing"] = (spread / np.sqrt(size)).mean()

    new_game = np.r_[True, ~same_match | (p.set_no[1:] != p.set_no[:-1]) | (p.game_no[1:] != p.game_no[:-1])]
    g = np.flatnonzero(new_game)
    end = np.r_[g[1:], len(p)] - 1
    held = p.winner[end] == p.server[g]
    normal = ~p.tiebreak[g].astype(bool)
    follows = (p.match[g][1:] == p.match[g][:-1]) & (p.set_no[g][1:] == p.set_no[g][:-1])
    after_break = follows & normal[1:] & normal[:-1] & ~held[:-1]
    out["hold_after_break"] = 100 * held[1:][after_break].mean()
    return out
