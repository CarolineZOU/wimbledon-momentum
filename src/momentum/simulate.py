"""Play out tennis matches in which no point depends on the points before it."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Points


def play_match(rng: np.random.Generator, prob1: tuple[float, float], first_server: int = 0,
               max_sets: int = 5, boost: float = 0.0):
    """Simulate one best-of-five match under 2023 Wimbledon rules.

    prob1[s] is player 1's chance of winning a point when player s serves. With boost > 0 the
    winner of the previous point gets that much added to their chance on the next one, which
    is how I check that the tests can find momentum when it is there.
    """
    set_no, game_no, tiebreak, servers, winners = [], [], [], [], []
    draws = iter(rng.random(1200).tolist())
    server, last, sets = first_server, None, [0, 0]
    current_set = 1
    while max(sets) < 3 and current_set <= max_sets:
        games = [0, 0]
        game = 1
        while not (max(games) >= 6 and abs(games[0] - games[1]) >= 2) and max(games) < 7:
            in_tiebreak = games == [6, 6]
            target = 4 if not in_tiebreak else (10 if current_set == 5 else 7)
            score, played, hitter = [0, 0], 0, server
            while not (max(score) >= target and abs(score[0] - score[1]) >= 2):
                if in_tiebreak:   # one serve, then two each
                    hitter = server if ((played + 1) // 2) % 2 == 0 else 1 - server
                p = prob1[hitter]
                if boost and last is not None:
                    p += boost if last == 0 else -boost
                u = next(draws, None)
                if u is None:
                    draws = iter(rng.random(1200).tolist())
                    u = next(draws)
                w = 0 if u < p else 1
                set_no.append(current_set); game_no.append(game); tiebreak.append(in_tiebreak)
                servers.append(hitter); winners.append(w)
                score[w] += 1
                played += 1
                last = w
            games[0 if score[0] > score[1] else 1] += 1
            server = 1 - server
            game += 1
        sets[0 if games[0] > games[1] else 1] += 1
        current_set += 1
    return set_no, game_no, tiebreak, servers, winners


def play_all(rng: np.random.Generator, matches: pd.DataFrame, know_server: bool = True,
             boost: float = 0.0) -> Points:
    """Replay the whole set of matches once.

    know_server=True keeps each player's own serve and return strength in that match.
    know_server=False gives player 1 the same chance on every point, whoever serves.
    """
    columns = [[] for _ in range(6)]
    for i, m in enumerate(matches.itertuples()):
        prob1 = (m.serve1, 1 - m.serve2) if know_server else (m.share1, m.share1)
        result = play_match(rng, prob1, m.first_server, 5 if m.finished else m.sets, boost)
        columns[0] += [i] * len(result[0])
        for column, values in zip(columns[1:], result):
            column += values
    return Points(*(np.asarray(c) for c in columns))
