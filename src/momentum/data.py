"""Load the point-by-point file and check it against the rules of tennis."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw" / "Wimbledon_featured_matches.csv"
SCORE = {"0": 0, "15": 1, "30": 2, "40": 3, "AD": 4}


@dataclass
class Points:
    """One row per point, matches stacked one after another.

    match, set_no and game_no are integers, server and winner are 0 (player 1) or 1 (player 2).
    """
    match: np.ndarray
    set_no: np.ndarray
    game_no: np.ndarray
    tiebreak: np.ndarray
    server: np.ndarray
    winner: np.ndarray

    def __len__(self) -> int:
        return len(self.match)


def read(path: Path = RAW) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} is missing. Run: python -m momentum.download")
    df = pd.read_csv(path, dtype={"p1_score": str, "p2_score": str})
    df["tiebreak"] = (df.p1_games == 6) & (df.p2_games == 6)
    return df


def score_errors(df: pd.DataFrame) -> int:
    """Replay every normal game from its point winners and count rows where the score disagrees."""
    errors = 0
    for _, game in df[~df.tiebreak].groupby(["match_id", "set_no", "game_no"]):
        a = b = 0
        for row in game.itertuples():
            if max(a, b) < 4:
                expected = (a, b)
            elif a == b:
                expected = (3, 3)
            else:
                expected = (4, 3) if a > b else (3, 4)
            errors += (SCORE.get(row.p1_score), SCORE.get(row.p2_score)) != expected
            a, b = a + (row.point_victor == 1), b + (row.point_victor == 2)
        errors += row.game_victor != row.point_victor
    return errors


def to_points(df: pd.DataFrame) -> Points:
    return Points(match=pd.factorize(df.match_id)[0], set_no=df.set_no.to_numpy(),
                  game_no=df.game_no.to_numpy(), tiebreak=df.tiebreak.to_numpy(),
                  server=df.server.to_numpy() - 1, winner=df.point_victor.to_numpy() - 1)


def match_table(df: pd.DataFrame) -> pd.DataFrame:
    """What the simulator needs for each match: names, first server, serve win rates, sets played."""
    rows = []
    for match_id, m in df.groupby("match_id", sort=False):
        won = m.server == m.point_victor
        sets = m.loc[m.set_victor > 0, "set_victor"].value_counts()
        rows.append({"match_id": match_id, "player1": m.player1.iloc[0], "player2": m.player2.iloc[0],
                     "points": len(m), "first_server": m.server.iloc[0] - 1,
                     "serve1": won[m.server == 1].mean(), "serve2": won[m.server == 2].mean(),
                     "share1": (m.point_victor == 1).mean(),
                     "finished": bool(sets.max() == 3), "sets": int(m.set_no.max())})
    return pd.DataFrame(rows)
