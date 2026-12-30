import numpy as np
import pandas as pd
import pytest

from momentum import data
from momentum.data import Points, match_table, score_errors, to_points
from momentum.measures import measure, run_length, surprise
from momentum.predict import build_features
from momentum.simulate import play_all, play_match

MATCHES = pd.DataFrame([{"serve1": 0.68, "serve2": 0.64, "share1": 0.52, "first_server": i % 2,
                         "finished": True, "sets": 5} for i in range(12)])
POINT_SCORE = ["0", "15", "30", "40", "AD"]


def as_csv_rows(seed: int = 0) -> pd.DataFrame:
    """A simulated match laid out like the contest file, so tests don't need the download."""
    set_no, game_no, tiebreak, server, winner = play_match(np.random.default_rng(seed), (0.68, 0.36))
    d = pd.DataFrame({"set_no": set_no, "game_no": game_no, "tiebreak": tiebreak,
                      "server": np.array(server) + 1, "point_victor": np.array(winner) + 1})
    d["match_id"] = "m1"
    last = ~d.duplicated(["set_no", "game_no"], keep="last")
    d["game_victor"] = d.point_victor.where(last, 0)
    for k in (1, 2):
        won = (d.game_victor == k).astype(int)
        d[f"p{k}_games"] = won.groupby(d.set_no).cumsum() - won
        d[f"p{k}_sets"] = 0
        d[f"p{k}_break_pt"] = 0
        points = (d.point_victor == k).astype(int)
        d[f"n{k}"] = points.groupby([d.set_no, d.game_no]).cumsum() - points
    for k, o in ((1, 2), (2, 1)):
        d[f"p{k}_score"] = [POINT_SCORE[min(a, 3) + (a > b and a > 3)] for a, b in zip(d[f"n{k}"], d[f"n{o}"])]
    return d


def test_simulated_match_follows_the_rules():
    rng = np.random.default_rng(3)
    for _ in range(60):
        set_no, game_no, tiebreak, server, winner = map(np.array, play_match(rng, (0.70, 0.31)))
        sets = [0, 0]
        for s in np.unique(set_no):
            games = [0, 0]
            for g in np.unique(game_no[set_no == s]):
                here = (set_no == s) & (game_no == g)
                count = np.bincount(winner[here], minlength=2)
                target = 4 if not tiebreak[here][0] else (10 if s == 5 else 7)
                assert count.max() >= target and abs(count[0] - count[1]) >= 2
                assert tiebreak[here][0] == (games == [6, 6])
                assert tiebreak[here][0] or len(set(server[here])) == 1
                games[count.argmax()] += 1
            assert max(games) in (6, 7)
            sets[int(np.argmax(games))] += 1
        assert max(sets) == 3


def test_simulated_hold_rate_matches_the_formula():
    p, rng = 0.65, np.random.default_rng(0)
    held = []
    for _ in range(250):
        set_no, game_no, tiebreak, server, winner = map(np.array, play_match(rng, (p, 1 - p)))
        ends = np.flatnonzero(np.r_[np.diff(game_no * 100 + set_no) != 0, True] & ~tiebreak)
        held += (server[ends] == winner[ends]).tolist()
    q = 1 - p
    expected = p**4 * (1 + 4 * q + 10 * q**2) + 20 * p**5 * q**3 / (1 - 2 * p * q)
    assert np.mean(held) == pytest.approx(expected, abs=0.015)


def test_run_length_restarts_at_a_new_match():
    match = np.array([0, 0, 0, 0, 1, 1])
    winner = np.array([0, 0, 1, 1, 1, 1])
    assert run_length(match, winner).tolist() == [1, 2, 1, 2, 1, 2]


def test_surprise_averages_to_zero_for_each_server():
    p = play_all(np.random.default_rng(1), MATCHES)
    x, cell = surprise(p), p.match * 2 + p.server
    assert np.allclose(np.bincount(cell, x), 0)


def test_measures_on_a_match_worked_out_by_hand():
    # Player 1 serves and wins to love, is broken, then player 2 holds.
    p = Points(match=np.zeros(12, int), set_no=np.ones(12, int), game_no=np.repeat([1, 2, 3], 4),
               tiebreak=np.zeros(12, bool), server=np.repeat([0, 0, 1], 4), winner=np.repeat([0, 1, 1], 4))
    out = measure(p)
    assert out["longest_run"] == 8
    assert out["hold_after_break"] == 100


def test_planted_momentum_is_picked_up():
    def carry(boost):
        return np.mean([measure(play_all(np.random.default_rng(s), MATCHES, boost=boost))["carry_over"]
                        for s in range(25)])
    assert abs(carry(0.0)) < 0.02
    assert carry(0.05) > 0.06


def test_ignoring_the_serve_creates_false_momentum():
    games = [play_all(np.random.default_rng(s), MATCHES) for s in range(25)]
    assert np.mean([measure(p, know_server=False)["carry_over"] for p in games]) > 0.02
    assert abs(np.mean([measure(p)["carry_over"] for p in games])) < 0.01


def test_features_only_use_earlier_points():
    d = as_csv_rows()
    cut = 60
    changed = d.copy()
    changed.loc[cut:, "point_victor"] = 3 - changed.loc[cut:, "point_victor"]
    before, after = build_features(d), build_features(changed)
    pd.testing.assert_frame_equal(before.loc[:cut].drop(columns="server_won"),
                                  after.loc[:cut].drop(columns="server_won"))
    assert not before.loc[cut + 1:].equals(after.loc[cut + 1:])


def test_score_replay_finds_a_wrong_winner():
    d = as_csv_rows()
    assert score_errors(d) == 0
    d.loc[2, "point_victor"] = 3 - d.loc[2, "point_victor"]
    assert score_errors(d) > 0


@pytest.mark.skipif(not data.RAW.exists(), reason="contest data not downloaded")
def test_contest_file_is_consistent():
    df = data.read()
    assert df.shape[0] == 7284 and df.match_id.nunique() == 31
    assert score_errors(df) == 0
    table = match_table(df)
    assert (~table.finished).sum() == 1   # Lehecka retired after two sets against Medvedev
    assert len(to_points(df)) == table.points.sum()
