# Momentum in tennis: Wimbledon 2023

Does winning a point make a tennis player more likely to win the next one? I tested this on
31 men's singles matches from Wimbledon 2023 (7,284 points, third round to the final).

The project started as my team's entry for the 2024 Mathematical Contest in Modeling
(Problem C, Honorable Mention). That paper is in
[Thesis/mcm-2024-wimbledon-momentum](https://github.com/CarolineZOU/Thesis/tree/main/mcm-2024-wimbledon-momentum).
It concluded that momentum is not random, using simulated matches in which a player's chance
of winning a point was fixed. In tennis that chance depends heavily on who is serving: the
server won 67% of the points in this data. So I started again in Python with simulations
that take the serve into account, and I came to a different answer.

## Results

**Once the serve is accounted for, I find no clear evidence of momentum.** Right after
winning a point, a player won about 0.9 more points per 100 than their usual rate, with a 95%
interval of −0.2 to 2.1.

I compared five measures with 4,000 simulated versions of the same matches, in which
no point affects the next:

| Measure | In the matches | By chance (95% range) | p |
|---|---:|---:|---:|
| Carry-over from one point to the next (correlation) | 0.013 | −0.006 (−0.030 to 0.016) | 0.11 |
| Extra points per 100 after winning 3 or more in a row | 1.2 | −0.4 (−2.5 to 1.6) | 0.11 |
| Longest run of points, average per match | 7.9 | 8.0 (7.3 to 8.7) | 0.86 |
| Size of slow swings within a match | 0.56 | 0.55 (0.51 to 0.59) | 0.46 |
| Service games held right after a break | 86% | 86% (79% to 92%) | 0.90 |

![Five measures compared with chance, with and without the serve](figures/tests_against_chance.png)

If I ignore the serve, the first and last measures look like very strong momentum. They
aren't: the same player serves for a whole game, and servers win most points, so points won
in a row are expected.

**Could the test have missed it?** I added momentum of a known size to the simulations and
checked how often the first measure picked it up:

| Added to the chance of winning the next point | Detected |
|---|---:|
| 1 point per 100 | 43% |
| 2 points per 100 | 94% |
| 3 points per 100 | over 99% |

An effect of 2 per 100 or more would very likely have shown up. A smaller one could be there,
and 31 matches are too few to tell.

**Does momentum help predict the next point?** I trained on 30 matches, tested on the one left
out, and repeated this for every match. Lower log loss is better.

| Model | Log loss | Change (95% interval) |
|---|---:|---:|
| Overall serve rate only | 0.6324 | +0.0027 (0.0009 to 0.0048) |
| Both players' serve results so far in the match | 0.6296 | baseline |
| The same, plus momentum | 0.6299 | +0.0003 (−0.0001 to 0.0006) |
| Random forest with all of the above and the score | 0.6328 | +0.0032 (0.0015 to 0.0051) |

How well each player has served so far helps a little. Adding recent points, streaks and
breaks doesn't. Single points are hard to predict in any case: the best AUC is 0.54.

## The final

![Running total of points Alcaraz won beyond expectation in the 2023 final](figures/final_flow.png)

The final does look like a match with momentum: Djokovic takes the first set, then Alcaraz
climbs through the third. But when I simulated the final 2,000 times with every point
independent, about one in six versions had swings at least this large.

## Data

The point-by-point file comes from [COMAP](https://www.contest.comap.com/undergraduate/contests/mcm/contests/2024/problems/),
which runs the contest. I don't include it here; `momentum.download` gets it from their site.

I replayed every game from the point winners, and all the scores match. Two things to know:

- In match 1402, the running totals of points won are not updated on 21 rows. I count points
  from the winner column instead.
- Match 1403 stopped after two sets when Lehecka retired, so its simulations stop there too.

## Method

- **Simulation:** each player keeps their own share of points won on serve in that match, and
  every point is drawn independently. Matches follow the 2023 rules, including the 10-point
  tiebreak at 6–6 in the fifth set.
- **Expected result:** each point is compared with the server's rate in that match. The rate
  comes from the same points, which pushes the chance values slightly below zero. The
  simulated matches are measured the same way, so the comparison is fair.
- **Prediction:** the inputs only use points already played. Whether the first serve went in
  is left out, because it isn't known before the point starts.
- **Intervals:** for the models, 5,000 bootstrap samples of whole matches.

The simulations assume a player's level stays the same through a match. If it drifts because
of fatigue or injury, these tests can't separate that from momentum.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python -m momentum.download   # contest data, about 1.2 MB
pytest                        # 10 tests
python -m momentum.run        # writes results/, under a minute on a 10-core laptop
python -m momentum.figures    # writes figures/
```

## Files

```
src/momentum/  download.py, data.py, simulate.py, measures.py, predict.py, run.py, figures.py
tests/         test_momentum.py (nine of the ten tests run without the download)
results/       test results, detection rates, model scores
figures/       the two charts above
```

I used AI coding tools for much of the rewrite.

## What I'd try next

- Use several years and all four Grand Slams, to narrow the interval around 0.9 per 100.
- Let a player's level change slowly during a match, and test for momentum on top of that.
- Repeat the test on women's matches, where the serve matters less.
