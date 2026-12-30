"""Draw the two README figures: python -m momentum.figures"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import data

ROOT = Path(__file__).resolve().parents[2]
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
INK, MUTED, GRID, BAND = "#191919", "#666666", "#e5e5e5", "#efefef"
BLUE, ORANGE = "#257de0", "#f47230"
SHORT = {
    "carry_over": "Carry-over to the next point",
    "after_three": "After 3+ points in a row",
    "longest_run": "Longest run of points",
    "swing": "Slow swings within a match",
    "hold_after_break": "Holding serve after a break",
}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def tests_against_chance() -> None:
    t = pd.read_csv(RESULTS / "momentum_tests.csv")
    y = np.arange(len(SHORT))[::-1]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.axvspan(-1.96, 1.96, color=BAND, zorder=0, linewidth=0)
    ax.axvline(0, color=MUTED, linewidth=1, zorder=1)
    for allows, color, shift, label in ((False, ORANGE, 0.14, "Serve ignored"),
                                        (True, BLUE, -0.14, "Serve taken into account")):
        z = t[t.allows_for_serve == allows].set_index("measure").z.loc[list(SHORT)]
        ax.scatter(z, y + shift, s=85, color=color, edgecolor="white", linewidth=1.5, zorder=3, label=label)
    ax.set_yticks(y, list(SHORT.values()))
    ax.tick_params(axis="y", length=0)
    ax.set_xticks(range(-4, 15, 2))
    ax.set_xlabel("Distance from what chance alone gives, in standard deviations of the simulated matches")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.text(2.1, -0.72, "Shaded: where 95% of simulated results fall", va="center", fontsize=8.5, color=MUTED)
    ax.set_ylim(-1.0, len(SHORT) - 0.5)
    fig.suptitle("Two measures look like strong momentum until the serve is taken into account.\n"
                 "After that, all five are within the range of chance.",
                 x=0.01, y=0.985, ha="left", fontsize=11)
    fig.legend(loc="upper left", frameon=False, ncol=2, bbox_to_anchor=(0.005, 0.865), handletextpad=0.2)
    fig.subplots_adjust(left=0.25, right=0.98, bottom=0.13, top=0.78)
    fig.savefig(FIGURES / "tests_against_chance.png", dpi=200)
    plt.close(fig)


def final_flow() -> None:
    df = data.read()
    average = (df.server == df.point_victor).mean()
    m = df[df.match_id == "2023-wimbledon-1701"].reset_index(drop=True)
    expected = np.where(m.server == 1, average, 1 - average)
    total = np.r_[0, np.cumsum((m.point_victor == 1) - expected)]
    ends = m.index[m.set_victor > 0] + 1
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.axhline(0, color=MUTED, linewidth=1, zorder=1)
    ax.plot(total, color=BLUE, linewidth=2, solid_joinstyle="round")
    top, bottom = total.max() + 3.2, total.min() - 1.5
    start = 0
    for number, end in enumerate(ends, 1):
        last = m.loc[end - 1]
        games = [int(last.p1_games), int(last.p2_games)]
        games[int(last.set_victor) - 1] += 1
        ax.text((start + end) / 2, top - 0.3, f"Set {number}\n{games[0]}–{games[1]}", ha="center", va="top",
                fontsize=9, color=MUTED)
        if end < len(m):
            ax.axvline(end, color=GRID, linewidth=1, zorder=0)
        start = end
    ax.set_xlim(0, len(m))
    ax.set_ylim(bottom, top)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Points played")
    ax.set_ylabel("Alcaraz's points above expectation")
    fig.suptitle(TITLE, x=0.01, y=0.985, ha="left", fontsize=11)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.13, top=0.84)
    fig.savefig(FIGURES / "final_flow.png", dpi=200)
    plt.close(fig)
    print("final: low", total.min().round(1), "at", total.argmin(), "high", total.max().round(1), "at",
          total.argmax(), "end", total[-1].round(1), "sets end", ends.tolist(), total[ends].round(1))


TITLE = ("2023 final, Alcaraz vs. Djokovic: running total of points Alcaraz won beyond what an average\n"
         "server or returner in these 31 matches would have won.")


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    tests_against_chance()
    final_flow()


if __name__ == "__main__":
    main()
