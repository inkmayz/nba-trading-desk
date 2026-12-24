"""Rebuild data/state.json from every season since 2007-08. Once a year is plenty.

    python build.py 2028    # the state going into the 2027-28 season
"""
import sys

import pandas as pd

import nba_data
import nba_model

FIRST = 2008


def main(season):
    state, parts = nba_model.new_state(), []
    for y in range(FIRST, season):
        games, players = nba_data.season_data(y)
        if y == 2020:  # the bubble
            games["neutral"] |= games.date.between("2020-07-30", "2020-10-15")
        # Results arrive the next morning, so an evening pick is always a day behind.
        f, state = nba_model.walk(games, players, state, lag=2)
        parts.append(f)
        print(y, len(games), flush=True)
    nba_data.save_state(state, season, nba_model.fit_weights(pd.concat(parts), season))


if __name__ == "__main__":
    main(int(sys.argv[1]))
