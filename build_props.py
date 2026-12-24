"""Refit the player prop projections. Once a year, in September:

    python build_props.py 2028    # the season (by the year it ends) they will be used in
"""
import sys

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import nba_props


def fit(p, season):
    p = nba_props.usable(p)
    p = p[p.season.between(season - 9, season - 1)]
    return {k: HistGradientBoostingRegressor(loss="poisson", learning_rate=.05, max_iter=220, max_leaf_nodes=15,
                                             min_samples_leaf=200, l2_regularization=5, random_state=0).fit(
        nba_props.inputs(p, k), p[parts].sum(axis=1)) for k, parts in nba_props.PROPS.items()}


if __name__ == "__main__":
    season = int(sys.argv[1])
    games, lines = nba_props.recent_seasons(pd.Timestamp(season, 1, 1, tz="UTC"), 13)
    joblib.dump(fit(nba_props.features(lines, games), season), nba_props.MODELS, compress=9)
