"""NBA score model: team ratings plus the value of the players expected to play.

One walk through a season produces every prediction from games already finished
at that point. A game's lineup is assumed to be whoever played in the team's
last known game, less anyone listed as out, plus regulars who should be back. Constants were tuned on 2011-2019.
"""
import copy

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

BOX = ["pts", "m3", "a3", "ftm", "fta", "poss"]
MARGIN = ["raw_margin", "gs_diff", "pm_diff", "b2b_home", "b2b_away", "tired_home", "tired_away", "altitude",
          "player_margin", "box_margin"]
TOTAL = ["raw_total", "gs_sum", "pts_sum", "pm_sum", "b2b", "playoffs", "altitude", "player_total"]
FIT_SEASONS = 6
ALTITUDE = ("7", "26")  # Denver and Utah, by ESPN team id

# Team ratings: points per 100 possessions and pace.
MAKE_WEIGHT = 0.6                  # share of hot or cold shooting that counts
EFF_PRIOR, PACE_PRIOR, TEAM_HALF = 10.0, 6.0, 60
TEAM_CARRY, PACE_CARRY = 0.7, 0.6
# Lineup strength against the lineups a team's rating is built on.
GAME_FADE, FORM_FADE, BASE_FADE = 0.5 ** (1 / 8), 0.5 ** (1 / 60), 0.5 ** (1 / 12)
SHRINK, FRINGE = np.array([400.0, 1200.0, 300.0]), np.array([0.24, -0.05, 0.34])
# Each player's effect on the margin and total, learned from who played.
P_GAME_FADE, P_FORM_FADE = 0.5 ** (1 / 6), 0.5 ** (1 / 80)
GS_VALUE, PM_VALUE, GS_SHRINK, PM_SHRINK = 20.0, 20.0, 300.0, 1500.0
PLAYER_PRIOR, PLAYER_TOTAL_PRIOR, PLAYER_HALF, PLAYER_CARRY = 20.0, 8.0, 250, 0.8
PLAYER_MAKE_WEIGHT = 0.7


def new_state():
    return {"ids": np.array([], dtype=np.int64), "players": np.zeros((0, 13)), "last": {}, "base": {},
            "teams": {}, "level": 106.0, "home": 3.0, "pace": 92.0, "edge": 2.8, "total": 200.0,
            "three": 0.36, "free": 0.76}


# Columns of state["players"].
N, MIN, W, GS, PM, PTS = range(6)          # slower and faster fades for lineup strength
N2, MIN2, W2, GS2, PM2 = range(6, 11)      # and for the player effects
D_MARGIN, D_TOTAL = 11, 12


def _fade(days, half):
    return 0.5 ** (days / half)


def walk(games, box, state, lag=1, out=(), back=(), finished=True):
    # On a small shared server, one math thread per visible core stalls everything.
    with threadpool_limits(1):
        return _walk(games, box, state, lag, out, back, finished)


def _walk(games, box, state, lag, out, back, finished):
    """Predictive features for one season's games, and the state after it.

    `games`: date-ordered, with team ids, `done`, and box totals when played.
    `box`: player rows (game_id, team_id, athlete_id, minutes, gs, plus_minus, points).
    `lag`: a game can use results from at least this many days earlier.
    `out`: athlete ids removed from the lineups of unplayed games.
    `back`: (team id, athlete id) pairs added to them.
    `finished`: False skips predicting finished games, which is much faster.
    """
    s = copy.deepcopy(state)
    g = games.reset_index(drop=True)
    known = pd.Index(s["ids"]).union(pd.Index(box.athlete_id.unique()), sort=False)
    P = np.vstack([s["players"], np.zeros((len(known) - len(s["ids"]), 13))])
    box = box.assign(i=known.get_indexer(box.athlete_id))
    idx, stats = box.i.values, box[["minutes", "gs", "plus_minus", "points"]].fillna(0).values.astype(float)
    rows = box.reset_index(drop=True).groupby(["game_id", "team_id"]).indices
    absent = set(known.get_indexer(list(out))) - {-1} if len(out) else set()
    returning = {}
    for t, p in back:
        returning.setdefault(t, []).append(known.get_loc(p))

    teams = sorted(set(g.home_id) | set(g.away_id))
    T, n = {t: i for i, t in enumerate(teams)}, len(teams)
    h, a, site = g.home_id.map(T).values, g.away_id.map(T).values, np.where(g.neutral, 0, 1.0)
    lineup = {t: known.get_indexer(s["last"][t]) for t in teams if t in s["last"]}
    active = np.unique(np.concatenate([idx, *lineup.values()]).astype(int))
    loc = np.full(len(known), -1)
    loc[active] = np.arange(len(active))
    K = len(active)

    # Points with shooting luck partly removed.
    def smooth(side, weight, free):
        luck = 3 * (g[f"m3_{side}"] - s["three"] * g[f"a3_{side}"]) + g[f"ftm_{side}"] - free * g[f"fta_{side}"]
        return (g[f"pts_{side}"] - (1 - weight) * luck).values.astype(float)

    pace = ((g.poss_h + g.poss_a) / 2).values.astype(float)
    eff = [smooth(x, MAKE_WEIGHT, s["free"]) / pace * 100 for x in "ha"]
    pts = [smooth(x, PLAYER_MAKE_WEIGHT, 0.77) for x in "ha"]

    # Four small ridge regressions: efficiency, pace, player margin, player total.
    last = np.array([s["teams"].get(t, (0.0, 0.0, 0.0)) for t in teams])
    fits = {
        "eff": [np.r_[TEAM_CARRY * last[:, 0], TEAM_CARRY * last[:, 1], s["level"], s["home"]],
                np.r_[np.full(2 * n, EFF_PRIOR), 30.0, 60.0], TEAM_HALF],
        "pace": [np.r_[PACE_CARRY * last[:, 2], s["pace"]], np.r_[np.full(n, PACE_PRIOR), 20.0], TEAM_HALF],
        "margin": [np.r_[PLAYER_CARRY * P[active, D_MARGIN], s["edge"]],
                   np.r_[np.full(K, PLAYER_PRIOR), 80.0], PLAYER_HALF],
        "total": [np.r_[PLAYER_CARRY * P[active, D_TOTAL], s["total"]],
                  np.r_[np.full(K, PLAYER_TOTAL_PRIOR), 20.0], PLAYER_HALF]}
    A = {k: np.zeros((len(f[0]),) * 2) for k, f in fits.items()}
    b = {k: np.zeros(len(f[0])) for k, f in fits.items()}
    x = {k: f[0].copy() for k, f in fits.items()}
    base = {T[t]: [np.array(v) * 2, 2.0] for t, v in s["base"].items() if t in T}

    def strength(p):
        """Game score, plus-minus and points per game for a lineup, over 240 minutes."""
        m = (P[p, MIN] + 8) / (P[p, N] + 1)
        rate = (P[p][:, [GS, PM, PTS]] + SHRINK * FRINGE) / (P[p, W][:, None] + SHRINK)
        return (m / m.sum() * 240) @ rate

    def box_value(p):
        return (GS_VALUE * ((P[p, GS2] + GS_SHRINK * 0.24) / (P[p, W2] + GS_SHRINK) - 0.36)
                + PM_VALUE * (P[p, PM2] - PM_SHRINK * 0.04) / (P[p, W2] + PM_SHRINK))

    def learn(k, day, previous):
        """Add one day's finished games to everything."""
        r = np.arange(len(k))
        Z1, Z2 = np.zeros((2 * len(k), 2 * n + 2)), np.zeros((len(k), n + 1))
        for off, dfn, sign, start in ((h[k], a[k], 0.5, 0), (a[k], h[k], -0.5, len(k))):
            Z1[start + r, off] = Z1[start + r, n + dfn] = Z1[start + r, 2 * n] = 1
            Z1[start + r, 2 * n + 1] = sign * site[k]
        Z2[r, h[k]] = Z2[r, a[k]] = Z2[:, n] = 1
        Z3, Z4, prior, played = np.zeros((len(k), K + 1)), np.zeros((len(k), K + 1)), np.zeros(len(k)), []
        for q, i in enumerate(k):
            for t, sign in ((h[i], 1.0), (a[i], -1.0)):
                j = rows.get((g.game_id[i], teams[t]))
                if j is None:
                    continue
                p, m = idx[j], stats[j]
                share = m[:, 0] / m[:, 0].sum() * 5
                Z3[q, loc[p]] += sign * share
                Z4[q, loc[p]] += share
                prior[q] += sign * (share @ box_value(p))
                L = strength(p)
                c = base.setdefault(t, [L * 2, 2.0])
                c[0], c[1] = c[0] * BASE_FADE + L, c[1] * BASE_FADE + 1
                played.append((t, p, m))
        Z3[:, K], Z4[:, K] = site[k], 1
        designs = {"eff": (Z1, np.r_[eff[0][k], eff[1][k]]), "pace": (Z2, pace[k]),
                   "margin": (Z3, pts[0][k] - pts[1][k] - prior), "total": (Z4, pts[0][k] + pts[1][k])}
        for name, (Z, y) in designs.items():
            if previous is not None:
                f = _fade((day - previous) / np.timedelta64(1, "D"), fits[name][2])
                A[name] *= f
                b[name] *= f
            A[name] += Z.T @ Z
            b[name] += Z.T @ y
        for t, p, m in played:
            lineup[teams[t]] = p
            P[p, N], P[p, MIN] = P[p, N] * GAME_FADE + 1, P[p, MIN] * GAME_FADE + m[:, 0]
            P[np.ix_(p, [W, GS, PM, PTS])] = P[np.ix_(p, [W, GS, PM, PTS])] * FORM_FADE + m
            P[p, N2], P[p, MIN2] = P[p, N2] * P_GAME_FADE + 1, P[p, MIN2] * P_GAME_FADE + m[:, 0]
            P[np.ix_(p, [W2, GS2, PM2])] = P[np.ix_(p, [W2, GS2, PM2])] * P_FORM_FADE + m[:, :3]

    def solve():
        for name, (start, penalty, _) in fits.items():
            x[name] = start + np.linalg.solve(A[name] + np.diag(penalty), b[name] - A[name] @ start)

    dates, done = g.date.values, g.done.values
    days = np.unique(dates)
    queue = [d for d in days if done[dates == d].any()]
    recent, previous, F = {}, None, np.full((len(g), 15), np.nan)
    stale = False
    for d in days:
        fresh = False
        while queue and queue[0] <= d - np.timedelta64(lag, "D"):
            q = queue.pop(0)
            learn(np.where((dates == q) & done)[0], q, previous)
            previous, fresh = q, True
        stale |= fresh
        if not finished and done[dates == d].all():
            for i in np.where(dates == d)[0]:
                for t in (h[i], a[i]):
                    recent.setdefault(t, []).append(d)
            continue
        if stale:
            solve()
            stale = False
        e, c, pm, pt = x["eff"], x["pace"], x["margin"], x["total"]
        for i in np.where(dates == d)[0]:
            poss = c[n] + c[h[i]] + c[a[i]]
            home = (e[2 * n] + e[h[i]] + e[n + a[i]] + e[2 * n + 1] * site[i] / 2) * poss / 100
            away = (e[2 * n] + e[a[i]] + e[n + h[i]] - e[2 * n + 1] * site[i] / 2) * poss / 100
            v = np.zeros((2, 6))
            players = np.array([pm[K] * site[i], 0.0, pt[K]])
            for side, t in enumerate((h[i], a[i])):
                old = recent.setdefault(t, [])
                gap = [(d - z) / np.timedelta64(1, "D") for z in old[-3:]]
                v[side, 4] = bool(gap) and gap[-1] == 1
                v[side, 5] = sum(z <= 3 for z in gap) >= 2 and gap[-1] > 1
                old.append(d)
                p = lineup.get(teams[t])
                if p is None:
                    continue
                if not done[i]:
                    p = np.array([z for z in {*p, *returning.get(teams[t], [])} if z not in absent], dtype=int)
                if len(p) < 5:
                    continue
                if t in base:
                    v[side, :3] = strength(p) - base[t][0] / base[t][1]
                m = (P[p, MIN2] + 8) / (P[p, N2] + 1)
                share = m / m.sum() * 5
                value = box_value(p)
                sign = 1 - 2 * side
                players += [sign * (share @ (value + pm[loc[p]])), sign * (share @ value), share @ pt[loc[p]]]
            F[i, :12] = [home - away, home + away, *(v[0, :3] - v[1, :3]), *(v[0, :3] + v[1, :3]),
                         v[0, 4], v[1, 4], v[0, 5], v[1, 5]]
            F[i, 12:] = players
    for q in queue:  # results too recent for any game to have used
        learn(np.where((dates == q) & done)[0], q, previous)
        previous = q
    solve()
    f = pd.DataFrame(F, columns=[
        "raw_margin", "raw_total", "gs_diff", "pm_diff", "pts_diff", "gs_sum", "pm_sum", "pts_sum", "b2b_home",
        "b2b_away", "tired_home", "tired_away", "player_margin", "box_margin", "player_total"])
    f["b2b"] = f.b2b_home + f.b2b_away
    f["playoffs"] = (g.season_type == 3) * 1.0
    f["altitude"] = (g.home_id.astype(str).isin(ALTITUDE) & ~g.neutral) * 1.0
    e, c = x["eff"], x["pace"]
    P[active, D_MARGIN], P[active, D_TOTAL] = x["margin"][:K], x["total"][:K]
    d = g[g.done]
    made = lambda k, m: (d[f"{k}_h"].sum() + d[f"{k}_a"].sum()) / (d[f"{m}_h"].sum() + d[f"{m}_a"].sum())
    s.update(ids=known.values, players=P, last={t: known.values[p] for t, p in lineup.items()},
             base={teams[t]: c0 / c1 for t, (c0, c1) in base.items()},
             teams={t: (e[i], e[n + i], c[i]) for t, i in T.items()}, level=e[2 * n], home=e[2 * n + 1],
             pace=c[n], edge=x["margin"][K], total=x["total"][K])
    if len(d):
        s.update(three=made("m3", "a3"), free=made("ftm", "fta"))
    s["day"] = previous
    return pd.concat([g, f], axis=1), s


def ridge(X, y, penalty=5.0):
    m, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - m) / sd
    c = np.linalg.solve(Z.T @ Z + penalty * np.eye(X.shape[1]), Z.T @ (y - y.mean())) / sd
    return [float(y.mean() - m @ c), *map(float, c)]


def fit_weights(f, season):
    """How much each feature is worth, from the seasons before `season`."""
    d = f[f.done & (f.season < season) & (f.season >= season - FIT_SEASONS)]
    return {"margin": ridge(d[MARGIN].values.astype(float), (d.pts_h - d.pts_a).values.astype(float)),
            "total": ridge(d[TOTAL].values.astype(float), (d.pts_h + d.pts_a).values.astype(float))}


def predict(f, w):
    f = f.copy()
    for name, c in (("margin", MARGIN), ("total", TOTAL)):
        f[f"pred_{name}"] = w[name][0] + f[c].values.astype(float) @ np.array(w[name][1:])
    return f


def ratings(state, names):
    """Points per 100 possessions better than average, and pace, by team."""
    return pd.DataFrame([(names.get(t, t), o - d, o, -d, p) for t, (o, d, p) in state["teams"].items()],
                        columns=["team", "overall", "offense", "defense", "pace"]).sort_values(
        "overall", ascending=False, ignore_index=True)
