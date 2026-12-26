"""Player props: project each stat from earlier games, compare with sportsbook prices, and
keep a paper log of unders.

    BALLDONTLIE_API_KEY=... python nba_props.py    # updates props.csv

One under per player per game, logged at the first price seen with any edge. The next run
records whether that sportsbook still offers it, and grading comes from the box scores.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import nba_data

HERE = Path(__file__).parent
LOG, MODELS, NAMES = HERE / "props.csv", HERE / "data" / "props.joblib", HERE / "data" / "prop_names.json"
HOURS = 30
STATS = ["pts", "reb", "ast", "fg3", "stl", "blk"]
BOX = {"points": "pts", "rebounds": "reb", "assists": "ast", "three_point_field_goals_made": "fg3", "steals": "stl",
       "blocks": "blk", "field_goals_attempted": "fga", "free_throws_attempted": "fta",
       "three_point_field_goals_attempted": "fg3a"}
PROPS = {"points": ["pts"], "rebounds": ["reb"], "assists": ["ast"], "threes": ["fg3"], "steals": ["stl"],
         "blocks": ["blk"], "points_rebounds": ["pts", "reb"], "points_assists": ["pts", "ast"],
         "rebounds_assists": ["reb", "ast"], "points_rebounds_assists": ["pts", "reb", "ast"]}
LABEL = {"threes": "threes", "points_rebounds": "pts + reb", "points_assists": "pts + ast",
         "rebounds_assists": "reb + ast", "points_rebounds_assists": "pts + reb + ast"}
# How much each stat varies around its projection: a * mean + b * mean squared (2024-25).
SPREAD = {"assists": (1.368, -.019), "blocks": (1.053, .095), "points": (4.461, -.08),
          "points_assists": (4.599, -.078), "points_rebounds": (5.046, -.088),
          "points_rebounds_assists": (5.375, -.088), "rebounds": (1.559, -.02),
          "rebounds_assists": (2.194, -.061), "steals": (1.296, -.166), "threes": (1.291, -.046)}
# Log-odds of the over: constant, weight on the sportsbook, extra weight on the model (fitted on 2025-26).
# Fitted as if only absences from the team's last game were known, which is cautious.
BLEND = (-0.025, 0.954, 0.162)
# Recent workload that can go missing from a lineup, and what the projection sees of it.
LOAD = ["minutes", "fga", "pts", "reb", "ast", "fg3a", "starter"]
GONE = [f"d{h}_{c}" for h in (4, 20) for c in LOAD]
REGULAR, CHANGED = 20, .08  # minutes a teammate must average, and projection change, to mention it
# Bally Bet labels first-quarter points as full game; Betway's old prices looked wrong too.
SKIP_BOOKS = ("ballybet", "betway", *nba_data.NOT_BOOKS)
# Spelled differently by the two sources.
ALIAS = {"airious bailey": "ace bailey", "alexandre sarr": "alex sarr", "carlton carrington": "bub carrington",
         "nahshon hyland": "bones hyland", "nicolas claxton": "nic claxton"}
COLUMNS = ["game_id", "start", "game", "athlete_id", "player", "prop", "line", "price", "book", "model", "win_pct",
           "edge", "logged_at", "next_seen", "next_line", "next_price", "last_line", "last_price", "actual", "result",
           "note", "now_model"]


def stat_lines(player_box, games):
    """One row per player and finished game."""
    p = player_box[["game_id", "team_id", "athlete_id", "athlete_display_name", "minutes", "starter", *BOX]].rename(
        columns={**BOX, "athlete_display_name": "name"})
    p = p[p.game_id.astype(int).isin(games.game_id[games.done])].dropna(subset=["athlete_id"])
    number = ["minutes", *BOX.values()]
    p[number] = p[number].apply(pd.to_numeric, errors="coerce")
    p = p[p.minutes > 0].fillna({c: 0 for c in number}).drop_duplicates(["game_id", "athlete_id"])
    return p.astype({"game_id": int, "team_id": int, "athlete_id": int, "starter": float})


def next_games(p, games, now):
    """Blank rows for each player's next game, so features can be built for it.

    A team is skipped until the box score of its previous game has arrived.
    """
    latest = p.merge(games[["game_id", "date"]], on="game_id").sort_values("date").drop_duplicates(
        "athlete_id", keep="last")[["athlete_id", "name", "team_id"]]
    waiting = games[~games.done & (games.start > now - pd.Timedelta(days=3))].sort_values("start")
    rows = []
    for team in set(waiting.home_id) | set(waiting.away_id):
        g = waiting[(waiting.home_id == team) | (waiting.away_id == team)].iloc[0]
        if now < g.start <= now + pd.Timedelta(hours=HOURS):
            rows.append(latest[latest.team_id == team].assign(game_id=g.game_id))
    return pd.concat(rows, ignore_index=True) if rows else latest.iloc[:0].assign(game_id=0)


def absences(p):
    """How much teammates' workload is missing from each game, against the player's own recent games.

    Each team's absent players count at their recent averages. Above zero means more is missing
    than usual (a starter is out), below zero means someone is back. Needs one season or more,
    in date order, with only the players who play (or are expected to) in each game.
    """
    keep, k = .5 ** (1 / 12), len(LOAD)
    who, load, seasons = p.athlete_id.values, p[LOAD].fillna(0).values.astype(float), p.season.values
    gone, season = np.zeros((len(p), k)), None
    for (_, _, team), rows in p.groupby(["date", "game_id", "team_id"]).indices.items():
        if seasons[rows[0]] != season:
            season, squad, usual = seasons[rows[0]], {}, {}  # nobody counts until he has played this season
        here = set(who[rows])
        gone[rows] = sum((usual[i][1] / usual[i][2] for i in squad.get(team, ()) if i not in here), np.zeros(k))
        for j in rows:
            old, total, weight = usual.get(who[j], (team, np.zeros(k), 0.0))
            squad.setdefault(old, set()).discard(who[j])
            squad.setdefault(team, set()).add(who[j])
            usual[who[j]] = (team, total * keep + load[j], weight * keep + 1)
    gone = pd.DataFrame(gone, index=p.index, columns=LOAD)
    by = gone.groupby(p.athlete_id, sort=False)
    return pd.concat([(gone - by.transform(lambda v, h=h: v.shift().ewm(halflife=h).mean())).add_prefix(f"d{h}_")
                      for h in (4, 20)], axis=1)


def features(p, games):
    """What was known about each player and opponent before each game."""
    p = p.merge(games[["game_id", "season", "date", "home_id", "away_id", "poss_h"]], on="game_id")
    p = p.sort_values(["date", "game_id"], ignore_index=True)
    p["home"] = (p.team_id == p.home_id).astype(int)
    p["opp"] = np.where(p.home == 1, p.away_id, p.home_id)
    by = p.groupby("athlete_id", sort=False)
    recent = lambda c, h: by[c].transform(lambda s: s.shift().ewm(halflife=h).mean())
    p["min3"], p["min12"], p["last_min"] = recent("minutes", 3), recent("minutes", 12), by.minutes.shift()
    p["st5"], p["n"], p["ns"] = recent("starter", 3), by.cumcount(), p.groupby(["athlete_id", "season"]).cumcount()
    p = pd.concat([p, absences(p)], axis=1)
    p["rest"] = (p.date - by.date.shift()).dt.days.clip(upper=15)
    minutes = recent("minutes", 25)
    for s in STATS + ["fga", "fta", "fg3a"]:
        p["r_" + s] = recent(s, 25) / minutes * 36
        if s in STATS:
            p["a5_" + s], p["a20_" + s] = recent(s, 4), recent(s, 20)
    # What opponents allow, and each team's own pace and scoring, against the league average.
    t = p.groupby(["game_id", "date", "team_id", "opp"], as_index=False)[STATS].sum(min_count=1)
    t = t.merge(games[["game_id", "poss_h"]], on="game_id").sort_values(["date", "game_id"])
    for s in STATS + ["poss_h"]:
        ratio = t[s] / t.date.map(t.groupby("date")[s].mean().shift().ewm(halflife=20).mean())
        for name, side in (("o_", "opp"), ("t_", "team_id")):
            t[name + s] = ratio.groupby(t[side]).transform(lambda v: v.shift().ewm(halflife=15).mean())
    return p.merge(t[["game_id", "team_id", *("o_" + s for s in STATS), "o_poss_h", "t_poss_h", "t_pts"]],
                   on=["game_id", "team_id"])


def inputs(p, prop):
    x, parts = p[["min3", "min12", "last_min", "st5", "ns", "rest", "home", "o_poss_h", "t_poss_h", "t_pts"]].copy(), PROPS[prop]
    for s in parts:
        for c in ("a5_", "a20_", "r_", "o_"):
            x[c + s] = p[c + s]
    extra = ["r_fga", "r_fta", "r_fg3a"] if "pts" in parts else ["r_fg3a"] if prop == "threes" else []
    x[extra] = p[extra]
    x[GONE] = p[GONE]
    x["base"] = sum(p["r_" + s] for s in parts) * (p.min3 + p.min12) / 72
    return x


def usable(p):
    return p[(p.n >= 5) & (p.min12 >= 10)]


def chance_over(mean, prop, line):
    """Chance of going over, leaving out ties, from the projection alone."""
    from scipy.stats import nbinom
    a, b = (prop.map(lambda k, i=i: SPREAD[k][i]).astype(float) for i in (0, 1))
    var = np.maximum(a * mean + b * mean ** 2, mean * 1.02)
    r, k = mean ** 2 / (var - mean), np.floor(line)
    under = nbinom.cdf(np.where(line % 1 == 0, line - 1, k), r, r / (r + mean))
    over = 1 - nbinom.cdf(k, r, r / (r + mean))
    return over / (over + under)


STRONG = 2.0  # edge % when logged; bigger edges did better in both sports and both seasons tested


def pays(american):
    """Total returned per 1 risked."""
    a = pd.to_numeric(american).astype(float)
    return np.where(a > 0, 1 + a / 100, 1 + 100 / a.abs())


def price(q):
    """Add win chance and edge for the under. Keeps one main line per player, prop and book."""
    q = q[~q.book.isin(SKIP_BOOKS) & q["prop"].isin(PROPS)].copy()
    over, under = 1 / pays(q.over), 1 / pays(q.under)
    q["vig"], q["book_over"] = over + under - 1, over / (over + under)
    q = q[q.vig.between(.005, .15) & q.book_over.between(.35, .65)]
    key = ["game_id", "athlete_id", "prop"]
    q = q.assign(off=(q.book_over - .5).abs().round(3)).sort_values("off").drop_duplicates([*key, "book"])
    middle = q.groupby(key).line.transform("median")
    q = q[(middle < 5) | (q.line / middle).between(.7, 1.43)]  # mislabeled lines
    odds = lambda x: np.log(x / (1 - x))
    model = odds(chance_over(q["model"], q["prop"], q.line).clip(.02, .98))
    c, book, extra = BLEND
    win = 1 / (1 + np.exp(c + book * odds(q.book_over) + extra * (model - odds(q.book_over))))
    return q.assign(win_pct=(100 * win).round(1), edge=(100 * (win * pays(q.under) - 1)).round(1))


def player_names(ids, key):
    known = {int(k): v for k, v in json.loads(NAMES.read_text()).items()}
    missing = sorted(set(ids) - set(known))
    for i in range(0, len(missing), 100):
        for x in nba_data.fetch("v1/players", key, [("player_ids[]", j) for j in missing[i:i + 100]]):
            known[x["id"]] = f"{x['first_name']} {x['last_name']}"
    return known


def quotes(games, p, key, now):
    """Current over/under prices for upcoming games, with our player ids."""
    soon = games[~games.done & (games.start > now) & (games.start <= now + pd.Timedelta(hours=HOURS))]
    if soon.empty:
        return pd.DataFrame(columns=["game_id", "athlete_id", "prop", "book", "line", "over", "under"])
    days = [("dates[]", f"{d:%Y-%m-%d}") for d in soon.date.unique()]
    rows = []
    for theirs, ours in nba_data.match_games(nba_data.fetch("v1/games", key, days), soon).items():
        time.sleep(12.5)  # the plan allows five calls a minute
        rows += [(ours, x["player_id"], x["prop_type"], x["vendor"], float(x["line_value"]), x["market"]["over_odds"],
                  x["market"]["under_odds"]) for x in nba_data.fetch("v2/odds/player_props", key, [("game_id", theirs)])
                 if x["market"].get("type") == "over_under" and x["market"].get("over_odds")
                 and x["market"].get("under_odds")]
    q = pd.DataFrame(rows, columns=["game_id", "pid", "prop", "book", "line", "over", "under"])
    names, ids = player_names(q.pid, key), {nba_data.plain(n): i for n, i in zip(p.name, p.athlete_id)}
    spelled = q.pid.map(lambda i: nba_data.plain(names.get(i, "")))
    q["athlete_id"] = spelled.replace(ALIAS).map(ids)
    return q.dropna(subset=["athlete_id"]).astype({"athlete_id": int})


def read_log(path=LOG):
    return (pd.read_csv(path) if Path(path).exists() else pd.DataFrame()).reindex(columns=COLUMNS)


def missing_now(p, games, listed, quoted_ids):
    """(players out, regulars expected back) for the next games, by athlete id."""
    now_on = games[games.season == games.season.max()]
    everyone = nba_data.roster(now_on, p[p.game_id.isin(now_on.game_id)])
    # A player with prices up is expected to play, unless he is officially out.
    back = set(nba_data.returning(everyone, listed).athlete_id) | (
        set(everyone.athlete_id[everyone.missed > 0]) & (set(quoted_ids) - set(listed)))
    return set(listed) | (set(everyone.athlete_id[everyone.missed > 0]) - back), back, everyone


def changed_roles(table, models, out, back, everyone):
    """Why each upcoming player's role looks different, blank when it does not."""
    usual = project(table.assign(**{c: 0.0 for c in GONE}), models).rename(columns={"model": "usual"})
    now = project(table, models).merge(usual, on=["game_id", "athlete_id", "prop"])
    team = dict(zip(table.athlete_id, table.team_id))
    big = everyone[everyone.minutes >= REGULAR].sort_values("minutes", ascending=False)
    news = {t: ([f"{n} out" for i, n, m in zip(d.athlete_id, d.name, d.missed) if i in out and m <= 2],
                [f"{n} back" for i, n in zip(d.athlete_id, d.name) if i in back]) for t, d in big.groupby("team_id")}
    notes = []
    for i, change in zip(now.athlete_id, now["model"] / now.usual - 1):
        lost, found = news.get(team[i], ([], []))
        parts = ["First game back"] if i in back else []
        why = lost if change >= CHANGED else [x for x in found if i not in back] if change <= -CHANGED else []
        if abs(change) >= CHANGED:
            parts.append(f"{', '.join(why[:3]) or 'Teammates changed'} ({change:+.0%})")
        notes.append("; ".join(parts))
    return now.assign(note=notes).drop(columns="usual")


def refresh_notes(log, roles, out):
    """Latest projection and role news for picks still open."""
    log, now = log.astype(object).copy(), roles.set_index(["game_id", "athlete_id", "prop"])
    ahead = set(roles.game_id)
    for i, r in log[log.result.isna()].iterrows():
        at = (r.game_id, r.athlete_id, r["prop"])
        if at in now.index:
            log.at[i, "note"], log.at[i, "now_model"] = now.at[at, "note"] or np.nan, round(now.at[at, "model"], 1)
        elif r.game_id in ahead and r.athlete_id in out:
            log.at[i, "note"], log.at[i, "now_model"] = "Listed or assumed out", np.nan
    return log


def add_picks(log, priced, games, names, now):
    have = set(zip(log.game_id, log.athlete_id))
    new = priced[priced.edge > 0].sort_values("edge", ascending=False).drop_duplicates(["game_id", "athlete_id"])
    new = new[[k not in have for k in zip(new.game_id, new.athlete_id)]]
    if new.empty:
        return log
    g = games.set_index("game_id")
    new = new.assign(start=[f"{g.start[i]:%Y-%m-%dT%H:%MZ}" for i in new.game_id],
                     game=[f"{g.away[i]} at {g.home[i]}" for i in new.game_id], player=new.athlete_id.map(names),
                     price=new.under, model=new["model"].round(1), logged_at=f"{now:%Y-%m-%dT%H:%MZ}")
    new = new.reindex(columns=COLUMNS).astype(object)
    return new if log.empty else pd.concat([log.astype(object), new], ignore_index=True)


def update(log, quoted, p, games, now):
    """See if each open pick can still be bet, and grade finished games."""
    log = log.astype(object).copy()
    finished = set(games.game_id[games.done])
    actual = p.set_index(["game_id", "athlete_id"])
    asked = set(quoted.game_id)
    for i, r in log[log.result.isna()].iterrows():
        if r.game_id in finished:
            if (r.game_id, r.athlete_id) not in actual.index:
                log.at[i, "result"] = "void"  # did not play
                continue
            x = float(sum(actual.at[(r.game_id, r.athlete_id), s] for s in PROPS[r["prop"]]))
            log.at[i, "actual"] = x
            log.at[i, "result"] = "win" if x < r.line else "loss" if x > r.line else "push"
        elif r.game_id in asked:
            q = quoted[(quoted.game_id == r.game_id) & (quoted.athlete_id == r.athlete_id)
                       & (quoted["prop"] == r["prop"]) & (quoted.book == r.book)]
            # The closest line this book has now, blank if it took the prop down.
            q = q.assign(d=(q.line - r.line).abs()).sort_values("d").head(1)
            line, under = (q.line.iloc[0], q.under.iloc[0]) if len(q) else (np.nan, np.nan)
            if pd.isna(r.next_seen):
                log.at[i, "next_seen"], log.at[i, "next_line"], log.at[i, "next_price"] = (
                    f"{now:%Y-%m-%dT%H:%MZ}", line, under)
            log.at[i, "last_line"], log.at[i, "last_price"] = line, under
    return log


def still_there(log):
    """Of the picks checked again on the next run, which had the same line at the same price or better."""
    d = log[log.next_seen.notna()]
    line, was = pd.to_numeric(d.next_line), pd.to_numeric(d.line)
    now_pays, paid = pays(d.next_price), pays(d.price)
    return pd.Series((line >= was) & (now_pays >= paid - 1e-9), index=d.index)


def strong(log):
    return pd.to_numeric(log.edge) >= STRONG


def line_moved(log):
    """How far the sportsbook's line has moved since the pick. Up is against an under."""
    return pd.to_numeric(log.last_line) - pd.to_numeric(log.line)


def records(log):
    """Paper record for every pick, then split by edge and by where the line went."""
    big, move = strong(log), line_moved(log)
    return pd.DataFrame([{"picks": name, **summary(part)} for name, part in
                         (("All", log), (f"⭐ Edge {STRONG:g}%+", log[big]), (f"Edge under {STRONG:g}%", log[~big]),
                          ("📈 Line went up", log[move > 0]), ("Line went down", log[move < 0]))])


def summary(log):
    done = log[log.result.isin(["win", "loss", "push"])]
    w, l = int((done.result == "win").sum()), int((done.result == "loss").sum())
    units = np.where(done.result == "win", pays(done.price) - 1, np.where(done.result == "loss", -1.0, 0.0)).sum()
    held = still_there(log)
    return {"open": int(log.result.isna().sum()), "record": f"{w}-{l}-{len(done) - w - l}",
            "win %": round(100 * w / (w + l), 1) if w + l else np.nan, "units": round(float(units), 1),
            "profit per bet %": round(100 * units / len(done), 1) if len(done) else np.nan,
            "still there next check %": round(100 * held.mean(), 0) if len(held) else np.nan}


def project(p, models):
    p = usable(p)
    return pd.concat([p[["game_id", "athlete_id"]].assign(prop=k, model=m.predict(inputs(p, k))) for k, m in models.items()])


def recent_seasons(now, seasons=2):
    """Games and stat lines for this season and the one before."""
    games, lines = [], []
    for season in range(nba_data.season_of(now) - seasons + 1, nba_data.season_of(now) + 1):
        schedule = nba_data.download("espn_nba_schedules/nba_schedule", season)
        if schedule is None:
            continue
        g = nba_data.games_table(schedule, nba_data.download("espn_nba_team_boxscores/team_box", season))
        box = nba_data.download("espn_nba_player_boxscores/player_box", season)
        games.append(g)
        if box is not None:
            lines.append(stat_lines(box, g))
    return pd.concat(games, ignore_index=True), pd.concat(lines, ignore_index=True)


def main():
    import joblib
    key, now = os.environ.get("BALLDONTLIE_API_KEY"), pd.Timestamp.now("UTC")
    if not nba_data.clean_key(key):
        raise SystemExit("No balldontlie key saved.")
    games, p = recent_seasons(now)
    ahead = next_games(p, games, now)
    try:
        quoted = quotes(games, p, key, now)
    except requests.RequestException as error:
        print(f"No prices: {getattr(error.response, 'status_code', 'no answer')}. Grading only.")
        quoted = quotes(games.iloc[:0], p, key, now)
    log = update(read_log(), quoted, p, games, now)
    if len(quoted) and len(ahead):
        hurt = nba_data.injured(key, p.drop_duplicates("athlete_id", keep="last"))
        out, back, everyone = missing_now(p, games, set(hurt.athlete_id[hurt.status.str.lower() == "out"]),
                                          quoted.athlete_id)
        ahead, models = ahead[~ahead.athlete_id.isin(out)], joblib.load(MODELS)
        table = features(pd.concat([p, ahead], ignore_index=True), games)
        table = table[table.game_id.isin(ahead.game_id)]
        roles = changed_roles(table, models, out, back, everyone)
        log = refresh_notes(log, roles, out)
        priced = price(quoted.merge(roles, on=["game_id", "athlete_id", "prop"]))
        priced = priced.assign(now_model=priced["model"].round(1), note=priced.note.replace("", np.nan))
        log = add_picks(log, priced, games, dict(zip(p.athlete_id, p.name)), now)
        print(f"{len(quoted)} prices, {len(priced)} usable")
    log.to_csv(LOG, index=False)
    print(summary(log))


if __name__ == "__main__":
    main()
