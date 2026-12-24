"""NBA data: free ESPN box scores (updated each morning), and sportsbook lines and
injuries from balldontlie."""
import io
import json
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import nba_model

FILES = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
API = "https://api.balldontlie.io/nba"
DATA = Path(__file__).with_name("data")
STATE, PAST = DATA / "state.json", DATA / "past.csv"
NOT_BOOKS = ("kalshi", "polymarket", "rebet")  # exchanges and social books
HOURS = 48  # how far ahead to look; openers post about a day before tipoff
SAME_TEAM = {"Los Angeles Clippers": "LA Clippers"}


def season_of(now):
    """Seasons are named for the year they end."""
    return now.year + (now.month >= 9)


def download(name, season):
    """One season's file, or None before it is published."""
    r = requests.get(f"{FILES}/{name}_{season}.parquet", timeout=90)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return pd.read_parquet(io.BytesIO(r.content))


def games_table(schedule, team_box):
    s = schedule[schedule.season_type.isin([2, 3, 5])].drop_duplicates("game_id")
    g = pd.DataFrame({
        "game_id": s.game_id.astype(int), "season": s.season.astype(int), "season_type": s.season_type,
        "start": pd.to_datetime(s.date, utc=True), "neutral": s.neutral_site.fillna(False).astype(bool),
        "home_id": s.home_id.astype(int), "away_id": s.away_id.astype(int),
        "home": s.home_display_name, "away": s.away_display_name})
    g["date"] = g.start.dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    n = pd.concat([g.home_id, g.away_id]).value_counts()
    g = g[g.home_id.map(n).gt(n.max() / 2) & g.away_id.map(n).gt(n.max() / 2)]  # drops All-Star teams
    if team_box is None:
        t = pd.DataFrame(columns=["game_id", "team_id", *nba_model.BOX])
    else:
        t = team_box.copy()
        number = lambda c: pd.to_numeric(t[c], errors="coerce")
        lost = number("total_turnovers").fillna(number("turnovers"))
        t = t[["game_id", "team_id"]].astype(int).assign(
            pts=number("team_score"), m3=number("three_point_field_goals_made"),
            a3=number("three_point_field_goals_attempted"), ftm=number("free_throws_made"),
            fta=number("free_throws_attempted"),
            poss=number("field_goals_attempted") - number("offensive_rebounds") + lost
            + 0.44 * number("free_throws_attempted")).drop_duplicates(["game_id", "team_id"])
    for side, key in (("h", "home_id"), ("a", "away_id")):
        g = g.merge(t.rename(columns={"team_id": key, **{c: f"{c}_{side}" for c in nba_model.BOX}}),
                    on=["game_id", key], how="left")
    numbers = [f"{c}_{x}" for c in nba_model.BOX for x in "ha"]
    g[numbers] = g[numbers].astype(float)
    g["done"] = g[numbers].notna().all(axis=1) & (g.poss_h > 0) & (g.poss_a > 0)
    return g.sort_values(["date", "game_id"], ignore_index=True)


def player_table(player_box, games):
    columns = ["game_id", "team_id", "athlete_id", "name", "minutes", "gs", "plus_minus", "points"]
    if player_box is None:
        return pd.DataFrame(columns=columns).astype({"athlete_id": int})
    p = player_box[player_box.game_id.astype(int).isin(games.game_id[games.done])].copy()
    stats = ["minutes", "points", "field_goals_made", "field_goals_attempted", "free_throws_made",
             "free_throws_attempted", "offensive_rebounds", "defensive_rebounds", "steals", "assists", "blocks",
             "fouls", "turnovers", "plus_minus"]
    p[stats] = p[stats].apply(pd.to_numeric, errors="coerce").fillna(0)
    p = p[p.minutes > 0].drop_duplicates(["game_id", "athlete_id"])
    p["gs"] = (p.points + 0.4 * p.field_goals_made - 0.7 * p.field_goals_attempted  # Hollinger game score
               - 0.4 * (p.free_throws_attempted - p.free_throws_made) + 0.7 * p.offensive_rebounds
               + 0.3 * p.defensive_rebounds + p.steals + 0.7 * p.assists + 0.7 * p.blocks
               - 0.4 * p.fouls - p.turnovers)
    p = p.rename(columns={"athlete_display_name": "name"})[columns]
    return p.astype({"game_id": int, "team_id": int, "athlete_id": int})


def season_data(season):
    schedule = download("espn_nba_schedules/nba_schedule", season)
    if schedule is None:
        return None
    games = games_table(schedule, download("espn_nba_team_boxscores/team_box", season))
    return games, player_table(download("espn_nba_player_boxscores/player_box", season), games)


def save_state(state, season, weights, path=STATE):
    s = {**state, "ids": state["ids"].tolist(), "players": np.round(state["players"], 4).tolist(),
         "last": {str(k): v.tolist() for k, v in state["last"].items()},
         "base": {str(k): v.tolist() for k, v in state["base"].items()},
         "teams": {str(k): list(v) for k, v in state["teams"].items()}, "day": None}
    path.write_text(json.dumps({"season": int(season), "weights": weights, "state": s}, default=float))


def load_state(path=STATE):
    """(season the state leads into, weights, state)."""
    d = json.loads(path.read_text())
    s = d["state"]
    s["ids"], s["players"] = np.array(s["ids"], dtype=np.int64), np.array(s["players"])
    for k, make in (("last", np.array), ("base", np.array), ("teams", tuple)):
        s[k] = {int(t): make(v) for t, v in s[k].items()}
    return d["season"], d["weights"], s


def load(now):
    """(games, players, state before this season, weights). Seasons since the last build are replayed."""
    first, weights, state = load_state()
    games, players = None, None
    for season in range(first, season_of(now) + 1):
        new = season_data(season)
        if new is None:
            break
        if games is not None:
            _, state = nba_model.walk(games, players, state)
        games, players = new
    return games, players, state, weights


def clean_key(key):
    return "".join((key or "").split()).strip("\"'“”‘’").removeprefix("Bearer")


def fetch(path, key, params=()):
    """Every page. Waits when the plan's calls-per-minute limit is reached."""
    rows, cursor = [], None
    while True:
        for attempt in range(6):
            r = requests.get(f"{API}/{path}", timeout=60, headers={"Authorization": clean_key(key)},
                             params=[*params, ("per_page", 100), *([("cursor", cursor)] if cursor else [])])
            if r.status_code != 429:
                break
            time.sleep(15)
        r.raise_for_status()
        page = r.json()
        rows += page["data"]
        cursor = (page.get("meta") or {}).get("next_cursor")
        if not cursor:
            return rows


def upcoming(games, now):
    return games[~games.done & (games.start > now) & (games.start <= now + pd.Timedelta(hours=HOURS))]


def match_games(listed, games):
    """{balldontlie game id: our game id}, by date and teams."""
    name = lambda t: SAME_TEAM.get(t["full_name"], t["full_name"])
    ours = {(f"{r.date:%Y-%m-%d}", r.home, r.away): r.game_id for r in games.itertuples()}
    found = {x["id"]: ours.get((x["date"][:10], name(x["home_team"]), name(x["visitor_team"]))) for x in listed}
    return {k: v for k, v in found.items() if v is not None}


def book_table(rows, ids):
    """One row per game and sportsbook. Spreads are the home team's number."""
    q = pd.DataFrame([{"game_id": ids[x["game_id"]], "book": x["vendor"], "spread": x["spread_home_value"],
                       "total": x["total_value"]} for x in rows
                      if x["game_id"] in ids and x["vendor"] not in NOT_BOOKS],
                     columns=["game_id", "book", "spread", "total"])
    q[["spread", "total"]] = q[["spread", "total"]].apply(pd.to_numeric, errors="coerce")
    q.loc[~q.total.between(150, 300), "total"] = np.nan
    return q


def lines(games, key, now):
    """(current lines by sportsbook, problem)."""
    empty, soon = book_table([], {}), upcoming(games, now)
    if not clean_key(key):
        return empty, "No balldontlie key saved."
    if soon.empty:
        return empty, None
    try:
        days = [("dates[]", f"{d:%Y-%m-%d}") for d in soon.date.unique()]
        ids = match_games(fetch("v1/games", key, days), soon)
        return book_table(fetch("v2/odds", key, days), ids), None
    except requests.RequestException as error:
        code = getattr(error.response, "status_code", None)
        return empty, "The balldontlie key was refused." if code in (401, 403) else "balldontlie did not respond."


def plain(name):
    """Names spelled the same way by both sources: no accents, dots or suffixes."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    words = "".join(c if c.isalnum() or c in " -" else "" for c in s).replace("-", " ").split()
    return " ".join(w for w in words if w not in ("jr", "sr", "ii", "iii", "iv"))


def injured(key, players):
    """Players listed as out, with their ids in the box scores."""
    ids = {plain(n): i for n, i in zip(players.name, players.athlete_id)}
    rows = [{"player": f"{x['player']['first_name']} {x['player']['last_name']}", "status": x["status"],
             "back": x.get("return_date") or "", "note": x.get("description") or ""}
            for x in fetch("v1/player_injuries", key)]
    d = pd.DataFrame(rows, columns=["player", "status", "back", "note"])
    d["athlete_id"] = [ids.get(plain(n)) for n in d.player]
    return d.dropna(subset=["athlete_id"]).astype({"athlete_id": int})


def roster(games, players):
    """Every player this season: current team, recent minutes and whether he played last game."""
    p = players.merge(games[["game_id", "date"]], on="game_id").sort_values(["date", "game_id"])
    days = p.groupby("team_id").date.unique().map(sorted)
    rows = []
    for i, d in p.groupby("athlete_id"):
        team = d.team_id.iloc[-1]
        mine, played = d[d.team_id == team], days[team]
        rows.append({"athlete_id": int(i), "team_id": int(team), "name": d.name.iloc[-1],
                     "games": len(mine), "minutes": mine.minutes.tail(5).mean(),
                     "missed": sum(x > mine.date.iloc[-1] for x in played),
                     "recent": int(mine.date.isin(played[-6:-1]).sum())})
    return pd.DataFrame(rows, columns=["athlete_id", "team_id", "name", "games", "minutes", "missed", "recent"])


def returning(everyone, out):
    """Regulars who missed their team's last game but are not listed as out.

    Either 12+ minutes a game and at least 2 of the 5 games before it, or, after
    a longer absence, 20+ minutes a game over 5 or more games.
    """
    r = everyone[(everyone.missed > 0) & ~everyone.athlete_id.isin(out)]
    return r[((r.minutes >= 12) & (r.recent >= 2)) | ((r.minutes >= 20) & (r.games >= 5))]
