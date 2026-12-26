import numpy as np
import pandas as pd
import pytest

import nba_props as props

NOW = pd.Timestamp("2026-11-20 18:00", tz="UTC")


def league(days=16):
    rng, games, lines = np.random.default_rng(1), [], []
    for d in range(days):
        for home in (0, 2):
            i = d * 10 + home
            start = NOW - pd.Timedelta(days=days - 1 - d) + pd.Timedelta(hours=5)
            games.append({"game_id": i, "season": 2027, "start": start, "date": start.tz_convert("America/New_York").normalize().tz_localize(None),
                          "home_id": home, "away_id": home + 1, "home": f"T{home}", "away": f"T{home + 1}",
                          "poss_h": 98.0 + rng.integers(5), "done": d < days - 1})
            for team in (home, home + 1):
                for k in range(8):
                    lines.append({"game_id": i, "team_id": team, "athlete_id": team * 100 + k, "name": f"P{team * 100 + k}",
                                  "minutes": 20.0 + k, "starter": float(k > 2),
                                  **{s: float(rng.integers(1, 9)) for s in props.BOX.values()}})
    games, lines = pd.DataFrame(games), pd.DataFrame(lines)
    return games, lines[lines.game_id.isin(games.game_id[games.done])].reset_index(drop=True), lines


def test_upcoming_features_match_what_the_finished_game_would_show():
    games, before, everything = league()
    ahead = props.next_games(before, games, NOW)
    assert len(ahead) == 32
    a = props.features(pd.concat([before, ahead], ignore_index=True), games)
    b = props.features(everything, games)
    last = games.game_id[~games.done]
    pick = lambda f: f[f.game_id.isin(last)].sort_values("athlete_id", ignore_index=True)
    for k in props.PROPS:
        x, y = props.inputs(pick(a), k), props.inputs(pick(b), k)
        assert x.notna().all().all()
        np.testing.assert_allclose(x.astype(float), y.astype(float))


def test_teams_wait_for_the_previous_box_score():
    games, before, _ = league()
    late = games.index[games.done & (games.home_id == 0)][-1]
    games.loc[late, "done"] = False
    ahead = props.next_games(before[before.game_id != games.game_id[late]], games, NOW)
    assert set(ahead.team_id) == {2, 3}


def quoted(**k):
    return pd.DataFrame([{"game_id": 1, "athlete_id": 5, "prop": "points", "book": "fanduel", "line": 20.5,
                          "over": -110, "under": -110, "model": 15.0, **k}])


def test_a_low_projection_favors_the_under_and_bad_books_are_skipped():
    assert props.price(quoted()).edge.iloc[0] > props.price(quoted(model=20.0)).edge.iloc[0]
    assert props.price(quoted()).win_pct.iloc[0] > 50
    assert props.price(quoted(book="ballybet")).empty
    assert props.price(quoted(over=-400, under=300)).empty


def test_logging_checking_and_grading():
    games = pd.DataFrame([{"game_id": 1, "start": NOW + pd.Timedelta(hours=5), "home": "H", "away": "A", "done": False}])
    priced = pd.concat([quoted(under=100, edge=4.0, win_pct=52.0), quoted(prop="assists", line=6.5, under=100, edge=2.0, win_pct=51.0)])
    log = props.add_picks(props.read_log("missing"), priced, games, {5: "Guard"}, NOW)
    assert len(log) == 1 and log["prop"].iloc[0] == "points"
    assert len(props.add_picks(log, priced, games, {5: "Guard"}, NOW)) == 1
    nobody = pd.DataFrame(columns=["game_id", "athlete_id", *props.STATS])
    moved = props.update(log, quoted(line=19.5, under=-110), nobody, games, NOW)
    assert moved.next_line.iloc[0] == 19.5 and not props.still_there(moved).iloc[0]
    assert props.still_there(props.update(log, quoted(under=105), nobody, games, NOW)).iloc[0]
    # A sportsbook that took the prop down counts as gone.
    gone = props.update(log, quoted(athlete_id=6), nobody, games, NOW)
    assert not props.still_there(gone).iloc[0]
    games["done"] = True
    box = pd.DataFrame([{"game_id": 1, "athlete_id": 5, "pts": 18.0, "reb": 1, "ast": 1, "fg3": 1, "stl": 0, "blk": 0}])
    done = props.update(moved, quoted().iloc[:0], box, games, NOW)
    assert done.result.iloc[0] == "win" and props.summary(done)["units"] == 1.0
    assert props.update(moved, quoted().iloc[:0], nobody, games, NOW).result.iloc[0] == "void"


@pytest.mark.parametrize("american,total", [(100, 2.0), (-110, 1.909), (150, 2.5)])
def test_payouts(american, total):
    assert props.pays(pd.Series([american]))[0] == pytest.approx(total, abs=.001)


def test_an_absent_starter_leaves_more_work_and_a_return_takes_it_back():
    games, _, lines = league()
    games["done"] = True
    star, late = 7, games.game_id[games.home_id == 0].iloc[-3:].tolist()
    box = lines[~((lines.athlete_id == star) & lines.game_id.isin(late[:2]))]
    f = props.features(box, games).set_index(["game_id", "athlete_id"])
    assert f.d4_minutes[late[0], 3] == pytest.approx(27) and f.d4_minutes[late[2], 3] < -5
    assert f.d4_minutes[late[0], 103] == pytest.approx(0)  # the other team


def test_who_is_missing():
    games, before, _ = league()
    last = games.game_id[games.done & (games.home_id == 0)].iloc[-1]
    before = before[~((before.game_id == last) & before.athlete_id.isin([6, 7]))]
    out, back, _ = props.missing_now(before, games, {7}, [5])
    assert 7 in out and 6 in back and 5 not in out  # listed out; missed a game but not listed
    out, back, _ = props.missing_now(before, games, {7}, [7])
    assert 7 in out  # an official listing beats an old price


def test_open_picks_get_the_latest_news():
    log = pd.DataFrame([{"game_id": 1, "athlete_id": i, "prop": "points", "model": 10.0} for i in (5, 6)]).reindex(columns=props.COLUMNS)
    roles = pd.DataFrame([{"game_id": 1, "athlete_id": 5, "prop": "points", "model": 14.0, "note": "Star out (+40%)"}])
    new = props.refresh_notes(log, roles, {6})
    assert new.now_model[0] == 14.0 and new.note[0] == "Star out (+40%)" and new.model[0] == 10.0
    assert "out" in new.note[1]


def test_records_split_by_edge():
    log = pd.DataFrame({"edge": [2.0, 5.0, 1.9], "result": ["win", "loss", "win"], "price": [100, -110, 100]}).reindex(columns=props.COLUMNS)
    log["line"], log["last_line"] = 10.5, [11.5, 10.5, np.nan]
    r = props.records(log)
    assert r.record.tolist() == ["2-1-0", "1-1-0", "1-0-0", "1-0-0", "0-0-0"]
    assert r.units.tolist() == [1.0, 0.0, 1.0, 1.0, 0.0]
