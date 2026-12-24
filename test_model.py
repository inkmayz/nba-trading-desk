import numpy as np
import pandas as pd

import daily
import nba_data
import nba_model

NOW = pd.Timestamp("2026-12-20T01:00Z")
DAY = pd.Timedelta(days=1)


def league(days=30):
    """Six made-up teams of eight players, playing daily."""
    rng, games, box = np.random.default_rng(0), [], []
    for d in range(days):
        order = rng.permutation(6)
        for k in range(3):
            h, a = int(order[2 * k]) + 1, int(order[2 * k + 1]) + 1
            i, row = d * 3 + k, {}
            for x, t in (("h", h), ("a", a)):
                row |= {f"pts_{x}": 105.0 + 3 * t + rng.normal(0, 8), f"m3_{x}": 12.0, f"a3_{x}": 34.0,
                        f"ftm_{x}": 17.0, f"fta_{x}": 22.0, f"poss_{x}": 99.0}
                for p in range(8):
                    box.append((i, t, t * 100 + p, f"P{t}{p}", 40 - 3 * p, 30 - 3.0 * p, 0.0, 25 - 3 * p))
            games.append({"game_id": i, "season": 2027, "season_type": 2, "start": NOW + DAY * (d - days),
                          "date": pd.Timestamp("2026-12-01") + DAY * d, "neutral": False, "home_id": h, "away_id": a,
                          "home": f"T{h}", "away": f"T{a}", "done": True, **row})
    return pd.DataFrame(games), pd.DataFrame(box, columns=["game_id", "team_id", "athlete_id", "name", "minutes",
                                                           "gs", "plus_minus", "points"])


def test_predictions_only_use_earlier_games():
    g, b = league()
    for lag in (1, 2):
        cut = g.date.unique()[20]
        changed = g.copy()
        changed.loc[g.date >= cut, "pts_h"] += 40
        x, _ = nba_model.walk(g, b, nba_model.new_state(), lag)
        y, _ = nba_model.walk(changed, b, nba_model.new_state(), lag)
        difference = (x.raw_total - y.raw_total).abs()
        safe = g.date < cut + lag * DAY
        assert difference[safe].max() < 1e-9 and difference[~safe].min() > 0.1


def test_unplayed_games_use_the_last_lineup_less_anyone_out():
    g, b = league()
    last = g.date == g.date.max()
    g.loc[last, "done"] = False
    g.loc[last, [c for c in g if c[-2:] in ("_h", "_a")]] = np.nan
    b = b[~b.game_id.isin(g.game_id[last])]
    x, state = nba_model.walk(g, b, nba_model.new_state())
    star = int(g[last].home_id.iloc[0]) * 100
    y, _ = nba_model.walk(g, b, nba_model.new_state(), out=[star])
    assert x[nba_model.MARGIN + nba_model.TOTAL].notna().all().all()
    first = g.index[last][0]
    assert y.player_margin[first] < x.player_margin[first] and y.gs_diff[first] < x.gs_diff[first]
    assert y.player_margin[g.done].equals(x.player_margin[g.done])
    assert max(state["teams"], key=lambda t: state["teams"][t][0]) == 6


def test_skipping_finished_games_changes_nothing_else():
    g, b = league()
    last = g.date == g.date.max()
    g.loc[last, "done"] = False
    b = b[~b.game_id.isin(g.game_id[last])]
    slow, s1 = nba_model.walk(g, b, nba_model.new_state())
    fast, s2 = nba_model.walk(g, b, nba_model.new_state(), finished=False)
    columns = nba_model.MARGIN + nba_model.TOTAL
    assert (slow.loc[last, columns] - fast.loc[last, columns]).abs().max().max() < 1e-9
    assert abs(s1["total"] - s2["total"]) < 1e-9


def test_rested_regulars_are_added_back():
    g, b = league()
    last = b.game_id[b.team_id == 6].max()
    rested = b[~((b.game_id == last) & (b.athlete_id == 600))]
    everyone = nba_data.roster(g, rested)
    assert list(nba_data.returning(everyone, set()).name) == ["P60"]
    assert nba_data.returning(everyone, {600}).empty
    i = g.game_id.max() + 1
    row = g.iloc[[-1]].assign(game_id=i, date=g.date.max() + DAY, done=False, home_id=6, away_id=1)
    g = pd.concat([g, row], ignore_index=True)
    without, with_him = (nba_model.walk(g, rested, nba_model.new_state(), back=k)[0].player_margin.iloc[-1]
                         for k in ([], [(6, 600)]))
    assert with_him > without


def test_long_absences_end_when_a_regular_leaves_the_injury_list():
    g, b = league()
    late = b.game_id.isin(g.game_id[g.date >= g.date.unique()[15]])
    gone = b[~(late & b.athlete_id.isin([600, 607]))]  # a starter and a deep reserve
    everyone = nba_data.roster(g, gone)
    assert everyone.set_index("athlete_id").missed[600] == 15
    assert nba_data.returning(everyone, {600}).empty
    assert list(nba_data.returning(everyone, set()).athlete_id) == [600]


def test_state_survives_saving(tmp_path):
    g, b = league()
    _, state = nba_model.walk(g, b, nba_model.new_state())
    nba_data.save_state(state, 2028, {"margin": [0]}, tmp_path / "s.json")
    season, _, again = nba_data.load_state(tmp_path / "s.json")
    x, y = (nba_model.walk(g, b, s)[0].player_total for s in (state, again))
    assert season == 2028 and (x - y).abs().max() < 0.01


def one_game():
    p = pd.DataFrame([dict(game_id=1, start=NOW + pd.Timedelta(hours=23), date=pd.Timestamp("2026-12-20"),
                           done=False, home="Boston Celtics", away="LA Clippers", pred_margin=3.0, pred_total=226.0)])
    books = pd.DataFrame([dict(game_id=1, book="A", spread=-7.5, total=219.5),
                          dict(game_id=1, book="B", spread=-6.5, total=221.5)])
    return p, books


def test_early_totals_are_logged_once_followed_and_graded():
    p, books = one_game()
    b = daily.board(p, books, NOW)
    assert set(b.pick) == {"Over 219.5", "LA Clippers +7.5"}
    assert 50 < b.win_pct[b.market == "total"].iloc[0] < 60
    log = daily.add_picks(daily.read_log("none.csv"), b, NOW)
    assert len(daily.add_picks(log, b, NOW)) == len(log) == 1 and log.pick.iloc[0] == "Over 219.5"
    late = NOW + pd.Timedelta(hours=15)
    assert daily.add_picks(daily.read_log("none.csv"), daily.board(p, books, late), late).empty
    log = daily.update(log, p, daily.board(p, books.assign(total=[223.0, 224.0]), late))
    assert log.latest.iloc[0] == 223.5 and log.clv.iloc[0] == 4.0 and pd.isna(log.result.iloc[0])
    log = daily.update(log, p.assign(done=True, pts_h=112.0, pts_a=108.0), b.iloc[:0])
    assert log.result.iloc[0] == "win" and log.clv.iloc[0] == 4.0
    assert daily.summary(log)["record"] == "1-0-0"


def test_sportsbook_games_match_ours():
    p, _ = one_game()
    x = {"id": 9, "date": "2026-12-20", "home_team": {"full_name": "Boston Celtics"},
         "visitor_team": {"full_name": "Los Angeles Clippers"}}
    ids = nba_data.match_games([x, {**x, "id": 8, "date": "2026-12-25"}], p)
    assert ids == {9: 1}
    row = {"game_id": 9, "vendor": "fanduel", "spread_home_value": "-3.5", "total_value": "224.5"}
    q = nba_data.book_table([row, {**row, "vendor": "kalshi"}, {**row, "vendor": "bad", "total_value": "24"}], ids)
    assert list(q.book) == ["fanduel", "bad"] and q.total[0] == 224.5 and pd.isna(q.total[1])


def test_names_keys_and_seasons():
    assert nba_data.plain("Nikola Jokić") == "nikola jokic"
    assert nba_data.plain("P.J. Washington Jr.") == nba_data.plain("PJ Washington")
    assert nba_data.clean_key("“abc\n123” ") == "abc123"
    assert [nba_data.season_of(pd.Timestamp(d)) for d in ("2026-10-21", "2027-06-01")] == [2027, 2027]


def test_backtest_table():
    d = daily.past_results()
    assert daily.record(d[d.gap >= daily.MIN_GAP])["record"] == "383-276-0"
