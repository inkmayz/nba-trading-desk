import hashlib
import importlib
from pathlib import Path

import pandas as pd
import streamlit as st

import daily
import nba_data
import nba_model
import nba_props

st.set_page_config(page_title="NBA Trading Desk", page_icon="🏀", layout="wide")

# After a merge, Streamlit can run the new app.py with old modules or saved
# tables still in memory. Reload both whenever the files have changed.
MODULES = (nba_model, nba_data, daily, nba_props)
code_version = hashlib.sha256(b"".join(Path(m.__file__).read_bytes() for m in MODULES)).hexdigest()
if getattr(daily, "code_version", None) != code_version:
    for module in MODULES:
        importlib.reload(module)
    st.cache_data.clear()
    daily.code_version = code_version

st.title("🏀 NBA TRADING DESK")
st.caption("Predicted scores against the betting lines. Paper bets only while we find out if the early totals hold up.")


@st.cache_data(ttl=3600, show_spinner="Loading games...")
def load_data():
    return nba_data.load(pd.Timestamp.now("UTC"))


@st.cache_data(ttl=3600, show_spinner=False)
def load_roster(day):
    games, players, _, _ = load_data()
    return nba_data.roster(games, players)


@st.cache_data(ttl=3600, max_entries=20, show_spinner="Rating every player and team...")
def load_model(out, back, day):
    games, players, state, weights = load_data()
    f, state = nba_model.walk(games, players, state, out=out, back=back, finished=False)
    return nba_model.predict(f, weights), state


@st.cache_data(ttl=900, show_spinner="Getting current lines (can take a minute)...")
def load_lines(key, day):
    return nba_data.lines(load_data()[0], key, pd.Timestamp.now("UTC"))


@st.cache_data(ttl=1800, show_spinner="Checking injuries (can take a minute)...")
def load_injuries(key, day):
    return nba_data.injured(key, load_data()[1])


try:
    key = st.secrets["BALLDONTLIE_API_KEY"]
except (KeyError, FileNotFoundError):  # key missing, or no secrets saved at all
    key = ""
try:
    games, players, _, _ = load_data()
except Exception as error:
    st.error(f"Could not load the data: {error}")
    st.stop()
now, day = pd.Timestamp.now("UTC"), str(games.date[games.done].max())
books, problem = load_lines(key, day)
hurt = None
if not problem:
    try:
        hurt = load_injuries(key, day)
    except Exception:
        st.warning("Could not get injuries, so nobody is assumed out.")
listed = set() if hurt is None else set(hurt.athlete_id[hurt.status.str.lower() == "out"])

screen, props, past, ratings = st.tabs(["Next Games", "Props", "Past Results", "Team Ratings"])

with screen:
    if games.done.any():
        st.caption(f"Includes games through {games.date[games.done].max():%B %d, %Y}. New results arrive each morning.")
    if problem:
        st.warning(f"{problem} Predicted scores still work, but there are no lines to compare.")
    soon = nba_data.upcoming(games, now)
    teams = set(soon.home_id) | set(soon.away_id)
    everyone = load_roster(day)
    everyone = everyone[everyone.team_id.isin(teams)].set_index("athlete_id", drop=False)
    names = everyone.name.to_dict()
    # Without the injury list there is no telling a rest day from an injury.
    back = everyone.iloc[:0] if hurt is None else nba_data.returning(everyone, listed)
    assumed = (set(everyone.athlete_id[everyone.missed == 0]) | set(back.athlete_id)) - listed
    extra = set(st.multiselect("Anyone else out? (listed injuries are already removed)",
                               sorted(assumed, key=names.get), format_func=names.get))
    playing = set(st.multiselect("Actually playing? (players the app has out)",
                                 sorted(set(names) - assumed, key=names.get), format_func=names.get,
                                 help="Use this when the news says someone is back. It changes what you see here, "
                                      "not the automatic paper log."))
    joining = everyone[everyone.athlete_id.isin((set(back.athlete_id) - extra) | playing)]
    predicted, state = load_model(tuple(sorted(int(i) for i in (listed | extra) - playing)),
                                  tuple((int(t), int(i)) for t, i in zip(joining.team_id, joining.athlete_id)), day)
    if len(back):
        st.caption("Missed their last game but not listed as out, so assumed to play: " + ", ".join(back.name) + ".")
    soon = nba_data.upcoming(predicted, now)
    home, away = (soon.pred_total + soon.pred_margin) / 2, (soon.pred_total - soon.pred_margin) / 2
    scores = soon.assign(score=[f"{a.split()[-1]} {x:.0f}, {h.split()[-1]} {y:.0f}" for a, x, h, y in
                                zip(soon.away, away, soon.home, home)]).set_index("game_id").score
    when = lambda t: t.dt.tz_convert("America/New_York").dt.strftime("%a %-m/%-d %-I:%M %p")
    view = daily.board(predicted, books, now)
    if view.empty:
        st.dataframe(pd.DataFrame({"predicted score": scores.values, "start (ET)": when(soon.start).values}),
                     width="stretch", hide_index=True)
    else:
        view = view.assign(flag=daily.worth_logging(view, now).map({True: "✅", False: ""}),
                           when=when(view.start), score=view.game_id.map(scores))
        for market, title in (("total", "Totals"), ("spread", "Spreads (no value found, for information only)")):
            st.subheader(title)
            columns = (["flag", "pick", "win_pct"] if market == "total" else ["pick"]) + [
                "gap", "model", "book", "score", "when"]
            st.dataframe(view.loc[view.market == market, columns], width="stretch", hide_index=True,
                         column_config={"flag": "", "win_pct": "est. win %", "score": "predicted score",
                                        "when": "start (ET)"})
        st.caption(
            f"✅ marks a total {daily.MIN_GAP:.0f}+ points from the model and {daily.EARLY_HOURS}+ hours before tipoff. "
            "Those go in the paper log. In testing, the value was in the first totals posted, usually the evening "
            f"before. By tipoff it was gone. You need {daily.BREAK_EVEN}% at -110. Est. win % is deliberately cautious.")
    if hurt is not None:
        with st.expander("Injury list for these teams"):
            st.dataframe(hurt[hurt.athlete_id.isin(names)][["player", "status", "back", "note"]],
                         width="stretch", hide_index=True)
            st.caption("Players listed as Out are removed. Everyone else who has been playing regularly is assumed to play.")

    st.subheader("Paper Bet Record")
    log = daily.read_log()
    if log.empty:
        st.info("No picks logged yet. The scheduled GitHub job adds them when a gap is big enough.")
    else:
        st.dataframe(pd.DataFrame([daily.summary(log)]), width="stretch", hide_index=True)
        with st.expander("All picks"):
            st.dataframe(log[["start", "away", "home", "pick", "book", "model", "gap", "latest", "clv",
                              "result"]].iloc[::-1], width="stretch", hide_index=True)

with props:
    st.caption("Unders on player props. Paper bets only. GitHub checks prices about every hour in the evening and "
               "twice during the day, and saves the first under it finds with an edge, one per player per game.")
    plog = nba_props.read_log()
    plog = plog.assign(start=pd.to_datetime(plog.start, utc=True))
    odds = lambda a: "" if pd.isna(a) else f"{float(a):+.0f}"
    named = lambda d: [f"Under {x:g} {nba_props.LABEL.get(k, k)}" for x, k in zip(d.line, d["prop"])]
    ahead = plog[plog.result.isna() & (plog.start > now)].sort_values(["start", "edge"], ascending=[True, False])
    if ahead.empty:
        st.info("No open props right now. They show up here once sportsbooks post them and the job has run.")
    else:
        latest = ["not checked again yet" if pd.isna(s) else "taken down" if pd.isna(x) else f"{x:g} at {odds(y)}"
                  for s, x, y in zip(ahead.next_seen, ahead.last_line, ahead.last_price)]
        # A new role, or a projection that has climbed since the pick, weakens an under.
        now_model, note = pd.to_numeric(ahead.now_model), ahead.note.fillna("").astype(str)
        alert = (now_model > 1.08 * ahead["model"]) | note.str.contains(r"First game|\+|out$")
        st.dataframe(ahead.assign(alert=nba_props.strong(ahead).map({True: "⭐", False: ""})
                                  + (nba_props.line_moved(ahead) > 0).map({True: "📈", False: ""}) + alert.map({True: "⚠️", False: ""}), note=note, now_model=now_model,
                                  pick=named(ahead), price=ahead.price.map(odds), now=latest,
                                  when=ahead.start.dt.tz_convert("America/New_York").dt.strftime("%a %-m/%-d %-I:%M %p"))[
            ["alert", "player", "pick", "price", "book", "now", "model", "now_model", "note", "edge", "game", "when"]],
            width="stretch", hide_index=True, column_config={
                "alert": "", "now": "latest at that book", "edge": "edge %", "model": "projection at pick",
                "now_model": st.column_config.NumberColumn("projection now", format="%.1f"), "note": "role change",
                "when": "start (ET)"})
    st.caption(f"⭐ marks an edge of {nba_props.STRONG:g}% or more when the pick was saved. In testing, those did better in both "
               "seasons, but it is not proven live. With both marks, check the news before trusting the edge.")
    st.caption("📈 means that sportsbook has raised its line since the pick, so the market disagrees with the under. "
               "This season those lost money in testing, even at the new higher line. Best skipped.")
    st.caption("⚠️ means be careful: a regular teammate is out, the player is just back, or the projection has gone up "
               "since the pick. The role change column says why. Injuries are checked on every run. If the latest line is "
               "lower or the price is worse than the pick, the value may be gone.")
    st.subheader("Props Paper Record")
    if len(plog):
        st.dataframe(nba_props.records(plog), width="stretch", hide_index=True)
        graded = plog[plog.result.notna()].iloc[::-1]
        if len(graded):
            with st.expander("Finished props"):
                st.dataframe(graded.assign(pick=named(graded), price=graded.price.map(odds),
                                           date=graded.start.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d"))[
                    ["result", "date", "player", "pick", "actual", "price", "book", "edge"]],
                    width="stretch", hide_index=True)
    st.caption("Still there next check is how often the same sportsbook had the same bet, or a better one, on the next "
               "run. In testing on opening prices, these made about 6% per bet, but nobody knows yet whether you could "
               "really get those prices. Void means the player did not play.")

with past:
    results = daily.past_results()
    label = {2026: "2025-26 (from November)", 2027: "2026-27 (through December 22)"}
    season = st.selectbox("Season", ["Both"] + sorted(label, reverse=True), format_func=lambda s: label.get(s, s))
    shown = results if season == "Both" else results[results.season == season]
    st.dataframe(pd.DataFrame([{"totals": f"gap {t}+", **daily.record(shown[shown.gap >= t])} for t in (3, 4, 6)]
                              + [{"totals": "every game", **daily.record(shown)}]), width="stretch", hide_index=True)
    st.caption("A test, not real bets. Opening totals, using only what the model would have known the evening before. "
               "It does not know about injuries announced since each team's last game.")
    marks = {"win": "✅", "loss": "❌", "push": "➖"}
    d = shown[shown.gap >= daily.MIN_GAP].sort_values("date", ascending=False)
    st.dataframe(d.assign(mark=d.result.map(marks), gap=d.gap.round(1), model=d.model.round(1), date=d.date.dt.strftime("%Y-%m-%d"))[
        ["mark", "date", "pick", "total", "gap", "model", "game"]], width="stretch", hide_index=True,
        column_config={"mark": "result", "total": "final total"})

with ratings:
    st.dataframe(nba_model.ratings(state, dict(zip(games.home_id, games.home))).round(1),
                 width="stretch", hide_index=True)
    st.caption("Points per 100 possessions better than average. Higher is better in every column except pace, which "
               "is possessions per game above average.")
