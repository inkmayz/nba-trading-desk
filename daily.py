"""Compare the model to new NBA lines and keep a paper-bet log of early totals.

    BALLDONTLIE_API_KEY=... python daily.py    # updates picks.csv

A pick is logged once, at the first total seen with a big enough gap. `latest`
follows the line until tipoff.
"""
import os
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

import nba_data
import nba_model

LOG = Path(__file__).with_name("picks.csv")
MIN_GAP = 3.0
EARLY_HOURS = 12        # value was in opening totals, posted about a day ahead
TOTAL_TRUST, TOTAL_SD = 0.35, 18.5  # share of a gap that counts (testing said 0.49), typical miss
BREAK_EVEN = 52.4
COLUMNS = ["game_id", "start", "away", "home", "pick", "side", "line", "book", "model", "gap",
           "logged_at", "latest", "clv", "away_score", "home_score", "result"]


def board(predicted, books, now):
    """One row per upcoming game and market, at the best line for the model's side."""
    rows, quotes = [], {i: q.set_index("book") for i, q in books.groupby("game_id")}
    for r in nba_data.upcoming(predicted, now).itertuples():
        for market in ("total", "spread"):
            q = quotes[r.game_id][market].dropna() if r.game_id in quotes else pd.Series(dtype=float)
            if q.empty:
                continue
            mid = q.median()
            if market == "spread":  # a bigger home number is better for home
                model = -r.pred_margin
                side = "home" if model < mid else "away"
                book = q.idxmax() if side == "home" else q.idxmin()
            else:
                model = r.pred_total
                side = "over" if model > mid else "under"
                book = q.idxmin() if side == "over" else q.idxmax()
            line = float(q[book])
            pick = {"home": f"{r.home} {line:+.1f}", "away": f"{r.away} {-line:+.1f}",
                    "over": f"Over {line:.1f}", "under": f"Under {line:.1f}"}[side]
            edge = model - line if side == "over" else line - model
            rows.append({"game_id": r.game_id, "start": r.start, "away": r.away, "home": r.home, "market": market,
                         "pick": pick, "side": side, "line": line, "book": book, "model": round(model, 1),
                         "gap": round(abs(model - mid), 1), "mid": mid,
                         "win_pct": round(100 * NormalDist().cdf(TOTAL_TRUST * edge / TOTAL_SD), 1)
                         if market == "total" else np.nan})
    b = pd.DataFrame(rows, columns=["game_id", "start", "away", "home", "market", "pick", "side", "line", "book",
                                    "model", "gap", "mid", "win_pct"])
    return b.sort_values("gap", ascending=False, ignore_index=True)


def worth_logging(b, now):
    return (b.market == "total") & (b.gap >= MIN_GAP) & (b.start >= now + pd.Timedelta(hours=EARLY_HOURS))


def read_log(path=LOG):
    return (pd.read_csv(path) if Path(path).exists() else pd.DataFrame()).reindex(columns=COLUMNS)


def add_picks(log, b, now):
    new = b[worth_logging(b, now) & ~b.game_id.isin(log.game_id)].copy()
    if new.empty:
        return log
    new["logged_at"] = f"{now:%Y-%m-%dT%H:%MZ}"
    new["start"] = [f"{t:%Y-%m-%dT%H:%MZ}" for t in new.start]
    new = new.reindex(columns=COLUMNS).astype(object)
    return new if log.empty else pd.concat([log.astype(object), new], ignore_index=True)


def update(log, games, b):
    """Follow each open pick's line, and grade finished games."""
    log = log.astype(object).copy()
    mid = b[b.market == "total"].set_index("game_id").mid
    final = games[games.done].set_index("game_id")
    for i, r in log[log.result.isna()].iterrows():
        sign = 1 if r.side == "over" else -1
        if r.game_id in mid.index:  # only games that have not started are on the board
            log.at[i, "latest"], log.at[i, "clv"] = mid[r.game_id], (mid[r.game_id] - r.line) * sign
        elif r.game_id in final.index:
            g = final.loc[r.game_id]
            x = (g.pts_h + g.pts_a - r.line) * sign
            log.at[i, "home_score"], log.at[i, "away_score"] = int(g.pts_h), int(g.pts_a)
            log.at[i, "result"] = "win" if x > 0 else "loss" if x < 0 else "push"
    return log


def record(d):
    w, l = int((d.result == "win").sum()), int((d.result == "loss").sum())
    return {"record": f"{w}-{l}-{len(d) - w - l}", "win %": round(100 * w / (w + l), 1) if w + l else np.nan,
            "units at -110": round(w - 1.1 * l, 1)}


def summary(log):
    """Units assume risking 1.1 to win 1 on every pick."""
    done = log[log.result.notna()]
    clv = pd.to_numeric(done.clv, errors="coerce").dropna()
    return {"open": len(log) - len(done), **record(done), "avg line move (pts)": round(clv.mean(), 2),
            "line moved our way %": round(100 * (clv > 0).sum() / (clv != 0).sum(), 1) if (clv != 0).any() else np.nan}


def past_results():
    """Backtest against opening totals, made with only what was known the evening before."""
    d = pd.read_csv(nba_data.PAST, parse_dates=["date"])
    over = d.model > d.opener
    x = (d.total - d.opener) * np.where(over, 1, -1)
    return d.assign(pick=np.where(over, "Over ", "Under ") + d.opener.astype(str),
                    gap=(d.model - d.opener).abs(),
                    result=np.where(x > 0, "win", np.where(x < 0, "loss", "push")))


def main():
    key, now = os.environ.get("BALLDONTLIE_API_KEY"), pd.Timestamp.now("UTC")
    games, players, state, weights = nba_data.load(now)
    books, problem = nba_data.lines(games, key, now)
    if problem:
        raise SystemExit(problem)
    hurt = nba_data.injured(key, players)
    out = set(hurt.athlete_id[hurt.status.str.lower() == "out"])
    back = nba_data.returning(nba_data.roster(games, players), out)
    back = list(zip(back.team_id, back.athlete_id))
    f, state = nba_model.walk(games, players, state, out=out, back=back, finished=False)
    b = board(nba_model.predict(f, weights), books, now)
    log = add_picks(update(read_log(), games, b), b, now)
    log.to_csv(LOG, index=False)
    print(f"Model through {state['day']}; {b.game_id.nunique()} games with lines; {len(log)} picks logged")
    print(summary(log))


if __name__ == "__main__":
    main()
