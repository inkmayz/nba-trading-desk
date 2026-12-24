# NBA Trading Desk

NBA score predictions compared with betting totals and spreads. Paper bets only.

- `nba_model.py`: team ratings plus each player's effect on the score, learned from who played.
- `nba_data.py`: free ESPN box scores (updated each morning), and sportsbook lines and injuries
  from balldontlie.
- `daily.py`: the paper log (`picks.csv`) and grading. GitHub runs it on a schedule.
- `app.py`: the Streamlit app.
- `build.py`: rebuilds `data/state.json`, where the season starts from. Once a year, in September.

The balldontlie key goes in `BALLDONTLIE_API_KEY`, in Streamlit Secrets and in GitHub Actions
secrets. Without it there are no lines to compare.

## Results

Tuned on 2010-11 to 2018-19. Everything below is later, and uses only what was known the evening
before: results through two days earlier, and each team's last known lineup.

| Opening totals, November 2025 to December 2026 | Record | Win % |
|---|---|---|
| Gap of 2+ points | 489-416 | 54.0% |
| Gap of 3+ points | 383-276 | 58.1% (margin of error about 4) |
| Gap of 4+ points | 268-186 | 59.0% |

Guessing lineups from each team's last 3 or 5 games instead gave 56.0% and 54.7%, so treat the
edge as mid-50s at best. The live app also removes players listed as out and adds back rested
regulars and those just off the injury list, which could not be tested on past injury reports.

Break-even at -110 is 52.4%. Against lines close to tipoff (2023-26), 3+ point gaps won about 52%,
so the value is only in early totals. Spreads showed none. Two seasons is not proof: the paper log
is the real test.
