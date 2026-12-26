# NBA Trading Desk

NBA score predictions compared with betting totals and spreads. Paper bets only.

- `nba_model.py`: team ratings plus each player's effect on the score, learned from who played.
- `nba_data.py`: free ESPN box scores (updated each morning), and sportsbook lines and injuries
  from balldontlie.
- `daily.py`: the paper log (`picks.csv`) and grading. GitHub runs it on a schedule.
- `nba_props.py`: player prop projections and the paper log of unders (`props.csv`).
- `app.py`: the Streamlit app.
- `build_props.py`: refits the prop projections (`data/props.joblib`). Once a year, in September.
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

### Player props

Projections are fitted on earlier seasons and combined with the sportsbook's own price using weights
fitted on 2025-26. They account for teammates' missing workload: how much more (or less) is absent than
in the player's own recent games. Out means listed as out, or missed the last game and not expected back.

First under with any edge at opening prices, one per player per game, 2026-27 through December 23,
counting only absences from the team's last game: 1,938 bets, 1,030-908, +6.5% per bet (margin of error
about 4.6). The version without role changes made +7.8% on 1,463 bets, which is not a meaningful
difference, but its projections missed by more: 10-18% worse fit where a role grew. Betting every under
lost 3-4%.

Edges of 2% or more made +10.7% per bet in the second half of 2025-26 (606 bets) and +15.5% in 2026-27
(930), against +10.4% and +7.6% for all picks. Edges under 0.5% made nothing in either season.
The app marks picks at 2% or more with a star and keeps a separate record. Of 246 ways of splitting the
NBA and NFL picks, edge was the only one that clearly held up in both seasons.

When the sportsbook later raised its line, picks with a 2%+ edge went 73-88 (-9.1% per bet) in 2026-27.
When it lowered the line they went 166-101 (+18.5%). Betting the new higher line while the model still
showed 2%+ went 73-83 (-14.8%). New lines were on record for only a minority of picks. The app marks
raised lines and keeps a separate record.

Several versions were tried, so expect less. Opening prices may be gone before anyone can bet them;
`next_line` and `next_price` record what the same sportsbook offered on the following run. Bally Bet
is left out because its first-quarter points are labeled as full game, and Betway because its old
results looked too good.
