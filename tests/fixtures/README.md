# Test fixtures

Small recorded samples so tests never need the network.

- `lichess_games.pgn`: 46 real rated blitz games (standard chess, 4,056 plies, played
  2026-09-23 to 2026-11-22), exported on 2026-11-23 from
  `https://lichess.org/api/games/user/{user}` with `max=40&rated=true&perfType=blitz,rapid&clocks=true&evals=false&opening=false`
  for the account then at the top of the lichess blitz leaderboard. The API sent back 46
  games despite `max=40`. Lichess game data is public (CC0). Tests use it wherever they need
  "positions from real games".
