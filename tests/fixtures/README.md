# Test fixtures

Small recorded samples of real responses, so tests never need the network. All were
fetched on 2026-11-23. Lichess game data is public (CC0); chess.com data comes from its
public API.

- `lichess_games.pgn`: 46 real rated blitz games (standard chess, 4,056 plies, played
  2026-09-23 to 2026-11-22) from `https://lichess.org/api/games/user/{user}` with
  `max=40&rated=true&perfType=blitz,rapid&clocks=true&evals=false&opening=false`, for the
  account then at the top of the lichess blitz leaderboard. The API sent back 46 games
  despite `max=40`. Used wherever tests need "positions from real games".
- `lichess_user_games.ndjson`: 3 NDJSON lines from the same endpoint for `alireza2003`
  (`perfType=blitz,rapid,classical`, `clocks=true`, `evals=false`, `sort=dateDesc`).
- `lichess_game_with_analysis.ndjson`: one game exported with `evals=true`, so tests can
  check that the engine `analysis` fields never reach storage.
- `lichess_top10_blitz.json`: `GET /api/player/top/10/blitz`.
- `lichess_users.json`: `POST /api/users` for the candidate elite handles (some closed).
- `lichess_dump_sample.pgn`: 30 games cut from the start of the 2026-10 standard dump:
  12 below the rating floor, 12 human games that pass every filter (4 of them with `%eval`
  comments), 3 high-rated bullet games and 3 games between lichess BOT accounts.
- `chesscom_profile_rpragchess.json`, `chesscom_archives_rpragchess.json` (last 3 archive
  URLs) and `chesscom_archive_rpragchess_2026_10.json` (first 8 games of the month).
