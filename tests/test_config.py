"""Config loading, layering, coercion and validation; .env and players.yaml."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from manticore.config import (
    Account,
    Config,
    ConfigError,
    EnvSettings,
    Player,
    config_hash,
    load_config,
    load_env,
    load_players,
    resolve_device,
    to_dict,
)
from manticore.paths import Paths, get_paths

# Section 14 of BUILD_PROMPT.md, verbatim.
SPEC_DEFAULTS = yaml.safe_load(
    """
seed: 1234
device: auto
data:
  min_elo_dump: 2400
  min_base_seconds: 180
  include_bullet: false
  min_plies: 20
  history_plies: 0
  shard_size: 250000
  shuffle_buffer: 200000
  source_weights: {lichess_dump: 0.6, elite: 0.3, lichess_top: 0.1}
model: {blocks: 10, filters: 128, se: true, player_embed_dim: 32, rating_conditioning: false}
train:
  batch_size: 512
  lr: 1.0e-3
  finetune_lr: 2.0e-4
  weight_decay: 1.0e-4
  warmup_steps: 1000
  value_weight: 0.5
  label_smoothing: 0.05
  grad_clip: 1.0
  checkpoint_every: 2000
  val_every: 2000
search: {nodes: 400, c_puct: 2.0, fpu_reduction: 0.25, batch: 32}
cycle: {min_new_positions: 200000, new_fraction: 0.3, keep_checkpoints: 5}
gate: {max_regression_pp: 0.3, sprt: {elo0: 0, elo1: 10, alpha: 0.05, beta: 0.05, max_games: 600},
       movetime_ms: 200}
"""
)


def _flatten(d: dict, prefix: str = "") -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flatten(value, f"{name}."))
        else:
            out[name] = value
    return out


# Deliberate departures from section 14, explained in the phase reports: the spec's
# weights predate the imported master-game databases, which are now most of the data.
SPEC_DEVIATIONS = {
    "data.source_weights.lichess_dump",
    "data.source_weights.elite",
    "data.source_weights.lichess_top",
    # tuned by A/B matches at 200 ms/move (2026-11-28): 1.2 with policy_temperature 1.6
    "search.c_puct",
    # 2026-12-01: with float16 on the Neural Engine the tree walk is the bottleneck, so
    # smaller batches cost no speed; 16 beat 32 by 26 Elo in 200 games at 200 ms/move
    "search.batch",
}


def test_defaults_match_the_build_spec() -> None:
    actual = _flatten(to_dict(load_config()))
    for key, expected in _flatten(SPEC_DEFAULTS).items():
        assert key in actual, f"{key} missing from config"
        if key in SPEC_DEVIATIONS:
            continue
        assert actual[key] == expected, f"{key}: {actual[key]!r} != {expected!r}"


def test_default_source_weights_cover_every_shard_source() -> None:
    from manticore.prep.shards import SHARD_SOURCES

    weights = load_config().data.source_weights
    assert set(weights) == set(SHARD_SOURCES)
    assert sum(weights.values()) == pytest.approx(1.0)


def test_default_yaml_is_complete_and_agrees_with_dataclasses() -> None:
    raw = yaml.safe_load(get_paths().default_config.read_text(encoding="utf-8"))
    dataclass_defaults = to_dict(Config())
    assert set(_flatten(raw)) == set(_flatten(dataclass_defaults))
    assert to_dict(load_config()) == dataclass_defaults


def test_cli_overrides_are_coerced_to_field_types() -> None:
    cfg = load_config(
        overrides=[
            "train.batch_size=256",
            "train.lr=5e-4",
            "model.se=false",
            "gate.sprt.max_games=100",
            "gate.sprt.elo1=5",
            "device=cpu",
            "data.shard_size=2.5e5",
        ]
    )
    assert cfg.train.batch_size == 256 and isinstance(cfg.train.batch_size, int)
    assert cfg.train.lr == pytest.approx(5e-4) and isinstance(cfg.train.lr, float)
    assert cfg.model.se is False
    assert cfg.gate.sprt.max_games == 100
    assert cfg.gate.sprt.elo1 == 5.0 and isinstance(cfg.gate.sprt.elo1, float)
    assert cfg.device == "cpu"
    assert cfg.data.shard_size == 250_000


def test_override_sets_one_dict_entry_or_replaces_the_dict() -> None:
    one = load_config(overrides=["data.source_weights.elite=0.5"])
    expected = dict(load_config().data.source_weights, elite=0.5)
    assert one.data.source_weights == expected
    whole = load_config(overrides=["data.source_weights={elite: 1}"])
    assert whole.data.source_weights == {"elite": 1.0}


def test_later_overrides_win() -> None:
    assert load_config(overrides=["search.nodes=10", "search.nodes=20"]).search.nodes == 20


@pytest.mark.parametrize(
    "override, message",
    [
        ("train.batchsize=1", "unknown key"),
        ("training.lr=1", "unknown key"),
        ("train.lr", "KEY=VALUE"),
        ("=3", "KEY=VALUE"),
        ("train.batch_size=abc", "integer"),
        ("train.batch_size=true", "integer"),
        ("train.batch_size=1.5", "integer"),
        ("model.se=maybe", "boolean"),
        ("search.nodes=0", ">= 1"),
        ("data.history_plies=8", "<= 7"),
        ("cycle.new_fraction=1.5", "<= 1"),
        ("train.label_smoothing=1", "< 1"),
        ("train.lr=0", "> 0"),
        ("device=gpu", "one of"),
        ("data.source_weights={elite: -1}", "source_weights"),
        ("gate.sprt.elo1=-5", "elo1"),
        ("search.nodes.x=1", "no sub-keys"),
        ("data=5", "mapping"),
    ],
)
def test_bad_overrides_are_rejected(override: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_config(overrides=[override])


def test_extra_file_merges_sections_and_replaces_dict_values(tmp_path: Path) -> None:
    extra = tmp_path / "local.yaml"
    extra.write_text("train:\n  batch_size: 128\ndata:\n  source_weights: {elite: 1.0}\n")
    cfg = load_config(extra_files=[extra])
    assert cfg.train.batch_size == 128
    assert cfg.train.lr == pytest.approx(1e-3)
    assert cfg.data.source_weights == {"elite": 1.0}
    assert cfg.data.min_elo_dump == 2400


def test_overrides_apply_after_extra_files(tmp_path: Path) -> None:
    extra = tmp_path / "local.yaml"
    extra.write_text("search: {nodes: 50}\n")
    cfg = load_config(extra_files=[extra], overrides=["search.nodes=60"])
    assert cfg.search.nodes == 60


@pytest.mark.parametrize(
    "body, message",
    [
        ("train: {batchsize: 1}\n", "unknown key"),
        ("search: [1, 2\n", "invalid YAML"),
        ("- just\n- a list\n", "mapping"),
    ],
)
def test_bad_extra_files_are_rejected(tmp_path: Path, body: str, message: str) -> None:
    extra = tmp_path / "bad.yaml"
    extra.write_text(body)
    with pytest.raises(ConfigError, match=message):
        load_config(extra_files=[extra])


def test_missing_config_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(extra_files=[tmp_path / "nope.yaml"])


def test_config_hash_is_stable_and_can_be_scoped() -> None:
    base = load_config()
    assert config_hash(base) == config_hash(load_config())
    changed = load_config(overrides=["train.lr=5e-4"])
    assert config_hash(changed) != config_hash(base)
    assert config_hash(changed, "data") == config_hash(base, "data")
    with pytest.raises(ConfigError):
        config_hash(base, "nope")


def test_resolve_device() -> None:
    import torch

    assert resolve_device("cpu").type == "cpu"
    if torch.backends.mps.is_available():
        expected = "mps"
    elif torch.cuda.is_available():
        expected = "cuda"
    else:
        expected = "cpu"
    assert resolve_device("auto").type == expected
    with pytest.raises(ConfigError):
        resolve_device("tpu")


def test_env_defaults_without_dotenv(tmp_path: Path) -> None:
    env = load_env(Paths(tmp_path), environ={})
    assert env.user_agent == "manticore/0.1"
    assert env.lichess_token is None


def test_dotenv_is_read_and_real_env_wins(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        "# comment\n"
        'export MANTICORE_USER_AGENT="research-bot/1.0"\n'
        "LICHESS_TOKEN=lip_abc\n"
        "\n"
        "NOT A PAIR\n"
    )
    env = load_env(Paths(tmp_path), environ={})
    assert env.user_agent == "research-bot/1.0"
    assert env.lichess_token == "lip_abc"
    env = load_env(Paths(tmp_path), environ={"LICHESS_TOKEN": "lip_override"})
    assert env.lichess_token == "lip_override"


def test_empty_values_fall_back_to_defaults(tmp_path: Path) -> None:
    env = load_env(Paths(tmp_path), environ={"MANTICORE_USER_AGENT": " ", "LICHESS_TOKEN": ""})
    assert env.user_agent == "manticore/0.1"
    assert env.lichess_token is None


def test_token_never_appears_in_repr() -> None:
    assert "lip_secret" not in repr(EnvSettings(lichess_token="lip_secret"))


def test_env_example_lists_the_variables() -> None:
    text = (get_paths().root / ".env.example").read_text(encoding="utf-8")
    assert "MANTICORE_USER_AGENT=" in text
    assert "LICHESS_TOKEN=" in text


def test_players_file_loads() -> None:
    players = load_players()
    assert [p.player_id for p in players] == [
        "carlsen",
        "nakamura",
        "caruana",
        "praggnanandhaa",
        "firouzja",
    ]
    assert sorted(p.index for p in players) == [1, 2, 3, 4, 5]
    assert all(p.accounts for p in players)


def test_handles_respect_verification() -> None:
    player = Player(
        player_id="x",
        index=9,
        name="X",
        accounts=[
            Account("lichess", "a", verified=True),
            Account("lichess", "b"),
            Account("chesscom", "c", verified=True),
        ],
    )
    assert player.handles("lichess") == ["a"]
    assert player.handles("lichess", verified_only=False) == ["a", "b"]
    assert player.handles("chesscom") == ["c"]


_GOOD = "  - {player_id: a, index: 1, name: A, accounts: [{platform: lichess, handle: aa}]}\n"


@pytest.mark.parametrize(
    "extra, message",
    [
        ("  - {player_id: a, index: 2, name: B}\n", "duplicate player_id"),
        ("  - {player_id: b, index: 1, name: B}\n", "duplicate player index"),
        ("  - {player_id: b, index: 0, name: B}\n", "index must be"),
        ("  - {player_id: generic, index: 2, name: G}\n", "invalid player_id"),
        ("  - {player_id: Bad-Id, index: 2, name: B}\n", "invalid player_id"),
        (
            "  - {player_id: b, index: 2, name: B, accounts: [{platform: lichess, handle: AA}]}\n",
            "listed for both",
        ),
        (
            "  - {player_id: b, index: 2, name: B, accounts: [{platform: fics, handle: x}]}\n",
            "one of",
        ),
        ("  - {player_id: b, index: 2, name: B, rating: 2800}\n", "unknown key"),
    ],
)
def test_bad_players_files_are_rejected(tmp_path: Path, extra: str, message: str) -> None:
    path = tmp_path / "players.yaml"
    path.write_text("players:\n" + _GOOD + extra)
    with pytest.raises(ConfigError, match=message):
        load_players(path)
