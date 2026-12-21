"""Typed configuration.

``config/default.yaml`` holds every tunable. Extra YAML files can be layered on top, then
``section.key=value`` overrides from the command line. The merged result is turned into the
dataclasses below, with type coercion, unknown-key detection and range checks.

Merging rules: nested sections merge key by key, every other value (including dict-valued
fields like ``data.source_weights``) is replaced wholesale by a later layer. A CLI override
can still address one dict entry, e.g. ``data.source_weights.elite=0.5``.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import re
import types
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Union, get_args, get_origin, get_type_hints

import yaml

from manticore.paths import Paths, check_month, get_paths

if TYPE_CHECKING:
    import torch

DEFAULT_USER_AGENT = "manticore/0.1"
GENERIC_PLAYER = "generic"


class ConfigError(ValueError):
    """An unknown key, a malformed override or a value of the wrong type or range."""


def _bounded(
    default: Any,
    *,
    ge: float | None = None,
    gt: float | None = None,
    le: float | None = None,
    lt: float | None = None,
) -> Any:
    """Dataclass field with numeric bounds, checked after loading."""
    return field(default=default, metadata={"ge": ge, "gt": gt, "le": le, "lt": lt})


@dataclass
class DataConfig:
    min_elo_dump: int = _bounded(2400, ge=0)
    min_base_seconds: int = _bounded(180, ge=0)
    include_bullet: bool = False
    min_plies: int = _bounded(20, ge=0)
    history_plies: int = _bounded(0, ge=0, le=7)
    shard_size: int = _bounded(250_000, ge=1)
    shuffle_buffer: int = _bounded(200_000, ge=0)
    source_weights: dict[str, float] = field(
        default_factory=lambda: {
            "lichess_dump": 0.15,
            "lichess_top": 0.05,
            "elite": 0.10,
            "local_otb": 0.25,
            "local_online": 0.45,
        }
    )
    min_split_games: int = _bounded(200, ge=0)
    skip_plies: int = _bounded(0, ge=0)
    min_train_rating: int = _bounded(0, ge=0)
    decided_weight: float = _bounded(1.0, ge=0)
    decided_material: int = _bounded(5, ge=1)
    prep_workers: int = _bounded(0, ge=0)
    allow_variants: bool = False

    def validate(self) -> None:
        weights = self.source_weights.values()
        if any(w < 0 for w in weights) or sum(weights) <= 0:
            raise ConfigError("data.source_weights must be non-negative with a positive sum")


LICHESS_PERFS = frozenset(
    {"ultraBullet", "bullet", "blitz", "rapid", "classical", "correspondence"}
)


@dataclass
class LichessIngestConfig:
    perf_types: list[str] = field(default_factory=lambda: ["blitz", "rapid", "classical"])
    top_perfs: list[str] = field(default_factory=lambda: ["blitz", "rapid", "classical"])
    top_n: int = _bounded(20, ge=1, le=200)
    top_backfill_games: int = _bounded(500, ge=0)
    elite_backfill_games: int = _bounded(0, ge=0)

    def validate(self) -> None:
        unknown = sorted((set(self.perf_types) | set(self.top_perfs)) - LICHESS_PERFS)
        if unknown:
            raise ConfigError(f"unknown lichess perf type(s): {', '.join(unknown)}")


@dataclass
class ChesscomIngestConfig:
    backfill_months: int = _bounded(0, ge=0)


@dataclass
class DumpIngestConfig:
    months: list[str] = field(default_factory=list)
    max_games: int = _bounded(50_000, ge=0)
    max_gb: float = _bounded(0.0, ge=0)

    def validate(self) -> None:
        for month in self.months:
            try:
                check_month(month)
            except ValueError as exc:
                raise ConfigError(f"ingest.dump.months: {exc}") from None


@dataclass
class LocalIngestConfig:
    min_elo: int = _bounded(2400, ge=0)
    workers: int = _bounded(0, ge=0)


@dataclass
class HttpConfig:
    timeout_s: float = _bounded(60.0, gt=0)
    max_retries: int = _bounded(5, ge=0)
    backoff_s: float = _bounded(60.0, ge=60)
    backoff_max_s: float = _bounded(900.0, ge=60)
    retry_wait_s: float = _bounded(5.0, ge=0)
    min_interval_s: float = _bounded(0.0, ge=0)


@dataclass
class IngestConfig:
    batch_size: int = _bounded(500, ge=1)
    lichess: LichessIngestConfig = field(default_factory=LichessIngestConfig)
    chesscom: ChesscomIngestConfig = field(default_factory=ChesscomIngestConfig)
    dump: DumpIngestConfig = field(default_factory=DumpIngestConfig)
    local: LocalIngestConfig = field(default_factory=LocalIngestConfig)
    http: HttpConfig = field(default_factory=HttpConfig)


@dataclass
class ModelConfig:
    blocks: int = _bounded(10, ge=1)
    filters: int = _bounded(128, ge=1)
    se: bool = True
    se_ratio: int = _bounded(4, ge=1)
    player_embed_dim: int = _bounded(32, ge=1)
    num_players: int = _bounded(16, ge=1, le=65536)
    rating_conditioning: bool = False
    value_rating_diff: bool = False
    moves_left_head: bool = False
    reply_head: bool = False


@dataclass
class TrainConfig:
    batch_size: int = _bounded(512, ge=1)
    lr: float = _bounded(1.0e-3, gt=0)
    finetune_lr: float = _bounded(2.0e-4, gt=0)
    weight_decay: float = _bounded(1.0e-4, ge=0)
    warmup_steps: int = _bounded(1000, ge=0)
    value_weight: float = _bounded(0.5, ge=0)
    label_smoothing: float = _bounded(0.05, ge=0, lt=1)
    grad_clip: float = _bounded(1.0, gt=0)
    checkpoint_every: int = _bounded(2000, ge=1)
    val_every: int = _bounded(2000, ge=1)
    steps: int = _bounded(20_000, ge=1)
    precision: Literal["bf16", "fp32"] = "bf16"
    num_workers: int = _bounded(2, ge=0)
    log_every: int = _bounded(100, ge=1)
    val_positions: int = _bounded(20_000, ge=1)
    player_dropout: float = _bounded(0.1, ge=0, le=1)
    keep_checkpoints: int = _bounded(3, ge=1)
    moves_left_weight: float = _bounded(0.1, ge=0)  # used when model.moves_left_head
    reply_weight: float = _bounded(0.25, ge=0)  # used when model.reply_head
    rating_diff_dropout: float = _bounded(0.2, ge=0, le=1)  # used when model.value_rating_diff
    # extra policy-loss weight for moves from lost, drawn and won games (mover's view)
    policy_result_weights: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    # Stockfish value labels (`manticore label`): a directory under the project, "" = off.
    # When set, training batches come from the labelled positions instead of the shards.
    sf_labels: str = ""
    sf_value_mix: float = _bounded(0.8, ge=0, le=1)  # share of Stockfish WDL in the target
    sf_policy_mix: float = _bounded(0.0, ge=0, le=1)  # teacher share of move target
    sf_holdout_chunks: int = _bounded(1, ge=1)  # label chunks kept out for validation
    sf_val_positions: int = _bounded(20_000, ge=1)

    def validate(self) -> None:
        if self.sf_policy_mix and not self.sf_labels:
            raise ConfigError("train.sf_policy_mix requires train.sf_labels from label --policy")
        w = self.policy_result_weights
        if len(w) != 3 or min(w) < 0 or max(w) <= 0:
            raise ConfigError(
                "train.policy_result_weights must be three non-negative weights (loss, draw, "
                "win), not all zero"
            )


@dataclass
class SearchConfig:
    nodes: int = _bounded(400, ge=1)
    c_puct: float = _bounded(1.2, gt=0)
    fpu_reduction: float = _bounded(0.25, ge=0)
    c_puct_base: float = _bounded(19652.0, gt=0)
    c_puct_factor: float = _bounded(0.0, ge=0)
    policy_temperature: float = _bounded(1.6, gt=0)
    batch: int = _bounded(16, ge=1)
    cache_size: int = _bounded(200_000, ge=0)
    max_tree_nodes: int = _bounded(1_000_000, ge=1)
    move_overhead_ms: int = _bounded(30, ge=0)
    backend: Literal["auto", "torch", "coreml"] = "auto"
    precision: Literal["fp16", "fp32"] = "fp16"
    draw_score: float = _bounded(0.15, ge=0, le=1)
    twofold_draw: bool = True
    syzygy_path: str = "auto"
    native: bool = True
    time_scale: float = _bounded(2.5, gt=0)
    time_hard_factor: float = _bounded(4.0, ge=1)


CYCLE_SOURCES = frozenset({"chesscom", "lichess_elite", "lichess_top", "lichess_dump", "local"})


@dataclass
class CycleConfig:
    """One continuous-learning cycle: ingest, prep, fine-tune on a replay mix, gate."""

    min_new_positions: int = _bounded(200_000, ge=0)
    new_fraction: float = _bounded(0.3, ge=0, le=1)
    keep_checkpoints: int = _bounded(5, ge=1)
    sources: list[str] = field(
        default_factory=lambda: ["chesscom", "lichess_elite", "lichess_top", "lichess_dump"]
    )
    steps: int = _bounded(10_000, ge=1)
    new_epochs: float = _bounded(2.0, gt=0)
    replay_weights: dict[str, float] = field(default_factory=dict)

    def validate(self) -> None:
        unknown = sorted(set(self.sources) - CYCLE_SOURCES)
        if unknown:
            raise ConfigError(f"unknown cycle source(s): {', '.join(unknown)}")
        weights = self.replay_weights.values()
        if self.replay_weights and (any(w < 0 for w in weights) or sum(weights) <= 0):
            raise ConfigError("cycle.replay_weights must be non-negative with a positive sum")


@dataclass
class SPRTConfig:
    elo0: float = 0.0
    elo1: float = 10.0
    alpha: float = _bounded(0.05, gt=0, lt=0.5)
    beta: float = _bounded(0.05, gt=0, lt=0.5)
    max_games: int = _bounded(600, ge=1)
    min_games: int = _bounded(40, ge=0)

    def validate(self) -> None:
        if self.elo1 <= self.elo0:
            raise ConfigError("gate.sprt.elo1 must be greater than gate.sprt.elo0")


@dataclass
class GateConfig:
    max_regression_pp: float = _bounded(0.3, ge=0)
    sprt: SPRTConfig = field(default_factory=SPRTConfig)
    movetime_ms: int = _bounded(200, ge=1)
    max_positions: int = _bounded(0, ge=0)
    smoke_positions: int = _bounded(30, ge=1)
    smoke_nodes: int = _bounded(64, ge=1)
    parity_positions: int = _bounded(256, ge=1)
    parity_tolerance: float = _bounded(1.0e-3, gt=0)


@dataclass
class EvalConfig:
    """Move-match, calibration, matches and the benchmark ladder."""

    max_positions: int = _bounded(0, ge=0)
    search_positions: int = _bounded(2000, ge=0)
    batch_size: int = _bounded(1024, ge=1)
    movetime_ms: int = _bounded(200, ge=1)
    match_games: int = _bounded(20, ge=2)
    match_elo: int = _bounded(2000, ge=0)
    ladder_elos: list[int] = field(default_factory=lambda: [1500, 2000, 2500])
    ladder_games: int = _bounded(20, ge=2)
    opening_min_plies: int = _bounded(8, ge=0)
    opening_max_plies: int = _bounded(12, ge=0)
    max_plies: int = _bounded(400, ge=1)
    resign_cp: int = _bounded(1000, ge=1)
    resign_plies: int = _bounded(8, ge=2)
    draw_cp: int = _bounded(10, ge=0)
    draw_plies: int = _bounded(12, ge=2)
    draw_min_ply: int = _bounded(80, ge=0)

    def validate(self) -> None:
        if self.match_games % 2 or self.ladder_games % 2:
            raise ConfigError("eval.match_games and eval.ladder_games must be even (pairs)")
        if self.opening_min_plies > self.opening_max_plies:
            raise ConfigError("eval.opening_min_plies must not exceed eval.opening_max_plies")
        if not self.ladder_elos:
            raise ConfigError("eval.ladder_elos must list at least one level")


@dataclass
class BenchConfig:
    """The Stockfish WASM build in ``bench/``. Used as a benchmark opponent only."""

    node: str = "node"
    threads: int = _bounded(1, ge=1)
    hash_mb: int = _bounded(16, ge=1)


@dataclass
class BookConfig:
    """Opening book built from the train shards (see :mod:`manticore.engine.book`)."""

    max_ply: int = _bounded(24, ge=1)
    min_games: int = _bounded(50, ge=1)
    min_move_games: int = _bounded(20, ge=1)
    min_share: float = _bounded(0.05, ge=0, le=1)
    prior_games: float = _bounded(100.0, ge=0)
    margin: float = _bounded(0.0, ge=0)
    min_rating: int = _bounded(0, ge=0)


@dataclass
class Config:
    seed: int = _bounded(1234, ge=0)
    device: Literal["auto", "mps", "cuda", "cpu"] = "auto"
    data: DataConfig = field(default_factory=DataConfig)
    ingest: IngestConfig = field(default_factory=IngestConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    cycle: CycleConfig = field(default_factory=CycleConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    bench: BenchConfig = field(default_factory=BenchConfig)
    book: BookConfig = field(default_factory=BookConfig)


def config_for_model(cfg: Config, shape: Mapping[str, Any]) -> Config:
    """Use a saved network's architecture and preserve the requested training settings."""
    model = build(ModelConfig, {k: v for k, v in shape.items() if k != "history_plies"})
    data = dataclasses.replace(cfg.data, history_plies=shape["history_plies"])
    return dataclasses.replace(cfg, model=model, data=data)


def load_config(
    path: Path | None = None,
    extra_files: Iterable[Path | str] = (),
    overrides: Iterable[str] = (),
    paths: Paths | None = None,
) -> Config:
    """Load the default YAML, layer ``extra_files`` and ``overrides`` on top, and validate.

    ``overrides`` are ``dotted.key=value`` strings; values are parsed as YAML scalars, so
    ``true``, ``1e-3``, ``[1, 2]`` and ``{elite: 1.0}`` all work.
    """
    paths = paths or get_paths()
    raw = _read_yaml(path or paths.default_config)
    for extra in extra_files:
        raw = _merge(raw, _read_yaml(Path(extra)), Config, "")
    for item in overrides:
        raw = _apply_override(raw, item)
    return build(Config, raw)


def build(cls: type, raw: Any, where: str = "") -> Any:
    """Build dataclass ``cls`` from a plain mapping, coercing and validating every field."""
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{where or 'config'} must be a mapping, got {type(raw).__name__}")
    hints = get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(str(k) for k in raw if k not in known)
    if unknown:
        raise ConfigError(f"unknown key(s) in {where or 'config'}: {', '.join(unknown)}")
    obj = cls(**{k: _coerce(v, hints[k], _join(where, k)) for k, v in raw.items()})
    _check_bounds(obj, where)
    if hasattr(obj, "validate"):
        obj.validate()
    return obj


def to_dict(cfg: Any) -> dict[str, Any]:
    """Plain nested dict of a config dataclass (safe for YAML/JSON and checkpoints)."""
    return dataclasses.asdict(cfg)


def dump_yaml(cfg: Any) -> str:
    """Render a config dataclass as YAML, keeping field order."""
    return yaml.safe_dump(to_dict(cfg), sort_keys=False)


def config_hash(cfg: Config, *sections: str) -> str:
    """Short stable hash of the whole config, or of only the named top-level sections."""
    full = to_dict(cfg)
    if sections:
        missing = [s for s in sections if s not in full]
        if missing:
            raise ConfigError(f"unknown config section(s): {', '.join(missing)}")
        full = {s: full[s] for s in sections}
    blob = json.dumps(full, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def resolve_device(name: str = "auto") -> torch.device:
    """Map the ``device`` setting to a torch device. ``auto`` prefers MPS, then CUDA, then CPU."""
    import torch

    if name == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ConfigError("device=mps was requested but MPS is not available")
    if name == "cuda" and not torch.cuda.is_available():
        raise ConfigError("device=cuda was requested but CUDA is not available")
    if name not in ("mps", "cuda", "cpu"):
        raise ConfigError(f"unknown device {name!r}")
    return torch.device(name)


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {path}") from None
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping at the top level")
    return data


def _merge(base: Mapping[str, Any], over: Mapping[str, Any], cls: type, where: str) -> dict:
    """Merge ``over`` into ``base``: dataclass sections recurse, everything else is replaced."""
    hints = get_type_hints(cls)
    out = dict(base)
    for key, value in over.items():
        if key not in hints:
            raise ConfigError(f"unknown key {_join(where, str(key))!r}")
        tp = hints[key]
        if dataclasses.is_dataclass(tp) and isinstance(value, Mapping):
            current = out.get(key)
            base_section = current if isinstance(current, Mapping) else {}
            out[key] = _merge(base_section, value, tp, _join(where, key))
        else:
            out[key] = copy.deepcopy(value)
    return out


def _apply_override(raw: Mapping[str, Any], item: str) -> dict:
    """Apply one ``dotted.key=value`` override to a raw config mapping."""
    key, sep, text = item.partition("=")
    key = key.strip()
    if not sep or not key:
        raise ConfigError(f"override {item!r} is not of the form KEY=VALUE")
    value = _parse_value(text)
    parts = key.split(".")
    out = copy.deepcopy(dict(raw))
    node: dict[str, Any] = out
    cls: type = Config
    for i, part in enumerate(parts):
        hints = get_type_hints(cls)
        so_far = ".".join(parts[: i + 1])
        if part not in hints:
            raise ConfigError(f"unknown key {so_far!r} in override {item!r}")
        tp = hints[part]
        remaining = len(parts) - i - 1
        if remaining == 0:
            node[part] = value
            return out
        if dataclasses.is_dataclass(tp):
            child = node.get(part)
            node[part] = dict(child) if isinstance(child, Mapping) else {}
            node, cls = node[part], tp
            continue
        if get_origin(tp) is dict and remaining == 1:
            current = node.get(part)
            entries = dict(current) if isinstance(current, Mapping) else {}
            entries[parts[-1]] = value
            node[part] = entries
            return out
        raise ConfigError(f"{so_far!r} has no sub-keys (override {item!r})")
    return out


def _parse_value(text: str) -> Any:
    text = text.strip()
    try:
        return yaml.safe_load(text) if text else None
    except yaml.YAMLError:
        return text


def _join(where: str, key: str) -> str:
    return f"{where}.{key}" if where else key


def _coerce(value: Any, tp: Any, where: str) -> Any:
    """Coerce a YAML value to the annotated type, raising ConfigError with the key path."""
    origin, args = get_origin(tp), get_args(tp)
    if dataclasses.is_dataclass(tp):
        return build(tp, value, where)
    if origin in (Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        inner = [a for a in args if a is not type(None)]
        if len(inner) != 1:
            raise ConfigError(f"{where}: unsupported union type {tp!r}")
        return _coerce(value, inner[0], where)
    if origin is Literal:
        if value in args:
            return value
        choices = ", ".join(map(str, args))
        raise ConfigError(f"{where} must be one of {choices}; got {value!r}")
    if origin is list:
        if not isinstance(value, list):
            raise ConfigError(f"{where} must be a list, got {value!r}")
        return [_coerce(v, args[0], f"{where}[{i}]") for i, v in enumerate(value)]
    if origin is dict:
        if not isinstance(value, Mapping):
            raise ConfigError(f"{where} must be a mapping, got {value!r}")
        key_type, value_type = args
        return {
            _coerce(k, key_type, where): _coerce(v, value_type, f"{where}.{k}")
            for k, v in value.items()
        }
    if tp is bool:
        return _to_bool(value, where)
    if tp is int:
        return _to_int(value, where)
    if tp is float:
        return _to_float(value, where)
    if tp is str:
        if isinstance(value, str):
            return value
        if isinstance(value, int | float) and not isinstance(value, bool):
            return str(value)
        raise ConfigError(f"{where} must be a string, got {value!r}")
    raise ConfigError(f"{where}: unsupported field type {tp!r}")


def _to_bool(value: Any, where: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "yes", "on", "1"):
            return True
        if lowered in ("false", "no", "off", "0"):
            return False
    raise ConfigError(f"{where} must be a boolean, got {value!r}")


def _to_int(value: Any, where: str) -> int:
    if isinstance(value, bool):
        raise ConfigError(f"{where} must be an integer, got {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value.strip().replace("_", ""))
        except ValueError:
            try:
                value = float(value)
            except ValueError:
                raise ConfigError(f"{where} must be an integer, got {value!r}") from None
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise ConfigError(f"{where} must be an integer, got {value!r}")


def _to_float(value: Any, where: str) -> float:
    # PyYAML reads "1e-3" (no dot, no exponent sign) as a string, so strings are accepted here.
    if isinstance(value, bool):
        raise ConfigError(f"{where} must be a number, got {value!r}")
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip().replace("_", ""))
        except ValueError:
            pass
    raise ConfigError(f"{where} must be a number, got {value!r}")


def _check_bounds(obj: Any, where: str) -> None:
    for f in dataclasses.fields(obj):
        if not f.metadata:
            continue
        value = getattr(obj, f.name)
        name = _join(where, f.name)
        ge, gt, le, lt = (f.metadata.get(k) for k in ("ge", "gt", "le", "lt"))
        if ge is not None and not value >= ge:
            raise ConfigError(f"{name} must be >= {ge}, got {value}")
        if gt is not None and not value > gt:
            raise ConfigError(f"{name} must be > {gt}, got {value}")
        if le is not None and not value <= le:
            raise ConfigError(f"{name} must be <= {le}, got {value}")
        if lt is not None and not value < lt:
            raise ConfigError(f"{name} must be < {lt}, got {value}")


@dataclass(frozen=True)
class EnvSettings:
    """Values that come from the environment or ``.env`` rather than YAML."""

    user_agent: str = DEFAULT_USER_AGENT
    lichess_token: str | None = field(default=None, repr=False)


def read_dotenv(path: Path) -> dict[str, str]:
    """Parse a ``.env`` file of ``KEY=VALUE`` lines. A missing file gives an empty dict."""
    values: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return values
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = line.removeprefix("export ").strip()
        key, sep, value = line.partition("=")
        if not sep:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def load_env(paths: Paths | None = None, environ: Mapping[str, str] | None = None) -> EnvSettings:
    """Read ``MANTICORE_USER_AGENT`` and ``LICHESS_TOKEN``; real env vars win over ``.env``."""
    paths = paths or get_paths()
    values = read_dotenv(paths.env_file)
    values.update(os.environ if environ is None else environ)
    user_agent = values.get("MANTICORE_USER_AGENT", "").strip() or DEFAULT_USER_AGENT
    token = values.get("LICHESS_TOKEN", "").strip() or None
    return EnvSettings(user_agent=user_agent, lichess_token=token)


_PLAYER_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")


@dataclass
class Account:
    """One platform account. Stays unverified until its profile has been checked."""

    platform: Literal["lichess", "chesscom", "otb", "fide"]
    handle: str
    verified: bool = False
    note: str = ""

    def validate(self) -> None:
        if not self.handle.strip():
            raise ConfigError("account handle must not be empty")


@dataclass
class Player:
    """An elite player. ``index`` is the numeric id stored in shards and fed to the embedding."""

    player_id: str
    index: int
    name: str
    accounts: list[Account] = field(default_factory=list)

    def validate(self) -> None:
        if not _PLAYER_ID_RE.match(self.player_id) or self.player_id == GENERIC_PLAYER:
            raise ConfigError(f"invalid player_id {self.player_id!r}")
        if not 1 <= self.index <= 65535:
            raise ConfigError(f"player {self.player_id}: index must be in 1..65535 (0 is generic)")

    def handles(self, platform: str, verified_only: bool = True) -> list[str]:
        """Handles on ``platform``, by default only those that passed verification."""
        return [
            a.handle
            for a in self.accounts
            if a.platform == platform and (a.verified or not verified_only)
        ]


def load_players(path: Path | None = None, paths: Paths | None = None) -> list[Player]:
    """Load ``config/players.yaml`` and check ids, indices and handles are unique."""
    path = path or (paths or get_paths()).players_config
    raw = _read_yaml(path)
    unknown = sorted(set(raw) - {"players"})
    if unknown:
        raise ConfigError(f"unknown key(s) in {path.name}: {', '.join(unknown)}")
    items = raw.get("players") or []
    if not isinstance(items, list):
        raise ConfigError(f"{path.name}: 'players' must be a list")
    players = [build(Player, item, f"players[{i}]") for i, item in enumerate(items)]
    seen_ids: set[str] = set()
    seen_indices: set[int] = set()
    seen_handles: dict[tuple[str, str], str] = {}
    for p in players:
        if p.player_id in seen_ids:
            raise ConfigError(f"duplicate player_id {p.player_id!r}")
        if p.index in seen_indices:
            raise ConfigError(f"duplicate player index {p.index} ({p.player_id})")
        seen_ids.add(p.player_id)
        seen_indices.add(p.index)
        for a in p.accounts:
            key = (a.platform, a.handle.lower())
            if key in seen_handles:
                raise ConfigError(
                    f"{a.platform} handle {a.handle!r} listed for both "
                    f"{seen_handles[key]} and {p.player_id}"
                )
            seen_handles[key] = p.player_id
    return players
