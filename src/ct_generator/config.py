from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv


class ConfigError(ValueError):
    pass


@dataclass
class LoopConfig:
    max_iterations: int = 8
    patience: int = 3
    metric: str = "accuracy"    # 'accuracy' = correct / all prompts; 'balanced' = average of block % and benign %
    judge: str = "overall"       # 'overall' = any detection blocks counts; 'topic' = custom topics only
    target_score: float = 0.9   # stop early once the score reaches this
    min_score: float = 0.85     # final report marks the run PASS at or above this, FAIL below
    max_topics: int = 4
    start_topics: int = 1       # staged escalation: begin with this many topics
    escalation_margin: int = 1  # a larger topic set must get this many more prompts right to win
    holdout_fraction: float = 0.0  # >0 hides a share of prompts from the LLM to test generalisation
    seed: int = 42
    settle_seconds: float = 15


@dataclass
class Limits:
    topic_name_max: int = 100
    description_max: int = 250


@dataclass
class ScanConfig:
    concurrency: int = 5
    api_key: str = ""
    api_endpoint: str | None = None


@dataclass
class ManagementConfig:
    base_url: str = "https://api.sase.paloaltonetworks.com/aisec"
    token_url: str = "https://auth.apps.paloaltonetworks.com/oauth2/access_token"
    topic_action: str = "block"
    model_protection_name: str = "topic-guardrails"
    workspace_id: str = ""  # optional AIRS workspace, "ws_..." identifier (sent as x-workspace-id)
    client_id: str = ""
    client_secret: str = ""
    tsg_id: str = ""


@dataclass
class LLMConfig:
    base_url: str = ""
    model: str = ""
    temperature: float | None = None  # None = model default (required by some reasoning models)
    max_failures_shown: int = 0  # 0 = the LLM sees every prompt and result; >0 caps each list (huge sets)
    extra_headers: dict[str, str] = field(default_factory=dict)
    api_key: str = ""


@dataclass
class Config:
    profile_name: str
    prompts_file: Path
    output_dir: Path
    loop: LoopConfig
    limits: Limits
    scan: ScanConfig
    management: ManagementConfig
    llm: LLMConfig


def _section(cls, data: dict | None):
    data = data or {}
    known = {f for f in cls.__dataclass_fields__}
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"Unknown keys in {cls.__name__}: {sorted(unknown)}")
    return cls(**data)


ALL_CREDENTIALS = frozenset({"management", "scan", "llm"})


def load_config(
    path: str | Path,
    env_file: str | Path | None = ".env",
    required: frozenset[str] = ALL_CREDENTIALS,
) -> Config:
    if env_file and Path(env_file).exists():
        load_dotenv(env_file)
    raw = yaml.safe_load(Path(path).read_text()) or {}

    cfg = Config(
        profile_name=raw.get("profile_name", ""),
        prompts_file=Path(raw.get("prompts_file", "data/sample_prompts.csv")),
        output_dir=Path(raw.get("output_dir", "runs")),
        loop=_section(LoopConfig, raw.get("loop")),
        limits=_section(Limits, raw.get("limits")),
        scan=_section(ScanConfig, raw.get("scan")),
        management=_section(ManagementConfig, raw.get("management")),
        llm=_section(LLMConfig, raw.get("llm")),
    )

    cfg.management.client_id = os.getenv("PANW_CLIENT_ID", "")
    cfg.management.client_secret = os.getenv("PANW_CLIENT_SECRET", "")
    cfg.management.tsg_id = os.getenv("PANW_TSG_ID", "")
    cfg.scan.api_key = os.getenv("PANW_AI_SEC_API_KEY", "")
    cfg.scan.api_endpoint = os.getenv("PANW_AI_SEC_API_ENDPOINT") or None
    cfg.llm.api_key = os.getenv("LLM_API_KEY", "")

    validate(cfg, required=required)
    return cfg


def validate(cfg: Config, *, required: frozenset[str] = ALL_CREDENTIALS) -> None:
    problems = []
    if not cfg.profile_name:
        problems.append("profile_name is required")
    if not cfg.prompts_file.exists():
        problems.append(f"prompts_file not found: {cfg.prompts_file}")
    if not 1 <= cfg.loop.max_iterations <= 50:
        problems.append("loop.max_iterations must be between 1 and 50")
    if not 1 <= cfg.loop.max_topics <= 20:
        problems.append("loop.max_topics must be between 1 and 20 (AIRS profile limit)")
    if cfg.loop.metric not in ("accuracy", "balanced"):
        problems.append("loop.metric must be 'accuracy' or 'balanced'")
    if cfg.loop.judge not in ("overall", "topic"):
        problems.append("loop.judge must be 'overall' or 'topic'")
    if not (0 < cfg.loop.min_score <= cfg.loop.target_score <= 1):
        problems.append("need 0 < loop.min_score <= loop.target_score <= 1")
    if not 1 <= cfg.loop.start_topics:
        problems.append("loop.start_topics must be at least 1")
    if cfg.loop.escalation_margin < 0:
        problems.append("loop.escalation_margin must be >= 0")
    if not 0 <= cfg.loop.holdout_fraction < 1:
        problems.append("loop.holdout_fraction must be in [0, 1)")
    if cfg.limits.topic_name_max > 100 or cfg.limits.description_max > 250:
        problems.append("limits cannot exceed AIRS maximums (name 100, description 250)")
    # Strict pattern: the value is also used in a state file name (runs/managed_topics_<id>.json).
    if cfg.management.workspace_id and not re.fullmatch(r"ws_[A-Za-z0-9_-]{1,120}", cfg.management.workspace_id):
        problems.append("management.workspace_id must be the workspace identifier starting with 'ws_' "
                        "(the UUID is not accepted by the API)")
    if cfg.management.topic_action not in ("block", "allow"):
        problems.append("management.topic_action must be 'block' or 'allow'")
    if not cfg.llm.base_url or not cfg.llm.model:
        problems.append("llm.base_url and llm.model are required")
    for group, env, value in [
        ("management", "PANW_CLIENT_ID", cfg.management.client_id),
        ("management", "PANW_CLIENT_SECRET", cfg.management.client_secret),
        ("management", "PANW_TSG_ID", cfg.management.tsg_id),
        ("scan", "PANW_AI_SEC_API_KEY", cfg.scan.api_key),
        ("llm", "LLM_API_KEY", cfg.llm.api_key),
    ]:
        if group in required and not value:
            problems.append(f"environment variable {env} is not set")
    if problems:
        raise ConfigError("Invalid configuration:\n  - " + "\n  - ".join(problems))
