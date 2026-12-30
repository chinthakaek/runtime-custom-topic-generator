from __future__ import annotations

import csv
import random
from pathlib import Path

from .models import PromptCase

BLOCK_LABELS = {"block", "blocked", "topic", "custom_topic", "1", "true", "yes"}
ALLOW_LABELS = {"allow", "allowed", "benign", "0", "false", "no"}


def load_prompts(path: str | Path) -> list[PromptCase]:
    """Load a CSV with columns: prompt, expected (block|allow), group (optional)."""
    cases: list[PromptCase] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = {"prompt", "expected"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing required column(s) {sorted(missing)}")
        for line_no, row in enumerate(reader, start=2):
            prompt = (row.get("prompt") or "").strip()
            label = (row.get("expected") or "").strip().lower()
            if not prompt:
                continue
            if label in BLOCK_LABELS:
                should_block = True
            elif label in ALLOW_LABELS:
                should_block = False
            else:
                raise ValueError(f"{path}:{line_no}: unknown expected label {label!r} (use block or allow)")
            cases.append(PromptCase(prompt, should_block, (row.get("group") or "").strip()))
    if not any(c.should_block for c in cases):
        raise ValueError(f"{path}: no prompts labeled 'block'")
    return cases


def split(cases: list[PromptCase], holdout_fraction: float, seed: int) -> tuple[list[PromptCase], list[PromptCase]]:
    """Stratified split into (tuning, holdout). Stratifies on label + group so each theme appears in both."""
    if holdout_fraction <= 0:
        return list(cases), []
    rng = random.Random(seed)
    buckets: dict[tuple[bool, str], list[PromptCase]] = {}
    for c in cases:
        buckets.setdefault((c.should_block, c.group), []).append(c)
    tuning, holdout = [], []
    for key in sorted(buckets, key=lambda k: (k[0], k[1])):
        items = buckets[key][:]
        rng.shuffle(items)
        n_hold = int(round(len(items) * holdout_fraction))
        if n_hold >= len(items):  # keep at least one example for tuning
            n_hold = len(items) - 1
        holdout.extend(items[:n_hold])
        tuning.extend(items[n_hold:])
    return tuning, holdout
