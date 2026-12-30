"""The bounded tune -> apply -> scan -> score loop, with staged escalation of the topic count."""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

from .config import Config, ConfigError
from .evaluator import Metrics, evaluate, is_better
from .mgmt import MgmtError
from .models import PromptCase, ScanOutcome, Topic
from .profile import apply_topics
from .report import write_report
from .scanner import PromptScanner
from .topics import TopicManager
from .tuner import (Attempt, ChatFn, TunerError, TuningContext, build_messages, propose, to_ascii,
                    validate_topics)

log = logging.getLogger(__name__)

MAX_LLM_FAILURES = 2  # consecutive iterations where the LLM gave no valid topics -> stop
MAX_API_REJECTIONS = 2  # per iteration: AIRS rejected a topic set (400) -> LLM gets the error and retries


class ProfileApi(Protocol):
    def get_profile_by_name(self, name: str) -> dict: ...
    def update_profile(self, profile: dict) -> dict: ...


@dataclass
class Best:
    iteration: int
    topics: list[Topic]
    metrics: Metrics
    tuning_out: list[ScanOutcome]
    holdout_out: list[ScanOutcome]
    holdout_summary: dict | None


@dataclass
class RunResult:
    stop_reason: str
    iterations: int
    best_iteration: int | None = None
    best_topics: list[Topic] = field(default_factory=list)
    best_tuning: dict | None = None
    best_holdout: dict | None = None
    final_tuning: dict | None = None
    final_holdout: dict | None = None
    final_score: float | None = None
    passed: bool | None = None
    report: str | None = None


def _write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, default=lambda o: o.__dict__))


def load_seed_topics(path: str | Path) -> list[Topic]:
    """Topics to start a run from. Accepts a previous run directory (its best set: result.json, or the
    highest-scoring iteration in iterations.jsonl if the run never finished), a result.json, or a JSON file
    holding a list of {name, description} or {"topics": [...]}."""
    path = Path(path)
    items = None
    if path.is_dir():
        if (path / "result.json").exists():
            path = path / "result.json"
        elif (path / "iterations.jsonl").exists():
            rows = [json.loads(line) for line in (path / "iterations.jsonl").read_text().splitlines() if line.strip()]
            rows = [r for r in rows if r.get("topics") and r.get("tuning")]
            if rows:
                items = max(rows, key=lambda r: (r["tuning"]["score"], -len(r["topics"])))["topics"]
        else:
            raise ConfigError(f"--seed-from: {path} has no result.json or iterations.jsonl")
    if items is None:
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            raise ConfigError(f"--seed-from: cannot read {path}: {exc}") from exc
        items = data
        if isinstance(data, dict):
            items = data.get("best_topics") or data.get("topics")
    if not isinstance(items, list) or not items:
        raise ConfigError(f"--seed-from: no topics found in {path}")
    try:
        return [Topic(to_ascii(str(t["name"])), to_ascii(str(t["description"]))) for t in items]
    except (KeyError, TypeError) as exc:
        raise ConfigError(f"--seed-from: each topic needs 'name' and 'description' ({path})") from exc


def _outcome_dicts(outcomes: list[ScanOutcome], only_failures: bool, judge: str = "topic") -> list[dict]:
    return [
        {"prompt": o.case.prompt, "group": o.case.group, "expected": "block" if o.case.should_block else "allow",
         "matched_topics": o.blocked_topics, "other_detections": o.other_detections, "verdict": o.verdict,
         "error": o.error}
        for o in outcomes if not (only_failures and o.correct_for(judge))
    ]


class Tuner:
    def __init__(self, cfg: Config, profiles: ProfileApi, topics: TopicManager, scanner: PromptScanner,
                 chat: ChatFn, run_dir: Path, sleep: Callable[[float], None] = time.sleep):
        self.cfg = cfg
        self.profiles = profiles
        self.topics = topics
        self.scanner = scanner
        self.chat = chat
        self.run_dir = run_dir
        self.sleep = sleep
        self.last_refs: list[dict] = []

    def _apply(self, topics: list[Topic]) -> None:
        refs = self.topics.sync(topics)
        current = self.profiles.get_profile_by_name(self.cfg.profile_name)
        updated = apply_topics(current, refs, self.cfg.management.topic_action,
                               self.cfg.management.model_protection_name)
        self.profiles.update_profile(updated)
        self.last_refs = refs

    def _propose_and_apply(self, messages: list[dict], ctx: TuningContext,
                           iteration: int) -> tuple[list[Topic] | None, str | None]:
        """Ask the LLM for topics and apply them. If AIRS rejects the set (HTTP 400), send the API's message back
        to the LLM and retry, up to MAX_API_REJECTIONS times. Returns (proposal, stop_reason)."""
        msgs = list(messages)
        for attempt in range(MAX_API_REJECTIONS + 1):
            try:
                proposal = propose(self.chat, msgs, ctx)
            except TunerError as exc:
                return None, f"LLM failed: {exc}"
            try:
                self._apply(proposal)
                return proposal, None
            except MgmtError as exc:
                with open(self.run_dir / "rejected.jsonl", "a") as f:
                    f.write(json.dumps({
                        "iteration": iteration, "attempt": attempt + 1, "error": str(exc), "status": exc.status,
                        "topics": [{**t.__dict__, "chars": len(t.description),
                                    "utf8_bytes": len(t.description.encode("utf-8"))} for t in proposal],
                    }) + "\n")
                if exc.status != 400 or attempt == MAX_API_REJECTIONS:
                    return None, f"management API error: {exc}"
                log.warning("AIRS rejected the topic set (attempt %d/%d): %s", attempt + 1, MAX_API_REJECTIONS, exc)
                msgs += [
                    {"role": "assistant", "content": json.dumps({"topics": [t.__dict__ for t in proposal]})},
                    {"role": "user", "content": f"The AIRS API rejected this topic set: {exc}. Fix it (keep every "
                                                f"description well under {ctx.description_max} characters, plain "
                                                "ASCII only) and return corrected JSON only."},
                ]
        return None, "management API error"

    def _settle(self) -> None:
        if self.cfg.loop.settle_seconds:
            self.sleep(self.cfg.loop.settle_seconds)

    def run(self, tuning: list[PromptCase], holdout: list[PromptCase],
            seed_topics: list[Topic] | None = None) -> RunResult:
        """seed_topics: a known topic set (e.g. a previous run's best) applied as-is in iteration 1, with no LLM
        call. It is re-scanned, so the baseline is measured now, and the LLM refines from there."""
        lc = self.cfg.loop
        cap = max(1, min(lc.start_topics, lc.max_topics))
        ctx = TuningContext(
            max_topics=cap,
            name_max=self.cfg.limits.topic_name_max,
            description_max=self.cfg.limits.description_max,
            reserved_names=self.topics.reserved_names(),
            action=self.cfg.management.topic_action,
        )
        if seed_topics:
            if len(seed_topics) > lc.max_topics:
                raise ConfigError(f"--seed-from has {len(seed_topics)} topics but max_topics is {lc.max_topics}")
            cap = max(cap, len(seed_topics))
            ctx.max_topics = cap
            problems = validate_topics(seed_topics, ctx)
            if problems:
                raise ConfigError("--seed-from topics are not valid: " + "; ".join(problems))

        self.run_dir.mkdir(parents=True, exist_ok=True)
        original = self.profiles.get_profile_by_name(self.cfg.profile_name)
        _write_json(self.run_dir / "original_profile.json", original)

        history: list[Attempt] = []
        records: list[dict] = []
        current: list[Topic] | None = None
        metrics: Metrics | None = None
        current_out: list[ScanOutcome] | None = None
        applied: list[Topic] | None = None
        best: Best | None = None
        escalated_from: int | None = None
        stale = 0
        llm_failures = 0
        stop_reason = f"reached max_iterations ({lc.max_iterations})"
        iteration = 0

        try:
            for iteration in range(1, lc.max_iterations + 1):
                ctx.max_topics = cap
                log.info("=== iteration %d/%d (topic cap %d) ===", iteration, lc.max_iterations, cap)
                seeded = bool(seed_topics) and iteration == 1
                if seeded:
                    log.info("applying %d seed topic(s) without an LLM call", len(seed_topics))
                    proposal, stop = list(seed_topics), None
                    try:
                        self._apply(proposal)
                    except MgmtError as exc:
                        proposal, stop = None, f"management API error applying seed topics: {exc}"
                else:
                    messages = build_messages(ctx, tuning, history, current, metrics,
                                              self.cfg.llm.max_failures_shown, seed=lc.seed + iteration,
                                              escalated_from=escalated_from, outcomes=current_out,
                                              judge=lc.judge)
                    escalated_from = None
                    proposal, stop = self._propose_and_apply(messages, ctx, iteration)
                if stop and stop.startswith("LLM failed") and best is not None:
                    llm_failures += 1
                    if llm_failures >= MAX_LLM_FAILURES:
                        stop_reason = f"{stop} ({llm_failures} iterations in a row)"
                        break
                    # Skip this iteration: nothing was written. It counts as no improvement, so a stuck stage
                    # can still escalate. The next iteration refines from the same results.
                    log.warning("iteration %d skipped: %s", iteration, stop)
                    with open(self.run_dir / "iterations.jsonl", "a") as f:
                        f.write(json.dumps({"iteration": iteration, "topic_cap": cap, "skipped": stop}) + "\n")
                    stale += 1
                    if stale >= lc.patience:
                        if cap < lc.max_topics:
                            escalated_from, cap, stale = len(best.topics), cap + 1, 0
                            current, metrics, current_out = best.topics, best.metrics, best.tuning_out
                            log.info("no improvement for %d iterations: escalating topic cap to %d", lc.patience, cap)
                            continue
                        stop_reason = f"no improvement for {lc.patience} iterations at the maximum of {cap} topic(s)"
                        break
                    continue
                if stop:
                    stop_reason = stop
                    applied = None  # topics may be half-updated; force the best set to be re-applied
                    break
                llm_failures = 0
                applied = proposal
                self._settle()

                tune_out = self.scanner.scan_all(tuning)
                hold_out = self.scanner.scan_all(holdout) if holdout else []
                metrics = evaluate(tune_out, lc.judge, lc.metric)
                hold_metrics = evaluate(hold_out, lc.judge, lc.metric) if holdout else None
                current, current_out = proposal, tune_out
                history.append(Attempt(iteration, proposal, metrics.summary()))

                record = {
                    "iteration": iteration,
                    "topic_cap": cap,
                    "seeded": seeded,
                    "topics": [t.__dict__ for t in proposal],
                    "tuning": metrics.summary(),
                    "holdout": hold_metrics.summary() if hold_metrics else None,
                    "judge": lc.judge,
                    "tuning_topic_only": evaluate(tune_out, "topic", lc.metric).summary(),
                    "tuning_failures": _outcome_dicts(tune_out, True, lc.judge),
                    "holdout_failures": _outcome_dicts(hold_out, True, lc.judge),
                }
                records.append(record)
                with open(self.run_dir / "iterations.jsonl", "a") as f:
                    f.write(json.dumps(record) + "\n")
                log.info("tuning %s | holdout %s", metrics.summary(),
                         hold_metrics.summary() if hold_metrics else "-")

                if metrics.errors == len(tune_out):
                    stop_reason = "every scan failed; check the scan API key, endpoint and profile name"
                    break

                if best is None or is_better(metrics, len(proposal), best.metrics, len(best.topics),
                                             lc.escalation_margin):
                    best = Best(iteration, proposal, metrics, tune_out, hold_out,
                                hold_metrics.summary() if hold_metrics else None)
                    stale = 0
                else:
                    stale += 1

                if metrics.score >= lc.target_score and metrics.errors == 0:
                    stop_reason = f"target score {lc.target_score} reached with {len(proposal)} topic(s)"
                    break
                if stale >= lc.patience:
                    if cap < lc.max_topics:
                        escalated_from = len(best.topics)
                        cap += 1
                        stale = 0
                        # Continue from the best set so far, not from the last (possibly worse) attempt.
                        current, metrics, current_out = best.topics, best.metrics, best.tuning_out
                        log.info("no improvement for %d iterations: escalating topic cap to %d", lc.patience, cap)
                        continue
                    stop_reason = f"no improvement for {lc.patience} iterations at the maximum of {cap} topic(s)"
                    break
        finally:
            # Leave the profile on the best topic set, not merely the last one tried.
            if best is not None and applied != best.topics:
                log.info("re-applying best topic set from iteration %d", best.iteration)
                try:
                    self._apply(best.topics)
                    applied = best.topics
                    self._settle()
                except Exception:
                    log.exception("failed to re-apply best topics; profile holds the last iteration's topics")

        result = RunResult(stop_reason=stop_reason, iterations=iteration)
        if best is not None:
            result.best_iteration = best.iteration
            result.best_topics = best.topics
            result.best_tuning = best.metrics.summary()
            result.best_holdout = best.holdout_summary

            # Final verification: rescan everything against the profile's actual end state.
            verified = applied == best.topics
            tune_final, hold_final = best.tuning_out, best.holdout_out
            if verified:
                log.info("final verification scan of all prompts")
                tune_final = self.scanner.scan_all(tuning)
                hold_final = self.scanner.scan_all(holdout) if holdout else []
            result.final_tuning = evaluate(tune_final, lc.judge, lc.metric).summary()
            result.final_holdout = evaluate(hold_final, lc.judge, lc.metric).summary() if holdout else None
            result.final_score = round(evaluate(tune_final + hold_final, lc.judge, lc.metric).score, 4)
            result.passed = result.final_score >= lc.min_score
            result.report = str(write_report(
                self.run_dir,
                profile_name=self.cfg.profile_name,
                prompts_file=str(self.cfg.prompts_file),
                stop_reason=stop_reason,
                iterations=iteration,
                best_iteration=best.iteration,
                topics=best.topics,
                refs=self.last_refs,
                tuning_out=tune_final,
                holdout_out=hold_final,
                history=records,
                verified=verified,
                min_score=lc.min_score,
                target_score=lc.target_score,
                judge=lc.judge,
                metric=lc.metric,
            ))
        _write_json(self.run_dir / "result.json", result)
        return result
