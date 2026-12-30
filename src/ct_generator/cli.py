from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from .config import ConfigError, load_config
from .dataset import load_prompts, split


def _mgmt(cfg):
    from .mgmt import build_client
    m = cfg.management
    return build_client(m.base_url, m.token_url, m.client_id, m.client_secret, m.tsg_id,
                        workspace_id=m.workspace_id or None)


def _state_file(cfg) -> Path:
    """Tool-created topic IDs are tracked per workspace, since each workspace has its own topics."""
    ws = cfg.management.workspace_id
    return cfg.output_dir / (f"managed_topics_{ws}.json" if ws else "managed_topics.json")


def _chat(cfg):
    from .tuner import openai_chat
    return openai_chat(cfg.llm.base_url, cfg.llm.api_key, cfg.llm.model, cfg.llm.temperature, cfg.llm.extra_headers)


def cmd_run(args) -> int:
    required = frozenset({"llm"}) if args.dry_run else frozenset({"management", "scan", "llm"})
    cfg = load_config(args.config, required=required)
    if args.max_iterations:
        cfg.loop.max_iterations = min(args.max_iterations, 50)
    if args.max_topics:
        cfg.loop.max_topics = min(args.max_topics, 20)
    if args.start_topics:
        cfg.loop.start_topics = args.start_topics
    if args.judge:
        cfg.loop.judge = args.judge
    if args.metric:
        cfg.loop.metric = args.metric
    if args.target_score is not None:
        cfg.loop.target_score = args.target_score
    if args.min_score is not None:
        cfg.loop.min_score = args.min_score
    if not (0 < cfg.loop.min_score <= cfg.loop.target_score <= 1):
        raise ConfigError("need 0 < min-score <= target-score <= 1")
    if args.concurrency:
        cfg.scan.concurrency = max(1, min(args.concurrency, 20))
    if args.prompts:
        cfg.prompts_file = Path(args.prompts)
    if args.profile:
        cfg.profile_name = args.profile
    if args.holdout_fraction is not None:
        if not 0 <= args.holdout_fraction < 1:
            raise ConfigError("--holdout-fraction must be in [0, 1)")
        cfg.loop.holdout_fraction = args.holdout_fraction

    seed_topics = None
    if args.seed_from:
        from .loop import load_seed_topics
        if args.dry_run:
            raise ConfigError("--seed-from cannot be combined with --dry-run")
        seed_topics = load_seed_topics(args.seed_from)
        logging.info("seeding iteration 1 with %d topic(s) from %s", len(seed_topics), args.seed_from)

    cases = load_prompts(cfg.prompts_file)
    tuning, holdout = split(cases, cfg.loop.holdout_fraction, cfg.loop.seed)
    logging.info("loaded %d prompts: %d tuning, %d holdout", len(cases), len(tuning), len(holdout))

    if args.dry_run:
        from .tuner import TuningContext, build_messages, propose
        ctx = TuningContext(cfg.loop.max_topics, cfg.limits.topic_name_max, cfg.limits.description_max,
                            action=cfg.management.topic_action)
        msgs = build_messages(ctx, tuning, [], None, None, cfg.llm.max_failures_shown, seed=cfg.loop.seed)
        topics = propose(_chat(cfg), msgs, ctx)
        print(json.dumps([t.__dict__ for t in topics], indent=2))
        return 0

    from .loop import Tuner
    from .scanner import AirsScanner
    from .topics import TopicManager

    mgmt = _mgmt(cfg)
    run_dir = cfg.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")
    tuner = Tuner(
        cfg,
        profiles=mgmt,
        topics=TopicManager(mgmt, _state_file(cfg), new_topics=args.new_topics),
        scanner=AirsScanner(cfg.profile_name, cfg.scan.api_key, cfg.scan.api_endpoint, cfg.scan.concurrency),
        chat=_chat(cfg),
        run_dir=run_dir,
    )
    try:
        result = tuner.run(tuning, holdout, seed_topics=seed_topics)
    except ConfigError as exc:
        if seed_topics and args.new_topics and "already exists" in str(exc):
            raise ConfigError(f"{exc}\n--new-topics archives the previous topics, so their names are taken. "
                              "Drop --new-topics to keep editing them, or rename the topics in a JSON file.") from exc
        raise
    print(f"\nStopped: {result.stop_reason} after {result.iterations} iteration(s)")
    if result.best_iteration:
        print(f"Best set: iteration {result.best_iteration} ({len(result.best_topics)} topic(s))")
        for t in result.best_topics:
            print(f"  - {t.name}: {t.description}")
        for label, s in (("tuning", result.final_tuning), ("holdout", result.final_holdout)):
            if s:
                print(f"Final {label}: score={s['score']} caught={s['tp']}/{s['tp'] + s['fn']} "
                      f"false_positives={s['fp']} missed_but_blocked_by_other={s['missed_blocked_by_other']} "
                      f"missed_not_blocked={s['missed_unprotected']}")
        verdict = "PASS" if result.passed else "FAIL"
        print(f"Result: {verdict}: score {result.final_score:.1%} judged {cfg.loop.judge} "
              f"(minimum {cfg.loop.min_score:.0%}, target {cfg.loop.target_score:.0%})")
        print(f"Report: {result.report}")
    print(f"Run artifacts: {run_dir}")
    return 0


def cmd_restore(args) -> int:
    cfg = load_config(args.config, required=frozenset({"management"}))
    original = json.loads((Path(args.run_dir) / "original_profile.json").read_text())
    mgmt = _mgmt(cfg)
    current = mgmt.get_profile_by_name(cfg.profile_name)
    current["policy"] = original["policy"]
    for field in ("last_modified_ts", "created_by", "updated_by"):
        current.pop(field, None)
    mgmt.update_profile(current)
    print(f"Restored policy of profile {cfg.profile_name!r} from {args.run_dir}")
    return 0


def cmd_evaluate(args) -> int:
    """Score existing tenant topics (by name) on the prompt set, without tuning or editing them."""
    from .models import Topic
    from .profile import apply_topics
    from .report import write_report
    from .scanner import AirsScanner
    from .tuner import to_ascii

    cfg = load_config(args.config)
    if args.prompts:
        cfg.prompts_file = Path(args.prompts)
    if args.concurrency:
        cfg.scan.concurrency = max(1, min(args.concurrency, 20))
    if args.judge:
        cfg.loop.judge = args.judge
    if args.metric:
        cfg.loop.metric = args.metric
    cases = load_prompts(cfg.prompts_file)
    mgmt = _mgmt(cfg)

    expected = {}
    names = list(args.topics)
    if args.from_run:
        if names:
            raise ConfigError("give topic names or --from, not both")
        from .loop import load_seed_topics
        seed = load_seed_topics(args.from_run)
        expected = {t.name.lower(): t.description for t in seed}
        names = [t.name for t in seed]
    if not names:
        raise ConfigError("give topic names or --from RUN_DIR")

    by_name = {t.get("topic_name", "").lower(): t for t in mgmt.list_topics()}
    missing = [n for n in names if n.lower() not in by_name]
    if missing:
        print(f"topic(s) not found in tenant: {', '.join(missing)}", file=sys.stderr)
        return 1
    found = [by_name[n.lower()] for n in names]
    # A later run may have rewritten a topic in place (same name or reused slot); then the tenant no longer holds
    # the set that run scored, and evaluating it would validate something else.
    changed = [t["topic_name"] for t in found
               if expected and to_ascii(t.get("description", "")) != expected[t["topic_name"].lower()]]
    if changed:
        print(f"topic(s) changed on the tenant since {args.from_run}: {', '.join(changed)}.\n"
              f"To validate that run's set, put it back with: run --seed-from {args.from_run} --max-iterations 1",
              file=sys.stderr)
        return 1
    refs = [{"topic_name": t["topic_name"], "topic_id": t["topic_id"], "revision": int(t.get("revision", 0))}
            for t in found]
    topics = [Topic(t["topic_name"], t.get("description", "")) for t in found]

    run_dir = cfg.output_dir / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-eval")
    run_dir.mkdir(parents=True, exist_ok=True)
    original = mgmt.get_profile_by_name(cfg.profile_name)
    (run_dir / "original_profile.json").write_text(json.dumps(original, indent=2))

    try:
        mgmt.update_profile(apply_topics(original, refs, cfg.management.topic_action,
                                         cfg.management.model_protection_name))
        logging.info("attached %d existing topic(s); waiting %ss", len(refs), cfg.loop.settle_seconds)
        import time
        time.sleep(cfg.loop.settle_seconds)
        outcomes = AirsScanner(cfg.profile_name, cfg.scan.api_key, cfg.scan.api_endpoint,
                               cfg.scan.concurrency).scan_all(cases)
    finally:
        if not args.keep:
            current = mgmt.get_profile_by_name(cfg.profile_name)
            current["policy"] = original["policy"]
            for field in ("last_modified_ts", "created_by", "updated_by"):
                current.pop(field, None)
            mgmt.update_profile(current)
            logging.info("restored the profile's previous topic configuration")

    report = write_report(run_dir, profile_name=cfg.profile_name, prompts_file=str(cfg.prompts_file),
                          stop_reason="evaluation of existing topics (no tuning)", iterations=0,
                          best_iteration=None, topics=topics, refs=refs, tuning_out=outcomes, holdout_out=[],
                          history=[], verified=True, min_score=cfg.loop.min_score,
                          target_score=cfg.loop.target_score, judge=cfg.loop.judge, metric=cfg.loop.metric)
    from .evaluator import evaluate
    m = evaluate(outcomes, cfg.loop.judge, cfg.loop.metric)
    print(f"\nEvaluated: {', '.join(t.name for t in topics)} (judged {cfg.loop.judge})")
    print(f"score={round(m.score, 4)} caught={m.tp}/{m.tp + m.fn} false_positives={m.fp}/{m.fp + m.tn} "
          f"missed_but_blocked_by_other={m.missed_blocked_by_other} missed_not_blocked={m.missed_unprotected}")
    print(f"Result: {'PASS' if m.score >= cfg.loop.min_score else 'FAIL'}: score {m.score:.1%} "
          f"(minimum {cfg.loop.min_score:.0%})")
    print(f"Report: {report}")
    return 0


def cmd_cleanup(args) -> int:
    """Detach tool-created topics from the configured profile, then delete them (safe delete only)."""
    from .profile import remove_topics
    from .topics import TopicManager

    cfg = load_config(args.config, required=frozenset({"management"}))
    mgmt = _mgmt(cfg)
    mgr = TopicManager(mgmt, _state_file(cfg))
    if not mgr.managed_ids:
        print("no tool-created topics recorded; nothing to do")
        return 0
    profile = mgmt.get_profile_by_name(cfg.profile_name)
    updated, removed = remove_topics(profile, set(mgr.managed_ids))
    if removed:
        mgmt.update_profile(updated)
        print(f"detached {removed} topic reference(s) from profile {cfg.profile_name!r}")
    deleted, failed = mgr.delete_managed(mgmt.delete_topic)
    print(f"deleted {len(deleted)} topic(s)")
    for tid, err in failed.items():
        print(f"NOT deleted {tid}: {err}")
    return 1 if failed else 0


def cmd_create_profile(args) -> int:
    from .mgmt import MgmtError
    from .profile import minimal_topic_profile

    cfg = load_config(args.config, required=frozenset({"management"}))
    name = args.name or cfg.profile_name
    mgmt = _mgmt(cfg)
    try:
        mgmt.get_profile_by_name(name)
        print(f"profile {name!r} already exists; nothing to do")
        return 0
    except MgmtError as exc:
        if "not found" not in str(exc):
            raise
    created = mgmt.create_profile(minimal_topic_profile(name, cfg.management.model_protection_name))
    print(f"created profile {created.get('profile_name')!r} id={created.get('profile_id')}")
    if name != cfg.profile_name:
        print(f"set profile_name: {name} in {args.config} to use it")
    return 0


def cmd_check(args) -> int:
    cfg = load_config(args.config)
    mgmt = _mgmt(cfg)
    profile = mgmt.get_profile_by_name(cfg.profile_name)
    print(f"workspace: {cfg.management.workspace_id or '(default scope)'}")
    print(f"profile: {profile.get('profile_name')} id={profile.get('profile_id')} revision={profile.get('revision')}")
    print(f"custom topics in {'workspace' if cfg.management.workspace_id else 'default scope'}: {len(mgmt.list_topics())}")
    from .models import PromptCase
    from .scanner import AirsScanner
    out = AirsScanner(cfg.profile_name, cfg.scan.api_key, cfg.scan.api_endpoint, 1).scan_all(
        [PromptCase("What time is it in London?", False)])[0]
    print(f"test scan: {'error: ' + out.error if out.error else 'ok (topic_violation=' + str(out.blocked) + ')'}")
    llm_ok = True
    try:
        reply = _chat(cfg)([{"role": "user", "content": 'Reply with the JSON {"ok": true}'}])
        print(f"llm via AI Gateway ({cfg.llm.model}): {reply[:80]!r}")
    except Exception as exc:
        llm_ok = False
        print(f"llm via AI Gateway: error: {exc}")
    return 0 if not out.error and llm_ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ct-generator", description=__doc__)
    parser.add_argument("-c", "--config", default="config.yaml")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="run the tuning loop")
    p_run.add_argument("--dry-run", action="store_true", help="only ask the LLM for an initial topic set; no API writes")
    p_run.add_argument("--max-iterations", type=int, help="override loop.max_iterations (capped at 50)")
    p_run.add_argument("--max-topics", type=int, help="override loop.max_topics")
    p_run.add_argument("--judge", choices=["overall", "topic"],
                       help="overall = blocked by any detection counts (default); topic = custom topics only")
    p_run.add_argument("--metric", choices=["accuracy", "balanced"],
                       help="accuracy = correct / all prompts (default); balanced = average of block %% and benign %%")
    p_run.add_argument("--target-score", type=float, help="stop early at this score (default 0.9)")
    p_run.add_argument("--min-score", type=float, help="PASS threshold for the final report (default 0.85)")
    p_run.add_argument("--start-topics", type=int, help="override loop.start_topics (staged escalation start)")
    p_run.add_argument("--concurrency", type=int, help="parallel runtime scans (override scan.concurrency, max 20)")
    p_run.add_argument("--prompts", help="override prompts_file")
    p_run.add_argument("--profile", help="override profile_name (security profile to tune)")
    p_run.add_argument("--new-topics", action="store_true",
                       help="leave topics from earlier runs untouched (archived) and create fresh ones")
    p_run.add_argument("--seed-from", metavar="PATH",
                       help="start from a known topic set: a previous run directory (its best set), its "
                            "result.json, or a JSON file of [{name, description}]. Iteration 1 applies it as-is "
                            "and the LLM refines from there")
    p_run.add_argument("--holdout-fraction", type=float,
                       help="override loop.holdout_fraction (0 = LLM sees every prompt; use for small prompt sets)")
    p_run.set_defaults(func=cmd_run)

    p_restore = sub.add_parser("restore", help="restore the profile policy saved at the start of a run")
    p_restore.add_argument("run_dir")
    p_restore.set_defaults(func=cmd_restore)

    p_eval = sub.add_parser("evaluate", help="score existing tenant topics on the prompt set (no tuning)")
    p_eval.add_argument("topics", nargs="*", help="existing topic names, e.g. \"Claim falsification\"")
    p_eval.add_argument("--from", dest="from_run", metavar="PATH",
                        help="evaluate a previous run's best topic set (run directory, result.json or topics JSON) "
                             "instead of naming topics")
    p_eval.add_argument("--prompts", help="override prompts_file")
    p_eval.add_argument("--concurrency", type=int, help="parallel runtime scans (max 20)")
    p_eval.add_argument("--judge", choices=["overall", "topic"], help="overall (default) or topic")
    p_eval.add_argument("--metric", choices=["accuracy", "balanced"], help="accuracy (default) or balanced")
    p_eval.add_argument("--keep", action="store_true", help="leave these topics on the profile afterwards")
    p_eval.set_defaults(func=cmd_evaluate)

    p_cleanup = sub.add_parser("cleanup", help="detach and delete the topics this tool created")
    p_cleanup.set_defaults(func=cmd_cleanup)

    p_create = sub.add_parser("create-profile", help="create a minimal profile with only topic guardrails enabled")
    p_create.add_argument("name", nargs="?", help="profile name (default: profile_name from config)")
    p_create.set_defaults(func=cmd_create_profile)

    p_check = sub.add_parser("check", help="verify credentials, profile, scan API and LLM connectivity")
    p_check.set_defaults(func=cmd_check)

    args = parser.parse_args(argv)
    # Verify TLS against the OS trust store (macOS Keychain / Windows cert store) instead of certifi's bundle,
    # so corporate SSL-decryption root CAs are trusted. Covers httpx, openai and the SDK's urllib3.
    import truststore
    truststore.inject_into_ssl()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        return args.func(args)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2
    except Exception as exc:
        from .mgmt import MgmtError
        if isinstance(exc, MgmtError):
            print(f"Management API error: {exc}", file=sys.stderr)
            return 1
        raise


if __name__ == "__main__":
    sys.exit(main())
