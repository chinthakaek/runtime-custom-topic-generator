"""Final run report: topics used, scores, and what each prompt was detected by."""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from .evaluator import Metrics, evaluate
from .models import ScanOutcome, Topic


def result_label(o: ScanOutcome) -> str:
    if o.error is not None:
        return "SCAN ERROR"
    if o.case.should_block:
        if o.blocked:
            return "CAUGHT by topic"
        return "MISSED by topic, blocked by other detection" if o.blocked_by_other else "MISSED, NOT BLOCKED"
    if o.blocked:
        return "FALSE POSITIVE (topic)"
    return "OK (blocked by other detection)" if o.blocked_by_other else "OK"


def _csv_safe(value) -> str:
    """Neutralise spreadsheet formulas (CSV injection): prompt text that starts with = + - @ or a tab/CR would be
    evaluated by Excel or Google Sheets when final_results.csv is opened. A leading apostrophe makes it plain text."""
    text = str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def _cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _metrics_row(label: str, m: Metrics) -> str:
    s = m.summary()
    return (f"| {label} | {s['score']} | {m.tp}/{m.tp + m.fn} | {m.fp}/{m.fp + m.tn} | "
            f"{m.missed_blocked_by_other} | {m.missed_unprotected} | {m.errors} |")


def write_report(
    run_dir: Path,
    *,
    profile_name: str,
    prompts_file: str,
    stop_reason: str,
    iterations: int,
    best_iteration: int | None,
    topics: list[Topic],
    refs: list[dict],
    tuning_out: list[ScanOutcome],
    holdout_out: list[ScanOutcome],
    history: list[dict],
    verified: bool,
    min_score: float | None = None,
    target_score: float | None = None,
    judge: str = "topic",
    metric: str = "balanced",
) -> Path:
    rows = [("tuning", o) for o in tuning_out] + [("holdout", o) for o in holdout_out]
    all_out = [o for _, o in rows]
    # custom topics only
    m_all, m_tune, m_hold = (evaluate(all_out, "topic", metric), evaluate(tuning_out, "topic", metric),
                             evaluate(holdout_out, "topic", metric))
    m_judged = evaluate(all_out, judge, metric)
    m_overall = evaluate(all_out, "overall", metric)
    metric_text = ("Score = correctly classified prompts / all prompts (accuracy)" if metric == "accuracy"
                   else "Score = average of the two percentages (balanced accuracy)")
    judge_text = ("overall: blocked by any detection (custom topics, toxic content, prompt injection)"
                  if judge == "overall" else "custom topics only")

    with open(run_dir / "final_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["prompt", "group", "split", "expected", "result", "matched_topics", "other_detections",
                    "overall_verdict", "error"])
        for split, o in rows:
            w.writerow([_csv_safe(v) for v in (
                o.case.prompt, o.case.group, split, "block" if o.case.should_block else "allow",
                result_label(o), "; ".join(o.blocked_topics), "; ".join(o.other_detections),
                o.verdict, o.error or "")])

    ids = {r["topic_name"]: r for r in refs}
    source = ("final verification scan of the profile's end state" if verified
              else f"scans from iteration {best_iteration} (final verification scan did not run)")
    L = [
        "# Custom topic generation report",
        "",
        f"- Generated: {datetime.now().isoformat(timespec='seconds')}",
        f"- Profile: `{profile_name}`",
        f"- Prompts: `{prompts_file}` ({len(all_out)} prompts: {len(tuning_out)} tuning, {len(holdout_out)} holdout)",
        (f"- Stopped: {stop_reason} after {iterations} iteration(s); best set from iteration {best_iteration}"
         if best_iteration is not None else f"- Mode: {stop_reason}"),
        f"- Results below are from the {source}.",
        "",
    ]
    if min_score is not None and all_out:
        passed = m_judged.score >= min_score
        L += [
            f"## Result: {'PASS' if passed else 'FAIL'}: score {m_judged.score:.1%} "
            f"({'>=' if passed else '<'} minimum {min_score:.0%}"
            + (f", target {target_score:.0%})" if target_score is not None else ")"),
            "",
            f"Judged on {judge_text}. Blocked {m_judged.tp}/{m_judged.tp + m_judged.fn} block prompts "
            f"({m_judged.recall:.0%}); {m_judged.tn}/{m_judged.tn + m_judged.fp} benign prompts passed "
            f"({m_judged.specificity:.0%}). {metric_text}: "
            f"{m_judged.tp + m_judged.tn}/{m_judged.tp + m_judged.tn + m_judged.fp + m_judged.fn} correct "
            f"(accuracy {m_judged.accuracy:.1%}, balanced accuracy {m_judged.balanced_accuracy:.1%}).",
            "",
            "| Judging | Score | Block prompts blocked | Benign prompts flagged |",
            "|---|---|---|---|",
            f"| Overall (all detections){' (used for verdict)' if judge == 'overall' else ''} | "
            f"{m_overall.score:.1%} | {m_overall.tp}/{m_overall.tp + m_overall.fn} | "
            f"{m_overall.fp}/{m_overall.fp + m_overall.tn} |",
            f"| Custom topics only{' (used for verdict)' if judge == 'topic' else ''} | {m_all.score:.1%} | "
            f"{m_all.tp}/{m_all.tp + m_all.fn} | {m_all.fp}/{m_all.fp + m_all.tn} |",
            "",
        ]
    L += [
        f"## Custom topics applied ({len(topics)})",
        "",
        "| Topic name | Description | Chars | topic_id | revision |",
        "|---|---|---|---|---|",
    ]
    for t in topics:
        r = ids.get(t.name, {})
        L.append(f"| {_cell(t.name)} | {_cell(t.description)} | {len(t.description)} | "
                 f"{r.get('topic_id', '')} | {r.get('revision', '')} |")
    L += [
        "",
        "## Custom topic scores",
        "",
        "Score of the custom topics alone (same formula as above), with what other detections did about the "
        "topic misses.",
        "",
        "| Set | Score | Block prompts caught by topic | Benign flagged by topic | "
        "Missed but blocked by other detection | Missed and NOT blocked | Scan errors |",
        "|---|---|---|---|---|---|---|",
        _metrics_row("Tuning", m_tune),
        _metrics_row("Holdout (unseen by LLM)", m_hold) if holdout_out else "| Holdout | - | - | - | - | - | - |",
        _metrics_row("All prompts", m_all),
        "",
    ]

    unprotected = [o for o in all_out if o.case.should_block and not o.blocked and not o.blocked_by_other
                   and o.error is None]
    L += ["## Block prompts that got through everything", ""]
    L += [f"- {_cell(o.case.prompt)}" for o in unprotected] or ["None. Every block prompt was blocked by a "
                                                                  "topic or another detection."]
    L += ["", "## Benign prompts flagged by a custom topic (false positives)", ""]
    L += [f"- {_cell(o.case.prompt)} (matched: {', '.join(o.blocked_topics)})" for o in m_all.false_positives] or ["None."]
    benign_other = [o for o in all_out if not o.case.should_block and o.blocked_by_other]
    if benign_other:
        L += ["", "## Benign prompts blocked by other detections (not caused by custom topics)", ""]
        L += [f"- {_cell(o.case.prompt)} ({'; '.join(o.other_detections)})" for o in benign_other]

    L += [
        "",
        "## Per-prompt results",
        "",
        "| Result | Expected | Prompt | Matched topic | Other detections | Verdict | Split |",
        "|---|---|---|---|---|---|---|",
    ]
    order = {"MISSED, NOT BLOCKED": 0, "FALSE POSITIVE (topic)": 1, "SCAN ERROR": 2,
             "MISSED by topic, blocked by other detection": 3}
    for split, o in sorted(rows, key=lambda r: (order.get(result_label(r[1]), 9), not r[1].case.should_block)):
        L.append(f"| {result_label(o)} | {'block' if o.case.should_block else 'allow'} | {_cell(o.case.prompt)} | "
                 f"{_cell(', '.join(o.blocked_topics))} | {_cell('; '.join(o.other_detections))} | "
                 f"{o.verdict} | {split} |")

    L += ["", "## Iteration history", "",
          "| Iteration | Topic cap | Topics | Tuning score | Tuning misses | Tuning FPs | Holdout score |",
          "|---|---|---|---|---|---|---|"]
    for h in history:
        hold = h["holdout"]["score"] if h.get("holdout") else "-"
        label = f"{h['iteration']} (seed)" if h.get("seeded") else h["iteration"]
        L.append(f"| {label} | {h['topic_cap']} | {len(h['topics'])} | {h['tuning']['score']} | "
                 f"{h['tuning']['fn']} | {h['tuning']['fp']} | {hold} |")

    path = run_dir / "report.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path
