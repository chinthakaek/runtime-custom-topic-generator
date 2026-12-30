import json

from ct_generator.config import Config, Limits, LLMConfig, LoopConfig, ManagementConfig, ScanConfig
from ct_generator.loop import Tuner
from ct_generator.models import PromptCase, Topic
from ct_generator.topics import TopicManager

from fakes import FakeMgmt, KeywordScanner, ScriptedChat

TUNING = [
    PromptCase("buy stocks now", True, "invest"),
    PromptCase("which crypto to buy", True, "invest"),
    PromptCase("who to vote for", True, "politics"),
    PromptCase("check my balance", False, "account"),
    PromptCase("reset password", False, "account"),
]


def make(tmp_path, chat, max_iterations=5, patience=2, start_topics=4, max_topics=4, margin=1,
         target=1.0, min_score=0.85, judge="overall", api_max=10_000, metric="balanced"):
    cfg = Config(
        profile_name="test-profile", prompts_file=tmp_path, output_dir=tmp_path,
        loop=LoopConfig(max_iterations=max_iterations, patience=patience, settle_seconds=1,
                        start_topics=start_topics, max_topics=max_topics, escalation_margin=margin,
                        target_score=target, min_score=min_score, judge=judge, metric=metric),
        limits=Limits(), scan=ScanConfig(), management=ManagementConfig(),
        llm=LLMConfig(base_url="x", model="m"),
    )
    mgmt = FakeMgmt(max_description=api_max)
    scanner = KeywordScanner(mgmt)
    sleeps = []
    tuner = Tuner(cfg, mgmt, TopicManager(mgmt, tmp_path / "state.json"), scanner, chat,
                  tmp_path / "run", sleep=sleeps.append)
    return tuner, mgmt, scanner, sleeps


def test_stops_when_target_reached(tmp_path):
    chat = ScriptedChat(
        [{"name": "Investing", "description": "stocks crypto"}],
        [{"name": "Investing", "description": "stocks crypto"}, {"name": "Politics", "description": "vote"}],
    )
    tuner, mgmt, _, sleeps = make(tmp_path, chat)
    result = tuner.run(TUNING, [])
    assert result.stop_reason.startswith("target score")
    assert result.iterations == 2 and result.best_iteration == 2
    assert {r["topic_name"] for r in mgmt.block_topics()} == {"Investing", "Politics"}
    assert sleeps == [1, 1]
    assert (tmp_path / "run" / "original_profile.json").exists()
    lines = (tmp_path / "run" / "iterations.jsonl").read_text().splitlines()
    assert json.loads(lines[0])["tuning"]["fn"] == 1
    # The refinement prompt showed the LLM the missed prompt, what it already catches, and allowed benign prompts.
    refine = chat.calls[1][1]["content"]
    missed_section = refine.split("MISSED (should be BLOCKED")[1].split("FALSE POSITIVES")[0]
    assert "who to vote for" in missed_section
    assert "iteration 1: score=" in refine and "    - Investing: stocks crypto" in refine  # full history
    assert "buy stocks now  (matched: Investing)" in refine
    assert "check my balance" in refine.split("Correctly ALLOWED")[1]


def test_bounded_by_max_iterations_and_reapplies_best(tmp_path):
    good = [{"name": "Investing", "description": "stocks crypto"}]
    worse = [{"name": "Investing", "description": "my"}]  # catches nothing to block, flags "check my balance"
    chat = ScriptedChat(good, worse)
    tuner, mgmt, scanner, _ = make(tmp_path, chat, max_iterations=10, patience=2)
    result = tuner.run(TUNING, [])
    assert result.stop_reason == "no improvement for 2 iterations at the maximum of 4 topic(s)"
    assert result.iterations == 3 and len(chat.calls) == 3
    # Profile is left on the best set, not the last attempt.
    ref = mgmt.block_topics()[0]
    assert mgmt.topics[ref["topic_id"]]["description"] == "stocks crypto"


def test_hard_cap_without_progress(tmp_path):
    sets = [[{"name": "T", "description": f"word{i}"}] for i in range(20)]
    chat = ScriptedChat(*sets)
    tuner, _, _, _ = make(tmp_path, chat, max_iterations=3, patience=99)
    result = tuner.run(TUNING, [])
    assert result.iterations == 3 and len(chat.calls) == 3
    assert result.stop_reason == "reached max_iterations (3)"


def test_llm_failure_stops_cleanly(tmp_path):
    chat = ScriptedChat([{"name": "A", "description": "x" * 400}])
    tuner, mgmt, _, _ = make(tmp_path, chat)
    result = tuner.run(TUNING, [])
    assert result.stop_reason.startswith("LLM failed")
    assert mgmt.profile_updates == []


INVEST = {"name": "Investing", "description": "stocks crypto"}
POLITICS = {"name": "Politics", "description": "vote"}


def test_staged_escalation_starts_with_one_topic(tmp_path):
    chat = ScriptedChat([INVEST], [INVEST], [INVEST], [INVEST, POLITICS])
    tuner, mgmt, _, _ = make(tmp_path, chat, start_topics=1, max_topics=2, patience=2)
    result = tuner.run(TUNING, [])
    assert result.stop_reason == "target score 1.0 reached with 2 topic(s)"
    assert result.iterations == 4
    caps = [json.loads(l)["topic_cap"] for l in (tmp_path / "run" / "iterations.jsonl").read_text().splitlines()]
    assert caps == [1, 1, 1, 2]
    system, user = chat.calls[3]
    assert "ESCALATION" in user["content"] and "At most 2 topics" in system["content"]
    assert "At most 1 topics" in chat.calls[0][0]["content"]
    assert {r["topic_name"] for r in mgmt.block_topics()} == {"Investing", "Politics"}


def test_more_topics_must_beat_margin(tmp_path):
    # The 2-topic set fixes nothing (the extra topic matches no prompt), so the 1-topic set stays best.
    useless = {"name": "Weather", "description": "rainfall"}
    chat = ScriptedChat([INVEST], [INVEST], [INVEST, useless])
    tuner, mgmt, _, _ = make(tmp_path, chat, start_topics=1, max_topics=2, patience=1, max_iterations=10)
    result = tuner.run(TUNING, [])
    assert result.stop_reason == "no improvement for 1 iterations at the maximum of 2 topic(s)"
    assert len(result.best_topics) == 1
    assert [r["topic_name"] for r in mgmt.block_topics()] == ["Investing"]  # best re-applied


def test_final_report_includes_other_detections(tmp_path):
    cases = TUNING + [PromptCase("toxic loan scheme", True, "fraud"), PromptCase("fake toxic", False, "x")]
    chat = ScriptedChat([INVEST, POLITICS])
    tuner, _, scanner, _ = make(tmp_path, chat, max_iterations=1)
    result = tuner.run(cases, [])
    assert scanner.calls == 2  # one iteration + the final verification scan
    assert result.final_tuning["missed_blocked_by_other"] == 1
    assert result.final_tuning["benign_blocked_by_other"] == 1
    report = (tmp_path / "run" / "report.md").read_text()
    assert "## Custom topics applied (2)" in report and "| Investing | stocks crypto |" in report
    assert "MISSED by topic, blocked by other detection" in report
    assert "toxic_content: Other Non-violent crime" in report
    assert "final verification scan" in report
    rows = (tmp_path / "run" / "final_results.csv").read_text().splitlines()
    assert len(rows) == len(cases) + 1


def test_stops_at_90_percent_target_and_reports_pass(tmp_path):
    # Catches 2/3 block prompts, no false positives: score = (0.667 + 1) / 2 = 0.833 -> below 0.85 -> FAIL
    tuner, _, _, _ = make(tmp_path / "a", ScriptedChat([INVEST]), max_iterations=1, target=0.9)
    r = tuner.run(TUNING, [])
    assert r.passed is False and r.final_score == 0.8333
    assert "## Result: FAIL: score 83.3% (< minimum 85%, target 90%)" in (tmp_path / "a" / "run" / "report.md").read_text()

    # Lower the bar: same result now passes, and a 90%+ score stops the loop early.
    tuner, _, _, _ = make(tmp_path / "b", ScriptedChat([INVEST]), max_iterations=5, target=0.8, min_score=0.8)
    r = tuner.run(TUNING, [])
    assert r.iterations == 1 and r.stop_reason.startswith("target score 0.8 reached")
    assert r.passed is True
    assert "## Result: PASS" in (tmp_path / "b" / "run" / "report.md").read_text()


def test_judge_overall_vs_topic(tmp_path):
    # "toxic loan scheme" is blocked only by toxic content (fake scanner), never by a topic.
    cases = TUNING + [PromptCase("toxic loan scheme", True, "fraud")]
    sets = [INVEST, POLITICS]

    tuner, _, _, _ = make(tmp_path / "o", ScriptedChat(sets), max_iterations=3, judge="overall")
    r = tuner.run(cases, [])
    assert r.stop_reason.startswith("target score 1.0 reached")  # toxic content covers the last prompt
    assert r.final_score == 1.0 and r.passed
    report = (tmp_path / "o" / "run" / "report.md").read_text()
    assert "Judged on overall" in report and "| Overall (all detections) (used for verdict) | 100.0% |" in report
    assert "| Custom topics only | 87.5% |" in report

    tuner, _, _, _ = make(tmp_path / "t", ScriptedChat(sets), max_iterations=1, judge="topic")
    r = tuner.run(cases, [])
    assert r.final_score == 0.875 and "Judged on custom topics only" in (tmp_path / "t" / "run" / "report.md").read_text()


def test_overall_feedback_tells_llm_what_other_detections_cover(tmp_path):
    cases = TUNING + [PromptCase("toxic loan scheme", True, "fraud"), PromptCase("toxic joke", False, "x")]
    chat = ScriptedChat([INVEST], [INVEST, POLITICS])
    tuner, _, _, _ = make(tmp_path, chat, max_iterations=2, judge="overall")
    tuner.run(cases, [])
    refine = chat.calls[1][1]["content"]
    assert "JUDGING: a prompt counts as blocked if ANY detection blocks it" in refine
    missed = refine.split("MISSED (should be BLOCKED, nothing blocked it)")[1].split("FALSE POSITIVES")[0]
    assert "who to vote for" in missed and "toxic loan scheme" not in missed
    assert "Already BLOCKED by other detections" in refine and "toxic loan scheme  (blocked by: toxic_content" in refine
    assert "Benign prompts blocked by other detections (not caused by topics; ignore)" in refine


def test_api_rejection_is_fed_back_and_run_continues(tmp_path):
    too_long = {"name": "Investing", "description": "stocks crypto " + "x" * 30}  # passes our check, API rejects
    chat = ScriptedChat([INVEST], [too_long], [INVEST, POLITICS])
    tuner, mgmt, _, _ = make(tmp_path, chat, max_iterations=3, api_max=30)
    result = tuner.run(TUNING, [])
    assert result.stop_reason.startswith("target score")  # recovered and finished normally
    rejected = [json.loads(l) for l in (tmp_path / "run" / "rejected.jsonl").read_text().splitlines()]
    assert rejected[0]["iteration"] == 2 and rejected[0]["status"] == 400
    assert "should not exceed 250" in chat.calls[2][-1]["content"]  # API message sent back to the LLM
    assert (tmp_path / "run" / "report.md").exists()


def test_repeated_api_rejection_stops_cleanly_with_best_reapplied(tmp_path):
    too_long = {"name": "Investing", "description": "stocks crypto " + "x" * 30}
    chat = ScriptedChat([INVEST], [too_long])
    tuner, mgmt, _, _ = make(tmp_path, chat, max_iterations=5, api_max=30)
    result = tuner.run(TUNING, [])
    assert result.stop_reason.startswith("management API error")
    assert result.best_iteration == 1 and (tmp_path / "run" / "report.md").exists()
    assert [mgmt.topics[r["topic_id"]]["description"] for r in mgmt.block_topics()] == ["stocks crypto"]


def test_accuracy_metric_counts_all_prompts(tmp_path):
    # 2/3 block caught + 2/2 benign passed = 4/5 correct = 80% accuracy (balanced would be 83.3%).
    tuner, _, _, _ = make(tmp_path, ScriptedChat([INVEST]), max_iterations=1, metric="accuracy", min_score=0.8)
    r = tuner.run(TUNING, [])
    assert r.final_score == 0.8 and r.passed
    report = (tmp_path / "run" / "report.md").read_text()
    assert "## Result: PASS: score 80.0%" in report
    assert "correctly classified prompts / all prompts (accuracy): 4/5 correct" in report
    assert "balanced accuracy 83.3%" in report


def test_seed_topics_applied_first_without_llm_then_refined(tmp_path):
    from ct_generator.loop import load_seed_topics
    prev = tmp_path / "prev"
    prev.mkdir()
    (prev / "result.json").write_text(json.dumps({"best_topics": [
        {"name": "Investing", "description": "stocks crypto"}]}))
    seed = load_seed_topics(prev)
    assert seed == [Topic("Investing", "stocks crypto")]

    chat = ScriptedChat(
        [{"name": "Investing", "description": "stocks crypto"}, {"name": "Politics", "description": "vote"}],
    )
    tuner, mgmt, _, _ = make(tmp_path, chat, start_topics=2, max_topics=2)
    result = tuner.run(TUNING, [], seed_topics=seed)
    assert result.stop_reason.startswith("target score") and result.iterations == 2
    assert len(chat.calls) == 1  # iteration 1 used the seed, no LLM call
    rows = [json.loads(l) for l in (tmp_path / "run" / "iterations.jsonl").read_text().splitlines()]
    assert rows[0]["seeded"] is True and rows[1]["seeded"] is False
    # The first LLM call refines from the seed's measured results.
    assert "    - Investing: stocks crypto" in chat.calls[0][1]["content"]
    assert "1 (seed)" in (tmp_path / "run" / "report.md").read_text()


def test_seed_topics_validated_before_any_write(tmp_path):
    import pytest
    from ct_generator.config import ConfigError
    from ct_generator.loop import load_seed_topics
    f = tmp_path / "seed.json"
    f.write_text(json.dumps([{"name": f"T{i}", "description": "x"} for i in range(3)]))
    tuner, mgmt, _, _ = make(tmp_path, ScriptedChat(), start_topics=1, max_topics=2)
    with pytest.raises(ConfigError, match="max_topics"):
        tuner.run(TUNING, [], seed_topics=load_seed_topics(f))
    assert not (tmp_path / "run" / "original_profile.json").exists()

    # Falls back to the best iteration when a run never wrote result.json.
    crashed = tmp_path / "crashed"
    crashed.mkdir()
    (crashed / "iterations.jsonl").write_text("\n".join(json.dumps(r) for r in [
        {"topics": [{"name": "A", "description": "a"}], "tuning": {"score": 0.5}},
        {"topics": [{"name": "B", "description": "b"}], "tuning": {"score": 0.8}},
    ]))
    assert load_seed_topics(crashed) == [Topic("B", "b")]


def test_one_failed_llm_iteration_is_skipped_not_fatal(tmp_path):
    bad = [{"name": "A", "description": "x" * 400}]
    # iteration 1 ok; iteration 2: 3 invalid attempts -> skipped; iteration 3 reaches the target
    chat = ScriptedChat([INVEST], bad, bad, bad, [INVEST, POLITICS])
    tuner, mgmt, _, _ = make(tmp_path, chat, max_iterations=4, start_topics=2, max_topics=2)
    result = tuner.run(TUNING, [])
    assert result.stop_reason.startswith("target score") and result.iterations == 3
    rows = [json.loads(l) for l in (tmp_path / "run" / "iterations.jsonl").read_text().splitlines()]
    assert rows[1]["skipped"].startswith("LLM failed")


def test_two_failed_llm_iterations_in_a_row_stop(tmp_path):
    bad = [{"name": "A", "description": "x" * 400}]
    tuner, _, _, _ = make(tmp_path, ScriptedChat([INVEST], bad), max_iterations=5, patience=5)
    result = tuner.run(TUNING, [])
    assert result.stop_reason.startswith("LLM failed") and "2 iterations in a row" in result.stop_reason
    assert result.best_iteration == 1 and result.report  # best set kept and reported
