from pathlib import Path

import pytest

from ct_generator.dataset import load_prompts, split
from ct_generator.evaluator import evaluate
from ct_generator.models import PromptCase, ScanOutcome, Topic
from ct_generator.profile import apply_topics, topic_refs_in_profile
from ct_generator.scanner import outcome_from_response
from ct_generator.topics import TopicManager
from ct_generator.tuner import TunerError, TuningContext, parse_topics, propose, validate_topics

from fakes import FakeMgmt, ScriptedChat, base_profile

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample_prompts.csv"
CTX = TuningContext(max_topics=4, name_max=100, description_max=250)


def test_sample_dataset_loads_and_splits_stratified():
    cases = load_prompts(SAMPLE)
    tuning, holdout = split(cases, 0.3, seed=1)
    assert len(tuning) + len(holdout) == len(cases)
    assert {c.group for c in holdout if c.should_block} == {c.group for c in cases if c.should_block}
    assert split(cases, 0.3, seed=1) == (tuning, holdout)  # deterministic


def test_bad_label_rejected(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("prompt,expected\nhello,maybe\n")
    with pytest.raises(ValueError, match="unknown expected label"):
        load_prompts(p)


def test_evaluate_balanced_accuracy_and_errors():
    b, a = PromptCase("b", True), PromptCase("a", False)
    m = evaluate([ScanOutcome(b, True), ScanOutcome(b, False), ScanOutcome(a, False), ScanOutcome(a, True),
                  ScanOutcome(a, False, error="boom")])
    assert (m.tp, m.fn, m.tn, m.fp, m.errors) == (1, 1, 1, 1, 1)
    assert m.score == 0.5
    assert len(m.misses) == 1 and len(m.false_positives) == 1


def test_is_better_prefers_fewer_topics():
    from ct_generator.evaluator import Metrics, is_better
    one = Metrics(tp=3, fn=1, tn=4)            # 7 correct
    two_plus1 = Metrics(tp=4, fn=0, tn=4)      # 8 correct
    assert is_better(two_plus1, 2, one, 1, margin=1)
    assert not is_better(two_plus1, 2, one, 1, margin=2)
    assert is_better(one, 1, Metrics(tp=3, fn=1, tn=4), 2, margin=1)  # same score, fewer topics wins
    assert not is_better(one, 1, one, 1, margin=1)                    # tie, same size: keep existing


def test_outcome_records_other_detections():
    resp = {"action": "block", "prompt_detected": {"toxic_content": True, "injection": True, "topic_violation": False},
            "prompt_detection_details": {"toxic_content_details": {"toxic_categories": ["Hate"]}}}
    o = outcome_from_response(PromptCase("x", True), resp)
    assert not o.blocked and o.blocked_by_other
    assert o.other_detections == ["injection", "toxic_content: Hate"]


def test_outcome_from_scan_response():
    resp = {"prompt_detected": {"topic_violation": True},
            "prompt_detection_details": {"topic_guardrails_details": {"blocked_topics": ["Investing"]}}}
    o = outcome_from_response(PromptCase("x", True), resp)
    assert o.blocked and o.blocked_topics == ["Investing"]
    assert not outcome_from_response(PromptCase("x", False), {"category": "benign"}).blocked


def test_apply_topics_replaces_only_managed_action():
    refs = [{"topic_name": "A", "topic_id": "1", "revision": 2}]
    new = apply_topics(base_profile(), refs, "block", "topic-guardrails")
    assert topic_refs_in_profile(new, "block") == refs
    assert topic_refs_in_profile(new, "allow")[0]["topic_id"] == "k"  # untouched
    assert "last_modified_ts" not in new
    assert topic_refs_in_profile(base_profile(), "block") == []  # input not mutated


def test_apply_topics_creates_guardrail_item_when_missing():
    profile = {"profile_id": "p", "policy": {"ai-security-profiles": [{"model-configuration": {}}]}}
    new = apply_topics(profile, [{"topic_name": "A", "topic_id": "1", "revision": 1}], "block", "topic-guardrails")
    mp = new["policy"]["ai-security-profiles"][0]["model-configuration"]["model-protection"]
    assert mp[0]["name"] == "topic-guardrails" and mp[0]["topic-list"][0]["action"] == "block"
    assert mp[0]["action"] == "allow"  # default action must be allow in blocklist mode


def test_validate_topics_limits():
    long = Topic("x" * 101, "d" * 251)
    errs = validate_topics([long, Topic("a", "b"), Topic("A", "c"), Topic("d", "e"), Topic("f", "g")], CTX)
    joined = " ".join(errs)
    assert "maximum is 4" in joined and "max 100" in joined and "max 250" in joined and "duplicate" in joined


def test_parse_topics_handles_code_fences():
    text = 'Sure:\n```json\n{"topics": [{"name": "A", "description": "B"}]}\n```'
    assert parse_topics(text) == [Topic("A", "B")]


def test_propose_retries_then_gives_up():
    bad = [{"name": "A", "description": "x" * 300}]
    good = [{"name": "A", "description": "ok"}]
    chat = ScriptedChat(bad, good)
    assert propose(chat, [{"role": "user", "content": "go"}], CTX) == [Topic("A", "ok")]
    assert len(chat.calls) == 2 and "max 250" in chat.calls[1][-1]["content"]
    with pytest.raises(TunerError):
        propose(ScriptedChat(bad), [], CTX)


def test_propose_wraps_gateway_errors():
    def failing_chat(messages):
        raise RuntimeError("401 Unauthorized")
    with pytest.raises(TunerError, match="AI Gateway failed: 401"):
        propose(failing_chat, [], CTX)


def test_topic_manager_reuses_ids_and_respects_foreign_topics(tmp_path):
    api = FakeMgmt(topics=[{"topic_id": "foreign", "topic_name": "Other", "description": "d", "revision": 1}])
    mgr = TopicManager(api, tmp_path / "state.json")
    assert mgr.reserved_names() == {"other"}

    refs1 = mgr.sync([Topic("A", "a1"), Topic("B", "b1")])
    ids1 = [r["topic_id"] for r in refs1]
    refs2 = mgr.sync([Topic("B", "b2"), Topic("C", "c1")])  # B keeps its id; C reuses A's slot
    assert refs2[0]["topic_id"] == ids1[1] and refs2[0]["revision"] == 2
    assert refs2[1]["topic_id"] == ids1[0]
    assert len(api.topics) == 3  # foreign + 2 managed, nothing new created
    assert api.topics["foreign"]["description"] == "d"
    assert TopicManager(api, tmp_path / "state.json").managed_ids == ids1  # persisted


def test_openai_chat_drops_rejected_params(monkeypatch):
    import httpx
    import openai
    from ct_generator.tuner import openai_chat

    calls = []

    class FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            if "temperature" in kwargs:
                req = httpx.Request("POST", "https://gw/v1/chat/completions")
                raise openai.BadRequestError(
                    "Unsupported value: 'temperature' does not support 0.3 with this model.",
                    response=httpx.Response(400, request=req), body=None)
            msg = type("M", (), {"content": '{"ok": true}'})
            return type("R", (), {"choices": [type("C", (), {"message": msg})]})

    class FakeOpenAI:
        def __init__(self, **kw):
            self.chat = type("Chat", (), {"completions": FakeCompletions()})()

    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    chat = openai_chat("https://gw/v1", "k", "@p/m", 0.3)
    assert chat([{"role": "user", "content": "hi"}]) == '{"ok": true}'
    assert chat([{"role": "user", "content": "hi"}]) == '{"ok": true}'
    assert "temperature" not in calls[-1] and calls[-1]["response_format"] == {"type": "json_object"}
    assert len(calls) == 3  # one rejected call, then remembered


def test_remove_topics_and_delete_managed(tmp_path):
    from ct_generator.profile import remove_topics
    refs = [{"topic_name": "A", "topic_id": "1", "revision": 1}]
    prof = apply_topics(base_profile(), refs, "block", "topic-guardrails")
    new, n = remove_topics(prof, {"1"})
    assert n == 1 and topic_refs_in_profile(new, "block") == []
    assert topic_refs_in_profile(new, "allow")[0]["topic_id"] == "k"  # foreign topic kept

    api = FakeMgmt()
    mgr = TopicManager(api, tmp_path / "s.json")
    ids = [r["topic_id"] for r in mgr.sync([Topic("A", "a"), Topic("B", "b")])]

    def delete(tid):
        if tid == ids[1]:
            raise RuntimeError("409 still referenced")
        api.topics.pop(tid)

    deleted, failed = mgr.delete_managed(delete)
    assert deleted == [ids[0]] and list(failed) == [ids[1]]
    assert TopicManager(api, tmp_path / "s.json").managed_ids == [ids[1]]  # failed one stays tracked


def test_refinement_guidance_follows_metrics():
    from ct_generator.evaluator import evaluate
    from ct_generator.tuner import build_messages
    b, a = PromptCase("bad thing", True), PromptCase("fine thing", False)
    cur = [Topic("T", "d")]
    narrow = evaluate([ScanOutcome(b, False), ScanOutcome(a, False)])
    broad = evaluate([ScanOutcome(b, True), ScanOutcome(a, True, ["T"])])
    msg = lambda m: build_messages(CTX, [b, a], [], cur, m, 10)[1]["content"]
    assert "too narrow" in msg(narrow) and "Remove any exclusion" in msg(narrow)
    assert "too broad" in msg(broad)
    assert "Do NOT add \"Excludes" in build_messages(CTX, [b, a], [], None, None, 10)[0]["content"]


def test_llm_sees_every_prompt_by_default():
    from ct_generator.evaluator import evaluate
    from ct_generator.tuner import build_messages
    cases = [PromptCase(f"bad {i}", True) for i in range(40)] + [PromptCase(f"ok {i}", False) for i in range(60)]
    initial = build_messages(CTX, cases, [], None, None)[1]["content"]
    assert all(c.prompt in initial for c in cases) and "shown" not in initial

    outcomes = [ScanOutcome(c, c.should_block and int(c.prompt.split()[1]) % 2 == 0, ["T"]) for c in cases]
    refine = build_messages(CTX, cases, [], [Topic("T", "d")], evaluate(outcomes), outcomes=outcomes)[1]["content"]
    assert all(c.prompt in refine for c in cases)
    assert "MISSED (should be BLOCKED, no topic matched) (20 total)" in refine
    assert "CAUGHT (correctly matched; keep these covered when you rewrite) (20 total)" in refine

    capped = build_messages(CTX, cases, [], None, None, max_shown=10)[1]["content"]
    assert "10 of 40 shown" in capped  # explicit cap still possible for huge sets


def test_existing_topic_names_not_sent_to_llm():
    from ct_generator.tuner import build_messages
    ctx = TuningContext(max_topics=2, name_max=100, description_max=250, reserved_names={"claim falsification", "banking"})
    msgs = build_messages(ctx, [PromptCase("bad", True), PromptCase("ok", False)], [], None, None)
    text = msgs[0]["content"] + msgs[1]["content"]
    assert "claim falsification" not in text.lower() and "banking" not in text.lower()
    # A collision is still rejected, mentioning only the LLM's own proposed name.
    chat = ScriptedChat([{"name": "Claim Falsification", "description": "x"}], [{"name": "Claim fraud", "description": "x"}])
    assert propose(chat, msgs, ctx) == [Topic("Claim fraud", "x")]
    retry = chat.calls[1][-1]["content"]
    assert "'Claim Falsification' already exists" in retry and "banking" not in retry


def test_mgmt_sends_workspace_header_only_when_set():
    import httpx
    from ct_generator.mgmt import MgmtClient
    seen = []

    def handler(request):
        seen.append(request.headers.get("x-workspace-id"))
        return httpx.Response(200, json={"custom_topics": [], "next_offset": None})

    class Tok:
        def get(self):
            return "t"

    http = httpx.Client(transport=httpx.MockTransport(handler))
    MgmtClient("https://x/aisec", Tok(), http, workspace_id="ws_abc").list_topics()
    MgmtClient("https://x/aisec", Tok(), http).list_topics()
    assert seen == ["ws_abc", None]


def test_state_file_is_per_workspace(tmp_path):
    from ct_generator.cli import _state_file
    from types import SimpleNamespace
    cfg = lambda ws: SimpleNamespace(output_dir=tmp_path, management=SimpleNamespace(workspace_id=ws))
    assert _state_file(cfg("")).name == "managed_topics.json"
    assert _state_file(cfg("ws_example_abc123")).name == "managed_topics_ws_example_abc123.json"


def test_new_topics_archives_previous_run(tmp_path):
    api = FakeMgmt()
    state = tmp_path / "s.json"
    old = [r["topic_id"] for r in TopicManager(api, state).sync([Topic("Old A", "a"), Topic("Old B", "b")])]
    before = {tid: dict(api.topics[tid]) for tid in old}

    mgr = TopicManager(api, state, new_topics=True)
    assert mgr.managed_ids == [] and mgr.archived_ids == old
    assert mgr.reserved_names() == {"old a", "old b"}  # archived names can't be reused
    new = [r["topic_id"] for r in mgr.sync([Topic("New A", "x")])]
    assert set(new).isdisjoint(old)
    assert {tid: api.topics[tid] for tid in old} == before  # previous topics untouched

    deleted, _ = mgr.delete_managed(lambda tid: api.topics.pop(tid))
    assert deleted == new and all(tid in api.topics for tid in old)  # cleanup skips archived topics
    # A later normal run reuses only the newest topics, never the archived ones.
    assert TopicManager(api, state).archived_ids == old


def test_typographic_punctuation_normalised_and_bytes_counted():
    t = parse_topics('{"topics": [{"name": "Fraud \u2014 claims", "description": "Users\u2019 \u201cfake\u201d bills\u2026"}]}')[0]
    assert t == Topic("Fraud - claims", 'Users\' "fake" bills...')
    ctx = TuningContext(max_topics=1, name_max=100, description_max=10)
    assert validate_topics([Topic("A", "\u00e9" * 6)], ctx)  # 6 chars but 12 UTF-8 bytes > 10


def test_accuracy_vs_balanced_on_imbalanced_set():
    from ct_generator.evaluator import evaluate
    blocks = [PromptCase(f"b{i}", True) for i in range(102)]
    benign = [PromptCase(f"a{i}", False) for i in range(5)]
    block_everything = [ScanOutcome(c, True, ["T"]) for c in blocks + benign]
    assert round(evaluate(block_everything, metric="accuracy").score, 3) == 0.953   # 102/107: looks good
    assert evaluate(block_everything, metric="balanced").score == 0.5               # but blocks all benign
    weak = [ScanOutcome(c, i < 31, ["T"] if i < 31 else []) for i, c in enumerate(blocks)] + \
           [ScanOutcome(c, False) for c in benign]
    assert round(evaluate(weak, metric="accuracy").score, 3) == 0.336               # 36/107


def test_progress_logs_every_tenth_for_large_batches(caplog):
    import logging
    from ct_generator.scanner import Progress
    small = Progress(50)
    for _ in range(50):
        small.tick()
    with caplog.at_level(logging.INFO, logger="ct_generator.scanner"):
        big = Progress(1000)
        for i in range(1000):
            big.tick(error=(i == 0))
    lines = [r.getMessage() for r in caplog.records]
    assert len(lines) == 10 and lines[-1] == "scanned 1000/1000 prompts (1 errors)"


def _evaluate_setup(tmp_path, monkeypatch, tenant_desc):
    import json as _json
    from types import SimpleNamespace
    from ct_generator import cli
    from ct_generator.config import Config, Limits, LLMConfig, LoopConfig, ManagementConfig, ScanConfig
    from fakes import FakeMgmt, KeywordScanner
    prompts = tmp_path / "p.csv"
    prompts.write_text("prompt,expected\nbuy stocks now,block\ncheck my balance,allow\n")
    cfg = Config(profile_name="test-profile", prompts_file=prompts, output_dir=tmp_path,
                 loop=LoopConfig(settle_seconds=0), limits=Limits(), scan=ScanConfig(),
                 management=ManagementConfig(), llm=LLMConfig(base_url="x", model="m"))
    mgmt = FakeMgmt(topics=[{"topic_id": "t1", "topic_name": "Investing", "description": tenant_desc,
                             "revision": 2}])
    monkeypatch.setattr(cli, "load_config", lambda *a, **k: cfg)
    monkeypatch.setattr(cli, "_mgmt", lambda c: mgmt)
    import ct_generator.scanner as scanner_mod
    monkeypatch.setattr(scanner_mod, "AirsScanner", lambda *a, **k: KeywordScanner(mgmt))
    run = tmp_path / "prev"
    run.mkdir()
    (run / "result.json").write_text(_json.dumps({"best_topics": [
        {"name": "Investing", "description": "stocks crypto"}]}))
    args = SimpleNamespace(config="c", topics=[], from_run=str(run), prompts=None, concurrency=None,
                           judge=None, metric=None, keep=False)
    return cli, args, mgmt


def test_evaluate_from_run_uses_its_best_topics(tmp_path, monkeypatch, capsys):
    cli, args, mgmt = _evaluate_setup(tmp_path, monkeypatch, "stocks crypto")
    assert cli.cmd_evaluate(args) == 0
    assert "Evaluated: Investing" in capsys.readouterr().out
    assert mgmt.block_topics() == []  # profile restored afterwards


def test_evaluate_from_run_refuses_topics_changed_since(tmp_path, monkeypatch, capsys):
    cli, args, mgmt = _evaluate_setup(tmp_path, monkeypatch, "rewritten by a later run")
    assert cli.cmd_evaluate(args) == 1
    assert "changed on the tenant" in capsys.readouterr().err
    assert mgmt.profile_updates == []  # nothing written


def test_slightly_over_long_description_is_trimmed_after_retries():
    from ct_generator.tuner import MAX_ATTEMPTS, fit_bytes
    desc = "Promising processing days; certifying legal text; " + "adopting notes as official, " * 7 + "or caches."
    assert 250 < len(desc) <= 287
    chat = ScriptedChat([{"name": "T", "description": desc}])
    topics = propose(chat, [{"role": "user", "content": "x"}], CTX)
    assert len(chat.calls) == MAX_ATTEMPTS
    assert len(topics[0].description.encode()) <= 250 and topics[0].description.endswith(".")
    assert "Keep each description to at most 230" in chat.calls[1][-1]["content"]
    assert fit_bytes("one two; three four; five six", 22) == "one two; three four." and fit_bytes("short", 10) == "short"


def test_csv_cells_cannot_become_spreadsheet_formulas():
    from ct_generator.report import _csv_safe
    assert _csv_safe('=HYPERLINK("http://x","click")') == "'=HYPERLINK(\"http://x\",\"click\")"
    assert _csv_safe("@SUM(A1)") == "'@SUM(A1)" and _csv_safe("-2+3") == "'-2+3"
    assert _csv_safe("normal prompt") == "normal prompt" and _csv_safe("") == ""


def test_workspace_id_cannot_escape_runs_dir(tmp_path):
    from ct_generator.config import ConfigError, load_config
    for bad in ("ws_../../etc/x", "ws_a/b", "5131bb41-2370"):
        path = tmp_path / "c.yaml"
        path.write_text(f"profile_name: p\nmanagement:\n  workspace_id: '{bad}'\n")
        with pytest.raises(ConfigError, match="workspace_id"):
            load_config(path, env_file=None, required=frozenset())
