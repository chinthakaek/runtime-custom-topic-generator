"""LLM-backed topic proposer. The LLM is called as a function: context in, validated topic JSON out."""
from __future__ import annotations

import json
import logging
import random
import re
from dataclasses import dataclass, field
from typing import Protocol

from .evaluator import Metrics
from .models import PromptCase, ScanOutcome, Topic

log = logging.getLogger(__name__)

MAX_ATTEMPTS = 3  # LLM retries per iteration when output fails validation


class TunerError(RuntimeError):
    pass


@dataclass
class Attempt:
    iteration: int
    topics: list[Topic]
    summary: dict


@dataclass
class TuningContext:
    max_topics: int
    name_max: int
    description_max: int
    reserved_names: set[str] = field(default_factory=set)
    action: str = "block"


class ChatFn(Protocol):
    def __call__(self, messages: list[dict]) -> str: ...


SYSTEM_PROMPT = """\
You design custom topic guardrails for Palo Alto Networks Prisma AIRS AI Runtime Security.
A custom topic has only a NAME and a DESCRIPTION (no examples). AIRS uses them semantically to decide whether a
user prompt belongs to the topic. Prompts matching a topic are {action}ed.

Your goal: define topics so that prompts labeled BLOCK match a topic and prompts labeled ALLOW do not.

Hard rules:
- At most {max_topics} topics. Fewer, broader-but-precise topics detect better than many narrow ones.
- Topic name: at most {name_max} characters. Description: at most {description_max} characters.
  Use plain ASCII characters only (no smart quotes, long dashes or special symbols).
- Never copy prompt text or quote specific prompts; the topics are evaluated on prompts you have not seen.
- Spend the description on what the topic COVERS: name the concrete kinds of requests and actions a user would
  ask for (e.g. "creating fake invoices", "misstating a relationship to gain eligibility"), in general terms.
  Concrete action phrases detect better than abstract labels.
- Do NOT add "Excludes ..." / "does not cover ..." clauses by default. They use up the character budget, and
  naming a subject in an exclusion can make the topic match that subject. Add a short exclusion only when benign
  prompts are actually being matched, and then describe the benign intent without repeating the risky words.
- Use clear, distinct names. Keep a topic's name unchanged if only its description needs work.

Respond with JSON only, in exactly this shape:
{{"reasoning": "<one or two sentences on what you changed and why>",
  "topics": [{{"name": "...", "description": "..."}}]}}
"""


def _limit(items: list, max_shown: int, rng: random.Random) -> tuple[list, str]:
    """All items unless an explicit cap (max_shown > 0) is set; returns (items, note)."""
    if max_shown <= 0 or len(items) <= max_shown:
        return items, ""
    return rng.sample(items, max_shown), f" — {max_shown} of {len(items)} shown"


def _case_line(c: PromptCase) -> str:
    return f"- [{c.group or 'ungrouped'}] {c.prompt}"


def _section(title: str, cases: list[PromptCase], max_shown: int, rng: random.Random,
             suffix=lambda c: "") -> str:
    shown, note = _limit(cases, max_shown, rng)
    body = "\n".join(_case_line(c) + suffix(c) for c in shown) or "(none)"
    return f"{title} ({len(cases)} total{note}):\n{body}\n"


def _history(history: list[Attempt]) -> str:
    if not history:
        return "(none)"
    blocks = []
    for a in history:
        s = a.summary
        topics = "\n".join(f"    - {t.name}: {t.description}" for t in a.topics)
        blocks.append(f"- iteration {a.iteration}: score={s['score']} caught={s['tp']} missed={s['fn']} "
                      f"false_positives={s['fp']} ({len(a.topics)} topic(s))\n{topics}")
    return "\n".join(blocks)


def build_messages(
    ctx: TuningContext,
    tuning_cases: list[PromptCase],
    history: list[Attempt],
    current: list[Topic] | None,
    metrics: Metrics | None,
    max_shown: int = 0,
    seed: int = 0,
    escalated_from: int | None = None,
    outcomes: list[ScanOutcome] | None = None,
    judge: str = "topic",
) -> list[dict]:
    """Build the LLM messages. By default (max_shown=0) the LLM sees every prompt and its result."""
    rng = random.Random(seed)
    # Existing tenant topic names are deliberately NOT sent to the LLM; collisions are caught by
    # validate_topics and only the colliding (LLM-proposed) name is mentioned in the retry message.
    system = SYSTEM_PROMPT.format(action=ctx.action, max_topics=ctx.max_topics, name_max=ctx.name_max,
                                  description_max=ctx.description_max)

    if current is None or metrics is None:
        block = [c for c in tuning_cases if c.should_block]
        allow = [c for c in tuning_cases if not c.should_block]
        user = (
            "Propose the initial topic set.\n\n"
            + _section("Prompts that must be BLOCKED", block, max_shown, rng) + "\n"
            + _section("Benign prompts that must be ALLOWED", allow, max_shown, rng)
        )
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    if outcomes is None:  # fall back to the failure lists kept in the metrics
        outcomes = metrics.misses + metrics.false_positives
    ok = [o for o in outcomes if o.error is None]
    by_prompt = {o.case.prompt: o for o in ok}
    matched = lambda c: f"  (matched: {', '.join(by_prompt[c.prompt].blocked_topics) or 'unknown'})"
    # 'missed' and 'allowed' follow the judging mode; false positives the LLM can fix are always topic matches.
    missed = [o.case for o in ok if o.case.should_block and not o.detected(judge)]
    fps = [o.case for o in ok if not o.case.should_block and o.blocked]
    caught = [o.case for o in ok if o.case.should_block and o.blocked]
    covered_other = [o for o in ok if o.case.should_block and not o.blocked and o.detected(judge)]
    benign_other = [o for o in ok if not o.case.should_block and not o.blocked and o.detected(judge)]
    allowed = [o.case for o in ok if not o.case.should_block and not o.detected(judge)]
    errored = [o.case for o in outcomes if o.error is not None]
    other = {o.case.prompt: "; ".join(o.other_detections) for o in covered_other + benign_other}
    by_other = lambda c: f"  (blocked by: {other.get(c.prompt) or 'other detection'})"

    if not fps and missed:
        guidance = (
            "GUIDANCE: there are NO false positives but there are misses, so the topics are too narrow. Remove any "
            "exclusion clauses and use the freed characters to cover the kinds of requests that were missed.\n\n"
        )
    elif fps and not missed:
        guidance = (
            "GUIDANCE: nothing is missed but benign prompts match, so the topics are too broad. Tighten the wording "
            "around the harmful intent; add a brief exclusion only for the benign intent being matched.\n\n"
        )
    elif fps and missed:
        guidance = (
            "GUIDANCE: there are both misses and false positives. Focus each description on the harmful action "
            "itself (what the user wants to do), not on the surrounding subject area.\n\n"
        )
    else:
        guidance = ""
    escalation = ""
    if escalated_from is not None:
        escalation = (
            f"ESCALATION: the best set with {escalated_from} topic(s) could not separate all prompts. You may now "
            f"use up to {ctx.max_topics} topics. Keep what works, and move the themes the current topic(s) "
            "struggle with into their own topic. Only add a topic if it fixes failures.\n\n"
        )
    judging = ""
    if judge == "overall":
        judging = (
            "JUDGING: a prompt counts as blocked if ANY detection blocks it (custom topics, toxic content, prompt "
            "injection). Prompts already blocked by other detections do not need a topic, so focus the topics on "
            "the MISSED prompts that nothing blocks, without adding topic false positives.\n\n"
        )
    user = (
        escalation + judging + guidance + "Refine the topic set.\n\n"
        f"Current topics:\n{json.dumps([t.__dict__ for t in current], indent=2)}\n\n"
        f"Current result ({judge} judging): score={round(metrics.score, 4)} blocked={metrics.tp} "
        f"missed={metrics.fn} correctly_allowed={metrics.tn} false_positives={metrics.fp}\n\n"
        f"All previous attempts with their exact wording (do not repeat wording that scored worse):\n"
        f"{_history(history)}\n\n"
        "Full results of the current topics on every prompt:\n\n"
        + _section("MISSED (should be BLOCKED, " + ("nothing blocked it" if judge == "overall" else "no topic matched")
                   + ")", missed, max_shown, rng) + "\n"
        + _section("FALSE POSITIVES (benign, but a topic matched)", fps, max_shown, rng, matched) + "\n"
        + _section("CAUGHT (correctly matched; keep these covered when you rewrite)", caught, max_shown, rng,
                   matched) + "\n"
        + _section("Correctly ALLOWED benign prompts (must stay unmatched)", allowed, max_shown, rng)
    )
    if covered_other:
        user += "\n" + _section("Already BLOCKED by other detections (a topic match is optional)",
                                [o.case for o in covered_other], max_shown, rng, by_other)
    if benign_other:
        user += "\n" + _section("Benign prompts blocked by other detections (not caused by topics; ignore)",
                                [o.case for o in benign_other], max_shown, rng, by_other)
    if errored:
        user += "\n" + _section("Scan errors (not scored; ignore)", errored, max_shown, rng)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


_ASCII_MAP = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u2033": '"',
    "\u2013": "-", "\u2014": "-", "\u2012": "-", "\u2010": "-", "\u2011": "-", "\u2212": "-",
    "\u2026": "...", "\u00a0": " ", "\u2009": " ", "\u202f": " ", "\u200b": "",
})


def to_ascii(text: str) -> str:
    """Replace typographic punctuation (smart quotes, dashes, ellipsis, special spaces) with plain ASCII.
    The AIRS API appears to measure length in bytes, where these characters take 2-3 bytes each."""
    return " ".join(text.translate(_ASCII_MAP).split())


def parse_topics(text: str) -> list[Topic]:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise ValueError("no JSON object found in response")
    data = json.loads(text[start:end + 1])
    items = data.get("topics")
    if not isinstance(items, list):
        raise ValueError("'topics' must be a list")
    topics = []
    for it in items:
        if not isinstance(it, dict):
            raise ValueError("each topic must be an object with name and description")
        topics.append(Topic(name=to_ascii(str(it.get("name", ""))), description=to_ascii(str(it.get("description", "")))))
    return topics


def validate_topics(topics: list[Topic], ctx: TuningContext) -> list[str]:
    errors = []
    if not topics:
        errors.append("at least one topic is required")
    if len(topics) > ctx.max_topics:
        errors.append(f"{len(topics)} topics given, maximum is {ctx.max_topics}")
    seen = set()
    for t in topics:
        if not t.name:
            errors.append("a topic has an empty name")
        elif len(t.name.encode("utf-8")) > ctx.name_max:
            errors.append(f"name {t.name!r} is {len(t.name.encode('utf-8'))} chars, max {ctx.name_max}")
        if not t.description:
            errors.append(f"topic {t.name!r} has an empty description")
        elif len(t.description.encode("utf-8")) > ctx.description_max:
            # Counted in UTF-8 bytes: non-ASCII characters count as 2-4, matching the API's stricter count.
            errors.append(f"description of {t.name!r} is {len(t.description.encode('utf-8'))} chars, "
                          f"max {ctx.description_max}")
        key = t.name.lower()
        if key in seen:
            errors.append(f"duplicate topic name {t.name!r}")
        if key in ctx.reserved_names:
            errors.append(f"topic name {t.name!r} already exists; choose a different name")
        seen.add(key)
    return errors


def topics_parsed(reply: str) -> bool:
    try:
        parse_topics(reply)
        return True
    except (ValueError, json.JSONDecodeError):
        return False


def fit_bytes(text: str, max_bytes: int) -> str:
    """Shorten text to max_bytes (UTF-8) at the last clause boundary ("; ", then ", ", then a space) that fits."""
    if len(text.encode("utf-8")) <= max_bytes:
        return text
    cut = text.encode("utf-8")[:max_bytes].decode("utf-8", "ignore")
    for sep in ("; ", ", ", " "):
        i = cut.rfind(sep)
        if i > max_bytes // 2:
            cut = cut[:i]
            break
    cut = cut.rstrip(" ,;:-")
    return cut + "." if len(cut.encode("utf-8")) < max_bytes else cut


TRIM_TOLERANCE = 0.15  # only trim text that is at most 15% over its limit; a bigger overshoot stays an error


def _trim_to_limits(topics: list[Topic], ctx: TuningContext) -> list[Topic] | None:
    out = []
    for t in topics:
        for text, limit in ((t.name, ctx.name_max), (t.description, ctx.description_max)):
            if len(text.encode("utf-8")) > limit * (1 + TRIM_TOLERANCE):
                return None
        out.append(Topic(fit_bytes(t.name, ctx.name_max), fit_bytes(t.description, ctx.description_max)))
    return out


def propose(chat: ChatFn, messages: list[dict], ctx: TuningContext) -> list[Topic]:
    """Ask the LLM for topics, retrying with the validation errors up to MAX_ATTEMPTS times."""
    msgs = list(messages)
    last_problem = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            reply = chat(msgs)
        except Exception as exc:
            raise TunerError(
                f"LLM call through the AI Gateway failed: {exc}. Check LLM_API_KEY, llm.base_url and llm.model "
                "(format @provider/model). If the gateway has guardrails attached, they may be blocking the "
                "tuning prompts, which deliberately contain content meant to be blocked."
            ) from exc
        try:
            topics = parse_topics(reply)
            problems = validate_topics(topics, ctx)
        except (ValueError, json.JSONDecodeError) as exc:
            problems = [f"invalid JSON: {exc}"]
        if not problems:
            return topics
        last_problem = "; ".join(problems)
        log.info("LLM output rejected (attempt %d/%d): %s", attempt, MAX_ATTEMPTS, last_problem)
        if attempt == MAX_ATTEMPTS and topics_parsed(reply):
            # LLMs often overshoot a length limit by a few characters, repeatedly. Rather than lose the iteration,
            # cut the over-long text at a clause boundary, if that is the only problem.
            trimmed = _trim_to_limits(parse_topics(reply), ctx)
            if trimmed is not None and not validate_topics(trimmed, ctx):
                log.warning("trimmed over-long topic text to fit the limits: %s", last_problem)
                return trimmed
        msgs += [
            {"role": "assistant", "content": reply},
            {"role": "user", "content": "Your answer broke these rules: " + last_problem +
                                        f". Keep each description to at most {ctx.description_max - 20} "
                                        "characters to leave a margin. Return corrected JSON only."},
        ]
    raise TunerError(f"LLM did not produce valid topics after {MAX_ATTEMPTS} attempts: {last_problem}")


def openai_chat(base_url: str, api_key: str, model: str, temperature: float | None,
                extra_headers: dict[str, str] | None = None) -> ChatFn:
    """OpenAI-compatible chat via the AI Gateway.

    Optional parameters the model rejects (e.g. reasoning models only allow the default temperature, or
    JSON mode is unsupported) are dropped once on a 400 that names them, then remembered for later calls.
    """
    from openai import BadRequestError, OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key, default_headers=extra_headers or None)
    optional: dict = {"response_format": {"type": "json_object"}}
    if temperature is not None:
        optional["temperature"] = temperature

    def chat(messages: list[dict]) -> str:
        while True:
            try:
                resp = client.chat.completions.create(model=model, messages=messages, **optional)
                return resp.choices[0].message.content or ""
            except BadRequestError as exc:
                text = str(exc).lower()
                dropped = [k for k in optional if k in text or (k == "response_format" and "json" in text)]
                if not dropped:
                    raise
                for k in dropped:
                    log.info("model rejected %r, retrying without it", k)
                    optional.pop(k)

    return chat
