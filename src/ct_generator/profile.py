"""Pure functions for editing an AIProfileObject's topic guardrail configuration.

Schema (from the management OpenAPI spec):
  policy.ai-security-profiles[].model-configuration.model-protection[]  -> {name, action, topic-list}
  topic-list[]  -> {action: allow|block, topic: [{topic_name, topic_id, revision}]}
"""
from __future__ import annotations

import copy

READ_ONLY_FIELDS = ("last_modified_ts", "created_by", "updated_by")


def _topic_guardrail_item(model_protection: list, item_name: str, action: str) -> dict:
    for item in model_protection:
        if item.get("name") == item_name:
            return item
    for item in model_protection:  # fall back to whichever item already carries a topic-list
        if "topic-list" in item:
            return item
    # The item-level action is the DEFAULT for prompts matching no topic: blocklist mode needs default "allow"
    # (the API rejects default "block" with an empty allow list), allowlist mode needs default "block".
    item = {"name": item_name, "action": "allow" if action == "block" else "block", "topic-list": []}
    model_protection.append(item)
    return item


def apply_topics(profile: dict, topic_refs: list[dict], action: str, item_name: str) -> dict:
    """Return a copy of `profile` whose topic-list entry for `action` contains exactly `topic_refs`.

    Topic-list entries for other actions are left untouched.
    """
    new = copy.deepcopy(profile)
    for field in READ_ONLY_FIELDS:
        new.pop(field, None)
    sec_profiles = (new.get("policy") or {}).get("ai-security-profiles") or []
    if not sec_profiles:
        raise ValueError("profile has no policy.ai-security-profiles entry to attach topics to")

    refs = [{"topic_name": r["topic_name"], "topic_id": r["topic_id"], "revision": r["revision"]} for r in topic_refs]
    for sec in sec_profiles:
        model_cfg = sec.setdefault("model-configuration", {})
        mp = model_cfg.setdefault("model-protection", [])
        item = _topic_guardrail_item(mp, item_name, action)
        topic_list = item.setdefault("topic-list", [])
        entry = next((e for e in topic_list if e.get("action") == action), None)
        if entry is None:
            entry = {"action": action, "topic": []}
            topic_list.append(entry)
        entry["topic"] = copy.deepcopy(refs)
    return new


def remove_topics(profile: dict, topic_ids: set[str]) -> tuple[dict, int]:
    """Return (copy of profile without the given topic IDs in any topic-list entry, number removed)."""
    new = copy.deepcopy(profile)
    for field in READ_ONLY_FIELDS:
        new.pop(field, None)
    removed = 0
    for sec in (new.get("policy") or {}).get("ai-security-profiles") or []:
        for item in (sec.get("model-configuration") or {}).get("model-protection") or []:
            for entry in item.get("topic-list") or []:
                before = entry.get("topic") or []
                entry["topic"] = [t for t in before if t.get("topic_id") not in topic_ids]
                removed += len(before) - len(entry["topic"])
    return new, removed


def minimal_topic_profile(name: str, item_name: str = "topic-guardrails") -> dict:
    """A new profile with only topic guardrails enabled (structure mirrors profiles created in SCM)."""
    return {
        "profile_name": name,
        "revision": 0,
        "active": True,
        "policy": {
            "ai-security-profiles": [{
                "model-type": "default",
                "model-configuration": {
                    "latency": {"inline-timeout-action": "block", "max-inline-latency": 5},
                    "mask-data-in-storage": False,
                    "model-protection": [{
                        "name": item_name,
                        "action": "allow",  # default for non-matching prompts (blocklist mode)
                        "options": ["use-v2-model"],
                        "topic-list": [{"action": "allow", "topic": []}, {"action": "block", "topic": []}],
                    }],
                },
            }],
        },
    }


def topic_refs_in_profile(profile: dict, action: str) -> list[dict]:
    refs: list[dict] = []
    for sec in (profile.get("policy") or {}).get("ai-security-profiles") or []:
        for item in (sec.get("model-configuration") or {}).get("model-protection") or []:
            for entry in item.get("topic-list") or []:
                if entry.get("action") == action:
                    refs.extend(entry.get("topic") or [])
    return refs
