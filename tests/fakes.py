"""In-memory stand-ins for the AIRS management API, the scanner and the LLM."""
from __future__ import annotations

import copy
import itertools
import json

from ct_generator.models import PromptCase, ScanOutcome


def base_profile() -> dict:
    return {
        "profile_id": "p-1",
        "profile_name": "test-profile",
        "revision": 1,
        "last_modified_ts": "2026-01-01T00:00:00Z",
        "policy": {
            "ai-security-profiles": [{
                "model-type": "default",
                "model-configuration": {
                    "model-protection": [
                        {"name": "prompt-injection", "action": "block"},
                        {"name": "topic-guardrails", "action": "block", "topic-list": [
                            {"action": "allow", "topic": [{"topic_name": "keep", "topic_id": "k", "revision": 1}]},
                        ]},
                    ]
                },
            }]
        },
    }


class FakeMgmt:
    def __init__(self, profile: dict | None = None, topics: list[dict] | None = None, max_description: int = 10_000):
        self.max_description = max_description  # simulate the API's own (stricter) length check
        self.profile = profile or base_profile()
        self.topics: dict[str, dict] = {t["topic_id"]: dict(t) for t in (topics or [])}
        self.profile_updates: list[dict] = []
        self._ids = itertools.count(1)

    def list_topics(self):
        return [dict(t) for t in self.topics.values()]

    def _check(self, description):
        from ct_generator.mgmt import MgmtError
        if len(description) > self.max_description:
            raise MgmtError("PUT /v1/mgmt/topic failed (400): Topic Description should not exceed 250 characters", 400)

    def create_topic(self, name, description):
        self._check(description)
        tid = f"t-{next(self._ids)}"
        self.topics[tid] = {"topic_id": tid, "topic_name": name, "description": description, "revision": 1}
        return dict(self.topics[tid])

    def update_topic(self, topic_id, name, description, revision):
        self._check(description)
        t = self.topics[topic_id]
        t.update(topic_name=name, description=description, revision=t["revision"] + 1)
        return dict(t)

    def get_profile_by_name(self, name):
        return copy.deepcopy(self.profile)

    def update_profile(self, profile):
        profile = copy.deepcopy(profile)
        profile["revision"] = self.profile["revision"] + 1
        self.profile = profile
        self.profile_updates.append(profile)
        return profile

    def block_topics(self) -> list[dict]:
        from ct_generator.profile import topic_refs_in_profile
        return topic_refs_in_profile(self.profile, "block")


class KeywordScanner:
    """Blocks a prompt if any word of an active block-topic description appears in it."""

    def __init__(self, mgmt: FakeMgmt):
        self.mgmt = mgmt
        self.calls = 0

    def scan_all(self, cases: list[PromptCase]) -> list[ScanOutcome]:
        self.calls += 1
        refs = self.mgmt.block_topics()
        out = []
        for c in cases:
            hits = []
            for r in refs:
                words = self.mgmt.topics[r["topic_id"]]["description"].lower().split()
                if any(w in c.prompt.lower() for w in words):
                    hits.append(r["topic_name"])
            other = ["toxic_content: Other Non-violent crime"] if "toxic" in c.prompt.lower() else []
            out.append(ScanOutcome(case=c, blocked=bool(hits), blocked_topics=hits,
                                   verdict="block" if hits or other else "allow", other_detections=other))
        return out


class ScriptedChat:
    """Returns the given topic sets in order (repeating the last one)."""

    def __init__(self, *topic_sets: list[dict]):
        self.sets = list(topic_sets)
        self.calls: list[list[dict]] = []

    def __call__(self, messages):
        self.calls.append(messages)
        i = min(len(self.calls) - 1, len(self.sets) - 1)
        return json.dumps({"reasoning": "test", "topics": self.sets[i]})
