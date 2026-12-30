"""Keeps the tenant's custom topics in sync with the topic set proposed by the LLM.

The tool only ever edits topics it created itself. Their IDs are stored in a small state file
so later runs reuse them instead of creating new topics every time.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Protocol

from .models import Topic

log = logging.getLogger(__name__)


class TopicApi(Protocol):
    def list_topics(self) -> list[dict]: ...
    def create_topic(self, name: str, description: str) -> dict: ...
    def update_topic(self, topic_id: str, name: str, description: str, revision: int) -> dict: ...


class TopicManager:
    def __init__(self, api: TopicApi, state_file: Path, new_topics: bool = False):
        """new_topics=True archives the topics earlier runs created: they are never edited, reused or deleted
        again, and this run creates fresh topics instead."""
        self._api = api
        self._state_file = state_file
        state = self._load()
        self.managed_ids: list[str] = list(state.get("managed_topic_ids", []))
        self.archived_ids: list[str] = list(state.get("archived_topic_ids", []))
        if new_topics and self.managed_ids:
            log.info("archiving %d topic(s) from earlier runs; they will not be modified", len(self.managed_ids))
            self.archived_ids += [t for t in self.managed_ids if t not in self.archived_ids]
            self.managed_ids = []
            self._save()

    def _load(self) -> dict:
        if self._state_file.exists():
            return json.loads(self._state_file.read_text())
        return {}

    def _save(self) -> None:
        self._state_file.parent.mkdir(parents=True, exist_ok=True)
        self._state_file.write_text(json.dumps(
            {"managed_topic_ids": self.managed_ids, "archived_topic_ids": self.archived_ids}, indent=2))

    def _by_id(self) -> dict[str, dict]:
        return {t["topic_id"]: t for t in self._api.list_topics() if t.get("topic_id")}

    def reserved_names(self) -> set[str]:
        """Names of tenant topics we do not manage; the LLM must not reuse them."""
        managed = set(self.managed_ids)
        return {t["topic_name"].lower() for t in self._api.list_topics()
                if t.get("topic_id") not in managed and t.get("topic_name")}

    def delete_managed(self, delete_fn) -> tuple[list[str], dict[str, str]]:
        """Delete every managed topic via `delete_fn(topic_id)`. Returns (deleted ids, {id: error} for failures)."""
        existing = self._by_id()
        deleted, failed = [], {}
        for tid in list(self.managed_ids):
            if tid not in existing:
                deleted.append(tid)  # already gone
                continue
            try:
                delete_fn(tid)
                deleted.append(tid)
                log.info("deleted topic %r (%s)", existing[tid].get("topic_name"), tid)
            except Exception as exc:  # e.g. 409: still referenced by some profile
                failed[tid] = str(exc)
        self.managed_ids = [tid for tid in self.managed_ids if tid not in deleted]
        self._save()
        return deleted, failed

    def sync(self, topics: list[Topic]) -> list[dict]:
        """Create/update managed topics to match `topics`; return refs (name, id, revision) for the profile."""
        existing = self._by_id()
        self.managed_ids = [tid for tid in self.managed_ids if tid in existing]  # drop deleted topics
        # Slots are matched by name first (stable topics keep their ID), then filled in order.
        by_name = {existing[tid]["topic_name"].lower(): tid for tid in self.managed_ids}
        assigned: dict[int, str] = {}
        for i, t in enumerate(topics):
            tid = by_name.get(t.name.lower())
            if tid and tid not in assigned.values():
                assigned[i] = tid
        free = [tid for tid in self.managed_ids if tid not in assigned.values()]

        used_ids: list[str] = []
        for i, t in enumerate(topics):
            tid = assigned.get(i) or (free.pop(0) if free else None)
            if tid is None:
                created = self._api.create_topic(t.name, t.description)
                tid = created.get("topic_id")
                if not tid:
                    tid = next((x["topic_id"] for x in self._api.list_topics() if x.get("topic_name") == t.name), None)
                if not tid:
                    raise RuntimeError(f"created topic {t.name!r} but could not find its topic_id")
                self.managed_ids.append(tid)
                self._save()  # record immediately, so a later failure in this sync can't orphan the topic
                log.info("created topic %r (%s)", t.name, tid)
            else:
                cur = existing[tid]
                if cur.get("topic_name") != t.name or cur.get("description") != t.description:
                    self._api.update_topic(tid, t.name, t.description, int(cur.get("revision", 0)))
                    log.info("updated topic %r (%s)", t.name, tid)
            used_ids.append(tid)
        self._save()

        # Re-list so the profile references the current revision of each topic.
        latest = self._by_id()
        refs = []
        for tid, wanted in zip(used_ids, topics):
            if tid not in latest:
                raise RuntimeError(f"topic {tid} missing after sync")
            t = latest[tid]
            if (t.get("topic_name", "").strip() != wanted.name.strip()
                    or t.get("description", "").strip() != wanted.description.strip()):
                raise RuntimeError(f"topic {tid} did not save as requested: got {t.get('topic_name')!r}")
            refs.append({"topic_name": t["topic_name"], "topic_id": tid, "revision": int(t.get("revision", 0))})
        return refs
