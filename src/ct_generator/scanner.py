from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

from .models import PromptCase, ScanOutcome

log = logging.getLogger(__name__)


class PromptScanner(Protocol):
    def scan_all(self, cases: list[PromptCase]) -> list[ScanOutcome]: ...


def outcome_from_response(case: PromptCase, resp: dict) -> ScanOutcome:
    """Interpret a scan response dict. 'blocked' means a custom topic guardrail fired on the prompt.

    Other detections (toxic content, prompt injection, ...) are recorded for reporting but never scored.
    """
    detected = resp.get("prompt_detected") or {}
    all_details = resp.get("prompt_detection_details") or {}
    topic_details = all_details.get("topic_guardrails_details") or {}
    others = []
    for name, hit in sorted(detected.items()):
        if not hit or name == "topic_violation":
            continue
        if name == "toxic_content":
            cats = (all_details.get("toxic_content_details") or {}).get("toxic_categories") or []
            others.append("toxic_content" + (f": {', '.join(cats)}" if cats else ""))
        else:
            others.append(name)
    return ScanOutcome(
        case=case,
        blocked=bool(detected.get("topic_violation")),
        blocked_topics=list(topic_details.get("blocked_topics") or []),
        verdict=str(resp.get("action") or ""),
        other_detections=others,
    )


class AirsScanner:
    """Runs prompts through the AIRS runtime API with the pan-aisecurity SDK."""

    def __init__(self, profile_name: str, api_key: str, api_endpoint: str | None = None, concurrency: int = 5):
        import aisecurity
        from aisecurity.generated_openapi_client.models.ai_profile import AiProfile
        from aisecurity.scan.inline.scanner import Scanner

        aisecurity.init(api_key=api_key, api_endpoint=api_endpoint)
        self._profile = AiProfile(profile_name=profile_name)
        self._scanner = Scanner()
        self._concurrency = max(1, concurrency)
        self._size_connection_pool()

    def _size_connection_pool(self) -> None:
        """The SDK keeps only 1 pooled connection per host, so parallel scans open and discard a connection
        each time ("Connection pool is full, discarding connection"), paying a TLS handshake per scan.
        Create the SDK's scan executor up front (it is otherwise created lazily, which races across threads)
        with a pool as large as our concurrency. Uses SDK internals, so failures just keep the SDK default."""
        try:
            from aisecurity.scan.inline.scan_executor import ScanExecutor
            from urllib3 import PoolManager

            executor = ScanExecutor()
            rest = executor.api_client.rest_client
            retries = rest.pool_manager.connection_pool_kw.get("retries")
            rest.pool_manager = PoolManager(maxsize=self._concurrency, retries=retries)
            self._scanner._scan_executor = executor
        except Exception as exc:
            log.debug("could not resize the SDK connection pool, keeping its default: %s", exc)

    def _scan_one(self, case: PromptCase) -> ScanOutcome:
        from aisecurity.scan.models.content import Content

        try:
            resp = self._scanner.sync_scan(ai_profile=self._profile, content=Content(prompt=case.prompt))
            return outcome_from_response(case, resp.to_dict())
        except Exception as exc:  # one failed scan must not abort the whole iteration
            log.warning("scan failed for prompt %r: %s", case.prompt[:60], exc)
            return ScanOutcome(case=case, blocked=False, error=str(exc))

    def scan_all(self, cases: list[PromptCase]) -> list[ScanOutcome]:
        progress = Progress(len(cases))

        def scan(case: PromptCase) -> ScanOutcome:
            outcome = self._scan_one(case)
            progress.tick(outcome.error is not None)
            return outcome

        with ThreadPoolExecutor(max_workers=self._concurrency) as pool:
            return list(pool.map(scan, cases))


class Progress:
    """Logs 'scanned X/N' about every 10% for batches of PROGRESS_MIN prompts or more (thread-safe)."""
    PROGRESS_MIN = 200

    def __init__(self, total: int):
        self.total = total
        self.done = self.errors = 0
        self.step = max(1, total // 10) if total >= self.PROGRESS_MIN else 0
        self._lock = threading.Lock()

    def tick(self, error: bool = False) -> None:
        with self._lock:
            self.done += 1
            self.errors += error
            if self.step and (self.done % self.step == 0 or self.done == self.total):
                log.info("scanned %d/%d prompts (%d errors)", self.done, self.total, self.errors)
