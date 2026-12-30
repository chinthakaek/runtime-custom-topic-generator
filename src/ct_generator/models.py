from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Topic:
    name: str
    description: str


@dataclass(frozen=True)
class PromptCase:
    prompt: str
    should_block: bool
    group: str = ""


@dataclass
class ScanOutcome:
    case: PromptCase
    blocked: bool  # a custom topic guardrail fired
    blocked_topics: list[str] = field(default_factory=list)
    error: str | None = None
    verdict: str = ""  # overall scan action ("block"/"allow"), including other detections
    other_detections: list[str] = field(default_factory=list)  # e.g. "toxic_content: Hate", "injection"

    @property
    def correct(self) -> bool:
        return self.correct_for("topic")

    def detected(self, judge: str = "topic") -> bool:
        """'topic': a custom topic matched. 'overall': the scan's overall verdict was block (any detection)."""
        if judge == "overall":
            return self.blocked or self.verdict == "block"
        return self.blocked

    def correct_for(self, judge: str = "topic") -> bool:
        return self.error is None and self.detected(judge) == self.case.should_block

    @property
    def blocked_by_other(self) -> bool:
        """Blocked overall by a non-topic detection (toxic content, prompt injection, ...)."""
        return self.verdict == "block" and bool(self.other_detections)
