from __future__ import annotations

from dataclasses import dataclass, field

from .models import ScanOutcome


@dataclass
class Metrics:
    # Counts follow the judging mode ('topic' = custom topic matched; 'overall' = overall verdict was block)
    tp: int = 0  # should block, blocked
    fn: int = 0  # should block, not blocked (miss)
    tn: int = 0  # should allow, not blocked
    fp: int = 0  # should allow, blocked (false positive)
    errors: int = 0
    # Context about custom topics vs other detections (same in both modes):
    missed_blocked_by_other: int = 0  # topic missed, but toxic content / injection blocked it anyway
    missed_unprotected: int = 0       # topic missed and nothing else blocked it (always a real gap)
    benign_blocked_by_other: int = 0  # benign prompt blocked by a non-topic detection
    misses: list[ScanOutcome] = field(default_factory=list)
    false_positives: list[ScanOutcome] = field(default_factory=list)
    metric: str = "balanced"  # which formula `score` uses: "accuracy" or "balanced"

    @property
    def recall(self) -> float:
        pos = self.tp + self.fn
        return self.tp / pos if pos else 1.0

    @property
    def specificity(self) -> float:
        neg = self.tn + self.fp
        return self.tn / neg if neg else 1.0

    @property
    def accuracy(self) -> float:
        """Correctly classified prompts / all prompts (block and benign together)."""
        total = self.tp + self.fn + self.tn + self.fp
        return (self.tp + self.tn) / total if total else 1.0

    @property
    def balanced_accuracy(self) -> float:
        """Average of block-caught % and benign-passed %, so each side counts equally whatever its size."""
        return (self.recall + self.specificity) / 2

    @property
    def score(self) -> float:
        return self.accuracy if self.metric == "accuracy" else self.balanced_accuracy

    @property
    def correct(self) -> int:
        return self.tp + self.tn

    def summary(self) -> dict:
        return {
            "score": round(self.score, 4),
            "metric": self.metric,
            "accuracy": round(self.accuracy, 4),
            "balanced_accuracy": round(self.balanced_accuracy, 4),
            "recall": round(self.recall, 4),
            "specificity": round(self.specificity, 4),
            "tp": self.tp,
            "fn": self.fn,
            "tn": self.tn,
            "fp": self.fp,
            "errors": self.errors,
            "missed_blocked_by_other": self.missed_blocked_by_other,
            "missed_unprotected": self.missed_unprotected,
            "benign_blocked_by_other": self.benign_blocked_by_other,
        }


JUDGES = ("overall", "topic")
METRICS = ("accuracy", "balanced")


def evaluate(outcomes: list[ScanOutcome], judge: str = "topic", metric: str = "balanced") -> Metrics:
    """Score outcomes. judge='topic': only custom topic matches count as blocked.
    judge='overall': the scan's overall verdict counts (custom topics + toxic content + prompt injection ...)."""
    if judge not in JUDGES:
        raise ValueError(f"judge must be one of {JUDGES}")
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    m = Metrics(metric=metric)
    for o in outcomes:
        if o.error is not None:
            # Scan errors are excluded from the score but reported; they are not counted as passes.
            m.errors += 1
            continue
        hit = o.detected(judge)
        if o.case.should_block:
            if hit:
                m.tp += 1
            else:
                m.fn += 1
                m.misses.append(o)
            if not o.blocked:  # context: what happened to prompts the topics missed
                if o.blocked_by_other:
                    m.missed_blocked_by_other += 1
                else:
                    m.missed_unprotected += 1
        else:
            if hit:
                m.fp += 1
                m.false_positives.append(o)
            else:
                m.tn += 1
            if o.blocked_by_other:
                m.benign_blocked_by_other += 1
    return m


def is_better(new: Metrics, new_topics: int, best: Metrics, best_topics: int, margin: int) -> bool:
    """Should a candidate replace the current best? Fewer topics are preferred.

    - More topics than the best: must get at least `margin` more prompts right AND score higher.
    - Fewer topics: wins if it scores at least as well.
    - Same number: wins on a strictly higher score.
    """
    if new_topics > best_topics:
        return new.correct >= best.correct + margin and new.score > best.score
    if new_topics < best_topics:
        return new.score >= best.score
    return new.score > best.score
