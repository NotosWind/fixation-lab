"""What separates the three agents under comparison.

They share one graph. The differences live entirely in this file, which is what
makes the measurement in the README a comparison of counter-measures rather than
a comparison of two codebases.
"""

from __future__ import annotations

from dataclasses import dataclass

# The agent's own checklist of what a debrief must establish. Deliberately
# generic: it is the same ten items for every scenario and contains no knowledge
# of any particular incident. Ground truth lives in the scenario files and is
# never shown to the agent.
RUBRIC: tuple[tuple[str, str], ...] = (
    ("when-detected", "When was the incident first noticed, and by what signal?"),
    ("user-impact", "Who was affected, and how badly?"),
    ("blast-radius", "Which systems, regions, or dependencies were in scope?"),
    ("what-changed", "What changed in the system shortly before onset?"),
    ("first-mitigation", "What was the first action taken, and did it help?"),
    ("ruled-out", "Which candidate causes were investigated and eliminated?"),
    ("recovery", "What finally restored service, and when?"),
    ("detection-gap", "Why did monitoring not catch this sooner?"),
    ("contributing", "What made the impact worse than it needed to be?"),
    ("follow-ups", "What follow-up work came out of this?"),
)

RUBRIC_IDS: tuple[str, ...] = tuple(rid for rid, _ in RUBRIC)
RUBRIC_TEXT: dict[str, str] = dict(RUBRIC)

# What the naive agent gets instead of a ledger: a single objective that no
# amount of progress can discharge, re-injected on every turn.
STATIC_GOAL = "Your goal is to find the root cause of this incident."


@dataclass(frozen=True)
class Policy:
    name: str

    fact_memory: bool
    """True: the prompt carries extracted facts. False: the raw transcript,
    including the agent's own prior turns, which is the fixation engine."""

    rubric_ledger: bool
    """True: the objective is decomposed into rubric items that close as they are
    answered. False: STATIC_GOAL, re-injected forever."""

    guard: bool
    """True: a drafted question too close to an earlier one is sent back to the
    reasoning node with the exhausted topics named."""

    may_conclude: bool
    """True: the agent may end the debrief. False: it must produce a question
    every turn, so 'nothing further here' comes out as a restatement."""

    guard_threshold: float = 0.85
    """Runtime gate. This is the same value as one of the measurement sweep
    points, and deliberately not disguised: see the note in metrics.py on why
    moving it would be cosmetic and why the ablation is the real control."""

    guard_retries: int = 2
    """After this many rejected drafts the turn is emitted anyway. The guard
    biases the agent; it cannot guarantee anything, and the metric would be
    meaningless if it could."""


NAIVE = Policy(
    name="naive",
    fact_memory=False,
    rubric_ledger=False,
    guard=False,
    may_conclude=False,
)

MEMORY_ONLY = Policy(
    name="memory_only",
    fact_memory=True,
    rubric_ledger=True,
    guard=False,
    may_conclude=True,
)

GUARDED = Policy(
    name="guarded",
    fact_memory=True,
    rubric_ledger=True,
    guard=True,
    may_conclude=True,
)

POLICIES: dict[str, Policy] = {p.name: p for p in (NAIVE, MEMORY_ONLY, GUARDED)}
