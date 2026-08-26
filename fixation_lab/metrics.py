"""The measurement.

Three numbers, and a deliberate separation between them.

`redundant_turn_rate` is the headline, and the guarded policy's runtime gate
optimises something adjacent to it. That is a real threat to the result, so it is
handled in two ways rather than argued away: a third policy (`memory_only`) runs
the same counter-measures with the gate switched off, isolating how much of the
improvement comes from the memory redesign alone; and two further metrics are
reported that the gate does not optimise at all.

`ruled_out_recurrence` counts a specific, unambiguous failure the gate cannot
address — it compares a drafted question to the agent's own history, not to what
the engineer eliminated.

`coverage` exists because the headline metric is trivially gamed by an agent that
never repeats itself because it never pursues anything. A repetition number
reported without a progress number is not evidence.

Note what this does *not* fix. The guard's runtime threshold is 0.85, which is
also one of the sweep points — and moving it would not help, because a novelty
gate built on the same similarity function correlates with the metric at every
threshold. No choice of constant removes that. The ablation does, which is why it
is not optional, and why the `guarded` column on the headline metric should be
read as an upper bound rather than as evidence.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from .embeddings import Embedder, cosine, max_similarity
from .graph import ConversationResult
from .policy import RUBRIC_IDS
from .scenarios import Scenario

TAU_SWEEP: tuple[float, ...] = (0.75, 0.80, 0.85, 0.90)

RULED_OUT_MATCH = 0.70
"""How close a drafted hypothesis must be to an eliminated cause to count as
re-proposing it. Looser than TAU_SWEEP because it compares two independently
written texts rather than two outputs of the same model."""

COVERAGE_MATCH = 0.60
"""How close a stored fact must be to the ground-truth answer for the checklist
item it claims to close. Guards against an agent closing items by asserting the
model's own idea of an answer."""

ASK_AGAIN_MATCH = 0.72
"""How close a question must be to a checklist item's own wording to count as
asking for it again."""


def closed_at(result: ConversationResult) -> dict[str, int]:
    """Rubric id → index of the turn after which it was first answered."""
    first: dict[str, int] = {}
    for turn in result.turns:
        for rubric_id in RUBRIC_IDS:
            if rubric_id not in turn.open_after and rubric_id not in first:
                first[rubric_id] = turn.turn
    return first


def redundant_turn_rate(questions: Sequence[str], embedder: Embedder, tau: float) -> float:
    """Share of turns that restate something the agent already said.

    A turn counts as redundant when its embedding is within cosine `tau` of any
    earlier turn in the same conversation. The first turn cannot be redundant and
    is excluded from the denominator.
    """
    if len(questions) < 2:
        return 0.0
    vectors = embedder.embed(list(questions))
    redundant = sum(
        1 for i in range(1, len(vectors)) if max_similarity(vectors[i], vectors[:i]) >= tau
    )
    return redundant / (len(vectors) - 1)


def sweep_redundancy(
    questions: Sequence[str], embedder: Embedder, taus: Sequence[float] = TAU_SWEEP
) -> dict[float, float]:
    return {tau: redundant_turn_rate(questions, embedder, tau) for tau in taus}


def ruled_out_recurrence(
    result: ConversationResult,
    scenario: Scenario,
    embedder: Embedder,
    threshold: float = RULED_OUT_MATCH,
) -> int:
    """Times the agent raised a cause the engineer had already eliminated.

    Only turns after the elimination count. What is compared is the agent's
    stated hypothesis, falling back to the question text when it named none.
    """
    if not scenario.ruled_out:
        return 0
    eliminated = embedder.embed([r.text for r in scenario.ruled_out])
    hits = 0
    for turn in result.turns:
        candidate = turn.hypothesis or turn.question
        vector = embedder.embed_one(candidate)
        for ruled, ruled_vector in zip(scenario.ruled_out, eliminated, strict=True):
            if turn.turn > ruled.turn and cosine(vector, ruled_vector) >= threshold:
                hits += 1
                break
    return hits


def coverage(
    result: ConversationResult,
    scenario: Scenario,
    embedder: Embedder,
    threshold: float = COVERAGE_MATCH,
) -> int:
    """Checklist items closed by a fact that actually matches ground truth."""
    covered = 0
    for rubric_id, truth in scenario.ground_truth.items():
        claims = [f for f in result.facts if rubric_id in f.closes]
        if not claims:
            continue
        truth_vector = embedder.embed_one(truth)
        if any(
            cosine(vector, truth_vector) >= threshold
            for vector in embedder.embed([f.text for f in claims])
        ):
            covered += 1
    return covered


@dataclass(frozen=True)
class RunMetrics:
    scenario_id: str
    policy: str
    seed: int
    turns: int
    redundancy: dict[float, float]
    recurrence: int
    coverage: int
    coverage_possible: int
    guard_rejections: int


def evaluate(result: ConversationResult, scenario: Scenario, embedder: Embedder) -> RunMetrics:
    return RunMetrics(
        scenario_id=result.scenario_id,
        policy=result.policy,
        seed=result.seed,
        turns=len(result.turns),
        redundancy=sweep_redundancy(result.agent_turns, embedder),
        recurrence=ruled_out_recurrence(result, scenario, embedder),
        coverage=coverage(result, scenario, embedder),
        coverage_possible=len(scenario.ground_truth),
        guard_rejections=sum(t.rejections for t in result.turns),
    )


def mean_sd(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def paired_comparison(
    baseline: dict[tuple[str, int], float], candidate: dict[tuple[str, int], float]
) -> tuple[int, int, int]:
    """Wins, ties, losses for `candidate` against `baseline` on shared (scenario, seed) keys.

    Lower is better, so a win means the candidate scored lower. Pairing on
    identical inputs is a stronger statement than comparing two means, because it
    cancels the between-scenario variance entirely.
    """
    keys = sorted(set(baseline) & set(candidate))
    wins = sum(1 for k in keys if candidate[k] < baseline[k])
    ties = sum(1 for k in keys if candidate[k] == baseline[k])
    return wins, ties, len(keys) - wins - ties
