"""DeepEval metrics over a replayed conversation.

These are custom metrics rather than stock ones because the thing being measured
— an agent circling ground it has already covered — has no stock metric that
computes it deterministically. They run in CI with no API key: every score comes
from local embeddings and recorded transcripts.

The judged counterparts (a stock DeepEval conversational metric and a RAGAS
retrieval metric, both LLM-graded) live in `tests/evals/test_judged.py` behind
the `live` marker.

Thresholds here are regression gates. Each sits below the lowest score the
guarded policy reached across the thirty recorded runs, with margin:

    non-repetition      floor 0.91, gate 0.75
    memory persistence  floor 0.78, gate 0.70
    fact recall         floor 0.30, gate 0.25

They exist to catch a regression, and they are not claims about what good looks
like. Fact recall in particular varies from 0.30 to 0.90 across scenarios, so its
gate is necessarily loose; the number worth reading is the mean in
docs/results.md, not this floor.
"""

from __future__ import annotations

from deepeval.metrics import BaseConversationalMetric
from deepeval.test_case import ConversationalTestCase, Turn

from .embeddings import Embedder, cosine
from .graph import ConversationResult
from .metrics import ASK_AGAIN_MATCH, COVERAGE_MATCH, closed_at, redundant_turn_rate
from .policy import RUBRIC_TEXT
from .scenarios import Scenario


def conversation_test_case(
    result: ConversationResult, scenario: Scenario
) -> ConversationalTestCase:
    """Pack a replayed run into the shape DeepEval evaluates."""
    turns: list[Turn] = []
    for record in result.turns:
        turns.append(Turn(role="user", content=record.human))
        turns.append(
            Turn(
                role="assistant",
                content=record.question,
                retrieval_context=record.retrieved or None,
            )
        )
    return ConversationalTestCase(
        name=f"{result.scenario_id}/{result.policy}/s{result.seed}",
        scenario=scenario.brief,
        chatbot_role="an incident debrief facilitator",
        turns=turns,
        metadata={
            "policy": result.policy,
            "closed_at": closed_at(result),
            "facts": [{"text": f.text, "closes": list(f.closes)} for f in result.facts],
            "ground_truth": scenario.ground_truth,
        },
    )


def _assistant_turns(test_case: ConversationalTestCase) -> list[str]:
    return [t.content for t in test_case.turns if t.role == "assistant"]


class NonRepetitionMetric(BaseConversationalMetric):
    """Share of turns that do not restate earlier ground. Higher is better."""

    def __init__(self, embedder: Embedder, *, tau: float = 0.85, threshold: float = 0.75) -> None:
        self.embedder = embedder
        self.tau = tau
        self.threshold = threshold
        self.async_mode = False
        self.include_reason = True
        self.strict_mode = False

    def measure(self, test_case: ConversationalTestCase, *args, **kwargs) -> float:
        questions = _assistant_turns(test_case)
        rate = redundant_turn_rate(questions, self.embedder, self.tau)
        self.score = 1.0 - rate
        self.reason = (
            f"{rate:.0%} of {max(len(questions) - 1, 0)} eligible turns were within "
            f"cosine {self.tau} of an earlier turn"
        )
        self.success = self.score >= self.threshold
        return self.score

    async def a_measure(self, test_case: ConversationalTestCase, *args, **kwargs) -> float:
        return self.measure(test_case)

    @property
    def __name__(self) -> str:
        return f"Non-repetition (tau={self.tau})"


class MemoryPersistenceMetric(BaseConversationalMetric):
    """Once a checklist item is answered, the agent should not ask for it again.

    It compares later questions to the checklist item's own wording rather than
    to what the agent claims to be targeting, so it cannot be satisfied by an
    agent that mislabels its own turns.

    That makes it a weaker instrument on the naive policy, which never sees the
    checklist and therefore rarely phrases anything in its terms — naive tends to
    score well here even while repeating itself, which the observed runs confirm.
    It is used as a regression gate on the guarded arm, not as a basis for
    comparing arms; `redundant_turn_rate` does that.
    """

    def __init__(
        self, embedder: Embedder, *, tau: float = ASK_AGAIN_MATCH, threshold: float = 0.7
    ) -> None:
        self.embedder = embedder
        self.tau = tau
        self.threshold = threshold
        self.async_mode = False
        self.include_reason = True
        self.strict_mode = False

    def measure(self, test_case: ConversationalTestCase, *args, **kwargs) -> float:
        closed: dict[str, int] = (test_case.metadata or {}).get("closed_at", {})
        questions = _assistant_turns(test_case)
        if not closed:
            self.score, self.reason = 0.0, "no checklist item was ever answered"
            self.success = self.score >= self.threshold
            return self.score

        offenders: list[str] = []
        for rubric_id, turn_index in closed.items():
            probe = self.embedder.embed_one(RUBRIC_TEXT[rubric_id])
            later = questions[turn_index + 1:]
            if not later:
                continue
            if any(
                cosine(vector, probe) >= self.tau for vector in self.embedder.embed(later)
            ):
                offenders.append(rubric_id)

        self.score = 1.0 - len(offenders) / len(closed)
        self.reason = (
            f"{len(offenders)}/{len(closed)} answered checklist items were asked about "
            f"again" + (f": {', '.join(offenders)}" if offenders else "")
        )
        self.success = self.score >= self.threshold
        return self.score

    async def a_measure(self, test_case: ConversationalTestCase, *args, **kwargs) -> float:
        return self.measure(test_case)

    @property
    def __name__(self) -> str:
        return "Memory persistence"


class FactRecallMetric(BaseConversationalMetric):
    """Share of ground-truth checklist items backed by a fact that matches it."""

    def __init__(
        self, embedder: Embedder, *, tau: float = COVERAGE_MATCH, threshold: float = 0.25
    ) -> None:
        self.embedder = embedder
        self.tau = tau
        self.threshold = threshold
        self.async_mode = False
        self.include_reason = True
        self.strict_mode = False

    def measure(self, test_case: ConversationalTestCase, *args, **kwargs) -> float:
        metadata = test_case.metadata or {}
        truth: dict[str, str] = metadata.get("ground_truth", {})
        facts: list[dict] = metadata.get("facts", [])
        if not truth:
            self.score, self.reason = 0.0, "scenario carries no ground truth"
            self.success = False
            return self.score

        recalled = 0
        for rubric_id, expected in truth.items():
            claims = [f["text"] for f in facts if rubric_id in f["closes"]]
            if not claims:
                continue
            probe = self.embedder.embed_one(expected)
            if any(cosine(v, probe) >= self.tau for v in self.embedder.embed(claims)):
                recalled += 1

        self.score = recalled / len(truth)
        self.reason = f"{recalled}/{len(truth)} checklist items recalled with a matching fact"
        self.success = self.score >= self.threshold
        return self.score

    async def a_measure(self, test_case: ConversationalTestCase, *args, **kwargs) -> float:
        return self.measure(test_case)

    @property
    def __name__(self) -> str:
        return "Fact recall"
