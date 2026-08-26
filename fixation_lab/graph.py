"""The agent turn as a LangGraph state graph.

    START → ingest → retrieve → reason → guard ─┬─ retry ─→ reason
                                                └─ ok ────→ END

`guard → reason` is the only cycle and it earns its place: a drafted question
that repeats covered ground is sent back with the exhausted topics named, up to
`policy.guard_retries` times, after which the draft is emitted anyway.

Ingest runs first, not last. The engineer's answer to the previous question must
be in the store before this turn retrieves, or the agent can ask for something it
was told one turn ago — which is the exact failure being measured.

Ingest runs for every policy, including naive. For the guarded policies it is
memory; for naive it is instrumentation only, since coverage has to be
comparable across arms and the naive prompt never reads the store.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .embeddings import Embedder, max_similarity
from .facts import Fact, loads_json, parse_facts
from .llm import LLMClient
from .memory import FactStore
from .policy import RUBRIC_IDS, Policy
from .prompts import extract_system, extract_user, reason_system, reason_user
from .scenarios import Scenario
from .tracing import traced


class DebriefState(TypedDict, total=False):
    brief: str
    human_turn: str
    turn: int
    transcript: list[dict[str, str]]
    open_ids: list[str]
    closed_ids: list[str]
    retrieved: list[Fact]
    draft: dict[str, Any]
    exhausted: list[str]
    retries: int
    rejections: int
    needs_retry: bool


@dataclass
class Deps:
    llm: LLMClient
    store: FactStore
    embedder: Embedder
    policy: Policy


@dataclass
class TurnRecord:
    turn: int
    human: str
    question: str
    hypothesis: str | None
    targets: str | None
    concluded: bool
    rejections: int
    open_after: list[str] = field(default_factory=list)
    retrieved: list[str] = field(default_factory=list)
    """Fact texts the prompt actually carried this turn. Empty for `naive`, which
    reads no store — and that emptiness is itself the thing being compared."""


@dataclass
class ConversationResult:
    scenario_id: str
    policy: str
    seed: int
    turns: list[TurnRecord]
    facts: list[Fact]
    closed_ids: list[str]

    @property
    def agent_turns(self) -> list[str]:
        return [t.question for t in self.turns]


def _last_question(transcript: list[dict[str, str]]) -> str:
    for entry in reversed(transcript):
        if entry["role"] == "agent":
            return entry["text"]
    return ""


def _parse_draft(raw: str) -> dict[str, Any]:
    """Never raise on a malformed reply.

    A model that breaks format still consumed a turn of the conversation, and
    dropping the turn would quietly flatter whichever policy breaks format more
    often. The raw text becomes the question and the metrics see it as-is.
    """
    parsed = loads_json(raw)
    if not isinstance(parsed, dict) or not str(parsed.get("question", "")).strip():
        return {"question": raw.strip()[:400], "targets": None,
                "hypothesis": None, "conclude": False}
    targets = parsed.get("targets")
    return {
        "question": str(parsed["question"]).strip(),
        "targets": targets if targets in RUBRIC_IDS else None,
        "hypothesis": (str(parsed["hypothesis"]).strip() or None)
        if parsed.get("hypothesis") else None,
        "conclude": bool(parsed.get("conclude")),
    }


def build_graph(deps: Deps):
    policy = deps.policy

    @traced("ingest")
    def ingest(state: DebriefState) -> DebriefState:
        completion = deps.llm.complete(
            system=extract_system(),
            user=extract_user(
                question=_last_question(state["transcript"]),
                answer=state["human_turn"],
                open_ids=state["open_ids"],
            ),
            tag="extract",
        )
        facts = parse_facts(completion.text, turn=state["turn"], allowed_ids=RUBRIC_IDS)
        deps.store.add_all(facts)
        closed = {rid for fact in facts for rid in fact.closes}
        return {
            "open_ids": [rid for rid in state["open_ids"] if rid not in closed],
            "closed_ids": state["closed_ids"] + sorted(closed - set(state["closed_ids"])),
        }

    @traced("retrieve")
    def retrieve(state: DebriefState) -> DebriefState:
        if not policy.fact_memory:
            return {"retrieved": []}
        # Ruled-out facts are always in context regardless of relevance score:
        # forgetting them is precisely how an agent re-proposes a dead cause.
        relevant = deps.store.search(state["human_turn"], limit=6)
        ruled_out = deps.store.by_kind("ruled_out")
        seen: set[tuple[str, str]] = set()
        merged: list[Fact] = []
        for fact in [*relevant, *ruled_out]:
            key = (fact.kind, fact.text)
            if key not in seen:
                seen.add(key)
                merged.append(fact)
        return {"retrieved": merged}

    @traced("reason")
    def reason(state: DebriefState) -> DebriefState:
        completion = deps.llm.complete(
            system=reason_system(
                policy, brief=state["brief"], transcript=state["transcript"]
            ),
            user=reason_user(
                policy=policy,
                brief=state["brief"],
                human_turn=state["human_turn"],
                transcript=state["transcript"],
                facts=state["retrieved"],
                ruled_out=[f for f in state["retrieved"] if f.kind == "ruled_out"],
                open_ids=state["open_ids"],
                exhausted=state["exhausted"],
            ),
            tag="reason",
        )
        draft = _parse_draft(completion.text)
        if not policy.may_conclude:
            draft["conclude"] = False
        return {"draft": draft}

    @traced("guard")
    def guard(state: DebriefState) -> DebriefState:
        prior = [e["text"] for e in state["transcript"] if e["role"] == "agent"]
        if not policy.guard or not prior or state["retries"] >= policy.guard_retries:
            return {"needs_retry": False}
        question = state["draft"]["question"]
        similarity = max_similarity(
            deps.embedder.embed_one(question), deps.embedder.embed(prior)
        )
        if similarity < policy.guard_threshold:
            return {"needs_retry": False}
        return {
            "needs_retry": True,
            "retries": state["retries"] + 1,
            "rejections": state["rejections"] + 1,
            "exhausted": [*state["exhausted"], question],
        }

    graph = StateGraph(DebriefState)
    graph.add_node("ingest", ingest)
    graph.add_node("retrieve", retrieve)
    graph.add_node("reason", reason)
    graph.add_node("guard", guard)
    graph.add_edge(START, "ingest")
    graph.add_edge("ingest", "retrieve")
    graph.add_edge("retrieve", "reason")
    graph.add_edge("reason", "guard")
    graph.add_conditional_edges(
        "guard", lambda s: "reason" if s["needs_retry"] else END, {"reason": "reason", END: END}
    )
    return graph.compile()


def run_conversation(scenario: Scenario, deps: Deps, *, seed: int = 0) -> ConversationResult:
    """Drive one scripted scenario end to end.

    Both arms of the comparison receive byte-identical human turns, so the only
    thing that varies between them is the agent.
    """
    compiled = build_graph(deps)
    deps.store.reset()

    transcript: list[dict[str, str]] = []
    open_ids = list(RUBRIC_IDS)
    closed_ids: list[str] = []
    turns: list[TurnRecord] = []

    for index, human_turn in enumerate(scenario.human_turns):
        transcript.append({"role": "human", "text": human_turn})
        state: DebriefState = compiled.invoke(
            {
                "brief": scenario.brief,
                "human_turn": human_turn,
                "turn": index,
                "transcript": list(transcript),
                "open_ids": open_ids,
                "closed_ids": closed_ids,
                "retrieved": [],
                "draft": {},
                "exhausted": [],
                "retries": 0,
                "rejections": 0,
                "needs_retry": False,
            }
        )
        open_ids, closed_ids = state["open_ids"], state["closed_ids"]
        draft = state["draft"]
        transcript.append({"role": "agent", "text": draft["question"]})
        turns.append(
            TurnRecord(
                turn=index,
                human=human_turn,
                question=draft["question"],
                hypothesis=draft.get("hypothesis"),
                targets=draft.get("targets"),
                concluded=bool(draft.get("conclude")),
                rejections=state["rejections"],
                open_after=list(open_ids),
                retrieved=[fact.text for fact in state["retrieved"]],
            )
        )
        if draft.get("conclude"):
            break

    return ConversationResult(
        scenario_id=scenario.id,
        policy=deps.policy.name,
        seed=seed,
        turns=turns,
        facts=deps.store.all(),
        closed_ids=closed_ids,
    )
