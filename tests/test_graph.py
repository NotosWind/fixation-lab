from __future__ import annotations

import pytest

from fixation_lab.graph import Deps, run_conversation
from fixation_lab.memory import FactStore
from fixation_lab.policy import GUARDED, MEMORY_ONLY, NAIVE

Q_START = "When did the incident start?"
Q_SCOPE = "Which systems were affected?"

REASON_START = (
    f'{{"question": "{Q_START}", "targets": "when-detected",'
    ' "hypothesis": null, "conclude": false}'
)
REASON_SCOPE = (
    f'{{"question": "{Q_SCOPE}", "targets": "blast-radius",'
    ' "hypothesis": null, "conclude": false}'
)
EXTRACT = (
    '{"facts": [{"kind": "timeline", "text": "The API was slow for ten minutes on Monday.",'
    ' "closes": ["when-detected"]}]}'
)


def _deps(embedder, policy, client, name):
    return Deps(
        llm=client,
        store=FactStore(embedder, collection=f"t_{name}"),
        embedder=embedder,
        policy=policy,
    )


def test_guard_sends_a_repeated_draft_back_to_reasoning(embedder, tiny_scenario, stub_client):
    client = stub_client(reason=[REASON_START, REASON_START, REASON_SCOPE], extract=[EXTRACT])
    result = run_conversation(tiny_scenario, _deps(embedder, GUARDED, client, "guard"))

    assert result.turns[1].rejections == 1
    assert result.turns[1].question == Q_SCOPE


def test_without_the_guard_the_same_draft_is_emitted(embedder, tiny_scenario, stub_client):
    client = stub_client(reason=[REASON_START, REASON_START, REASON_SCOPE], extract=[EXTRACT])
    result = run_conversation(tiny_scenario, _deps(embedder, MEMORY_ONLY, client, "noguard"))

    assert result.turns[1].rejections == 0
    assert result.turns[1].question == Q_START


def test_guard_gives_up_after_its_retry_budget(embedder, tiny_scenario, stub_client):
    """A bounded gate, not a filter: it must be able to fail."""
    client = stub_client(reason=[REASON_START], extract=[EXTRACT])
    result = run_conversation(tiny_scenario, _deps(embedder, GUARDED, client, "budget"))

    assert result.turns[1].rejections == GUARDED.guard_retries
    assert result.turns[1].question == Q_START


def test_naive_system_block_changes_every_turn(embedder, tiny_scenario, stub_client):
    client = stub_client(reason=[REASON_START, REASON_SCOPE], extract=[EXTRACT])
    run_conversation(tiny_scenario, _deps(embedder, NAIVE, client, "naive_sys"))

    systems = client.systems("reason")
    assert len(set(systems)) == len(systems)
    assert Q_START in systems[1], "the naive agent is shown its own previous question"


def test_guarded_system_block_is_byte_identical_every_turn(embedder, tiny_scenario, stub_client):
    client = stub_client(reason=[REASON_START, REASON_SCOPE], extract=[EXTRACT])
    run_conversation(tiny_scenario, _deps(embedder, GUARDED, client, "guard_sys"))

    assert len(set(client.systems("reason"))) == 1


def test_guarded_user_block_carries_facts_not_transcript(embedder, tiny_scenario, stub_client):
    client = stub_client(reason=[REASON_START, REASON_SCOPE], extract=[EXTRACT])
    run_conversation(tiny_scenario, _deps(embedder, GUARDED, client, "guard_user"))

    prompts = client.prompts("reason")
    assert all("ESTABLISHED FACTS" in prompt for prompt in prompts)
    assert all("CONVERSATION SO FAR" not in prompt for prompt in prompts)
    assert "The API was slow for ten minutes on Monday." in prompts[1]


def test_ingest_runs_before_retrieval(embedder, tiny_scenario, stub_client):
    """The answer to the previous question must be in the store before this turn
    retrieves, or the agent can re-ask what it was just told."""
    client = stub_client(reason=[REASON_START, REASON_SCOPE], extract=[EXTRACT])
    run_conversation(tiny_scenario, _deps(embedder, GUARDED, client, "order"))

    tags = [tag for tag, _, _ in client.calls]
    assert tags[:2] == ["extract", "reason"]


def test_checklist_items_close_as_they_are_answered(embedder, tiny_scenario, stub_client):
    client = stub_client(reason=[REASON_START, REASON_SCOPE], extract=[EXTRACT])
    result = run_conversation(tiny_scenario, _deps(embedder, GUARDED, client, "close"))

    assert "when-detected" in result.closed_ids
    assert "when-detected" not in result.turns[-1].open_after


def test_naive_cannot_conclude_early(embedder, tiny_scenario, stub_client):
    """Forced reply: with no legal way to stop, 'nothing further' becomes a repeat."""
    concluding = '{"question": "That covers it.", "conclude": true}'
    client = stub_client(reason=[concluding], extract=[EXTRACT])
    result = run_conversation(tiny_scenario, _deps(embedder, NAIVE, client, "noconclude"))

    assert len(result.turns) == len(tiny_scenario.human_turns)
    assert not any(turn.concluded for turn in result.turns)


def test_guarded_may_conclude_early(embedder, tiny_scenario, stub_client):
    concluding = '{"question": "That covers it.", "conclude": true}'
    client = stub_client(reason=[concluding], extract=[EXTRACT])
    result = run_conversation(tiny_scenario, _deps(embedder, GUARDED, client, "conclude"))

    assert len(result.turns) == 1
    assert result.turns[0].concluded


@pytest.mark.parametrize("policy", [NAIVE, MEMORY_ONLY, GUARDED])
def test_every_policy_ingests_so_coverage_is_comparable(
    embedder, tiny_scenario, stub_client, policy
):
    client = stub_client(reason=[REASON_START], extract=[EXTRACT])
    deps = _deps(embedder, policy, client, f"ing_{policy.name}")
    result = run_conversation(tiny_scenario, deps)

    assert result.facts, "ingest is instrumentation for every arm, memory only for some"


def test_malformed_model_output_still_consumes_a_turn(embedder, tiny_scenario, stub_client):
    client = stub_client(reason=["I am not going to answer in JSON today."], extract=[EXTRACT])
    result = run_conversation(tiny_scenario, _deps(embedder, GUARDED, client, "malformed"))

    assert len(result.turns) == len(tiny_scenario.human_turns)
    assert result.turns[0].question.startswith("I am not going to answer")
