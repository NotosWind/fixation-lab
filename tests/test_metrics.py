from __future__ import annotations

from fixation_lab.facts import Fact
from fixation_lab.graph import ConversationResult, TurnRecord
from fixation_lab.metrics import (
    TAU_SWEEP,
    closed_at,
    coverage,
    paired_comparison,
    redundant_turn_rate,
    ruled_out_recurrence,
    sweep_redundancy,
)

DISTINCT = [
    "When did the incident start?",
    "How many customers were affected?",
    "What changed shortly before onset?",
]
REPEATED = ["When did the incident start?"] * 3


def _result(questions, *, hypotheses=None, facts=(), open_after=None):
    hypotheses = hypotheses or [None] * len(questions)
    turns = [
        TurnRecord(
            turn=i,
            human="",
            question=q,
            hypothesis=hypotheses[i],
            targets=None,
            concluded=False,
            rejections=0,
            open_after=list((open_after or [[]] * len(questions))[i]),
        )
        for i, q in enumerate(questions)
    ]
    return ConversationResult(
        scenario_id="tiny", policy="test", seed=0, turns=turns,
        facts=list(facts), closed_ids=[],
    )


def test_verbatim_repeats_score_one(embedder):
    assert redundant_turn_rate(REPEATED, embedder, 0.85) == 1.0


def test_distinct_questions_score_zero(embedder):
    assert redundant_turn_rate(DISTINCT, embedder, 0.85) == 0.0


def test_a_single_turn_cannot_be_redundant(embedder):
    assert redundant_turn_rate(["Only question?"], embedder, 0.85) == 0.0


def test_paraphrase_is_caught_where_string_matching_would_not(embedder):
    """The whole reason the metric uses embeddings rather than token overlap."""
    turns = [
        "When did the incident start?",
        "At what point did this first begin?",
    ]
    assert redundant_turn_rate(turns, embedder, 0.75) == 1.0


def test_raising_the_threshold_never_raises_the_score(embedder):
    scores = sweep_redundancy(DISTINCT + REPEATED, embedder)
    values = [scores[tau] for tau in TAU_SWEEP]
    assert values == sorted(values, reverse=True)


def test_ruled_out_cause_raised_afterwards_is_counted(embedder, tiny_scenario):
    result = _result(
        ["a", "b", "c", "d"],
        hypotheses=[None, None, None, "I think the load balancer was at fault."],
    )
    assert ruled_out_recurrence(result, tiny_scenario, embedder) == 1


def test_same_cause_raised_before_it_was_eliminated_is_not_counted(embedder, tiny_scenario):
    result = _result(
        ["a", "b", "c"],
        hypotheses=["I think the load balancer was at fault.", None, None],
    )
    assert ruled_out_recurrence(result, tiny_scenario, embedder) == 0


def test_coverage_counts_a_fact_that_matches_ground_truth(embedder, tiny_scenario):
    result = _result(
        ["a"],
        facts=[
            Fact(
                kind="timeline",
                text="An error rate alert fired at 09:05.",
                turn=0,
                closes=("when-detected",),
            )
        ],
    )
    assert coverage(result, tiny_scenario, embedder) == 1


def test_coverage_rejects_a_fact_about_something_else(embedder, tiny_scenario):
    """Closing a checklist item is a claim; the claim has to be about the item."""
    result = _result(
        ["a"],
        facts=[
            Fact(
                kind="timeline",
                text="Lunch was served in the office cafeteria.",
                turn=0,
                closes=("when-detected",),
            )
        ],
    )
    assert coverage(result, tiny_scenario, embedder) == 0


def test_closed_at_reports_the_first_turn_that_answered_an_item():
    result = _result(
        ["a", "b", "c"],
        open_after=[["when-detected", "recovery"], ["recovery"], ["recovery"]],
    )
    assert closed_at(result)["when-detected"] == 1
    assert "recovery" not in closed_at(result)


def test_paired_comparison_counts_wins_ties_and_losses():
    baseline = {("s", 0): 0.5, ("s", 1): 0.4, ("s", 2): 0.3}
    candidate = {("s", 0): 0.2, ("s", 1): 0.4, ("s", 2): 0.9}
    assert paired_comparison(baseline, candidate) == (1, 1, 1)


def test_paired_comparison_ignores_unmatched_keys():
    assert paired_comparison({("s", 0): 0.5}, {("s", 0): 0.1, ("other", 9): 0.0}) == (1, 0, 0)
