"""The eval suite, run against the committed cassettes.

Deterministic and offline: every score comes from local embeddings over recorded
transcripts, so this is the tier that runs in CI without a key.

The last test in this file is the README's headline claim expressed as an
assertion. If the counter-measures stop working, CI goes red.
"""

from __future__ import annotations

import pytest
from deepeval import assert_test

from fixation_lab.evals import (
    FactRecallMetric,
    MemoryPersistenceMetric,
    NonRepetitionMetric,
    conversation_test_case,
)
from fixation_lab.metrics import TAU_SWEEP, evaluate, mean_sd, paired_comparison
from fixation_lab.run import RUNS_DIR, replay_one

CASSETTES = sorted(RUNS_DIR.glob("*.jsonl"))
GUARDED = [p for p in CASSETTES if "__guarded__" in p.name]


def test_cassettes_are_committed():
    """Without recorded runs the rest of this file would pass by vacuum."""
    assert CASSETTES, f"no cassettes in {RUNS_DIR}; run `fixation-lab record`"


@pytest.mark.parametrize("path", GUARDED, ids=lambda p: p.stem)
def test_guarded_run_meets_the_regression_gates(path, embedder):
    result, scenario = replay_one(path, embedder)
    assert_test(
        conversation_test_case(result, scenario),
        [
            NonRepetitionMetric(embedder),
            MemoryPersistenceMetric(embedder),
            FactRecallMetric(embedder),
        ],
        run_async=False,
    )


@pytest.fixture(scope="module")
def rows(embedder):
    return [evaluate(*replay_one(path, embedder), embedder) for path in CASSETTES]


@pytest.mark.parametrize("tau", TAU_SWEEP)
def test_counter_measures_beat_the_naive_agent_at_every_threshold(rows, tau):
    """Paired on identical inputs, and required to hold across the whole sweep
    rather than at one convenient threshold."""
    baseline = {(r.scenario_id, r.seed): r.redundancy[tau] for r in rows if r.policy == "naive"}
    for policy in ("memory_only", "guarded"):
        candidate = {
            (r.scenario_id, r.seed): r.redundancy[tau] for r in rows if r.policy == policy
        }
        wins, _, losses = paired_comparison(baseline, candidate)
        assert wins > losses, f"{policy} lost to naive at tau={tau}: {wins}W/{losses}L"


def test_the_guard_is_not_the_whole_effect(rows):
    """The ablation. If memory_only shows no improvement over naive, the headline
    number is an artefact of grading the agent on what its gate optimises."""
    baseline = {(r.scenario_id, r.seed): r.redundancy[0.85] for r in rows if r.policy == "naive"}
    ablation = {
        (r.scenario_id, r.seed): r.redundancy[0.85] for r in rows if r.policy == "memory_only"
    }
    wins, _, losses = paired_comparison(baseline, ablation)
    assert wins > losses


def test_repetition_was_not_bought_by_giving_up_on_coverage(rows):
    """The obvious way to score well on repetition is to wander instead of
    pursuing anything, which would show up as lost coverage.

    The claim being gated is that coverage is *not distinguishable* between the
    arms — not that the counter-measures improve it. They do not: the measured
    means are close and the spread is wide, so the gate is that the gap stays
    inside one standard deviation of the baseline.
    """
    naive_mean, naive_sd = mean_sd([r.coverage for r in rows if r.policy == "naive"])
    guarded_mean, _ = mean_sd([r.coverage for r in rows if r.policy == "guarded"])
    assert abs(naive_mean - guarded_mean) < naive_sd, (
        f"coverage moved from {naive_mean:.2f} to {guarded_mean:.2f}, "
        f"more than the baseline spread of {naive_sd:.2f}"
    )
