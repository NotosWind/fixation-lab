from __future__ import annotations

import pytest

from fixation_lab.llm import (
    CassetteMismatch,
    Completion,
    RecordingClient,
    ReplayClient,
    Usage,
    prompt_digest,
)


class Canned:
    def complete(self, *, system: str, user: str, tag: str) -> Completion:
        return Completion(
            text=f"reply to {tag}",
            usage=Usage(prompt_tokens=100, completion_tokens=20, cached_prompt_tokens=40),
        )


def test_recording_then_replaying_returns_the_same_text(tmp_path):
    path = tmp_path / "run.jsonl"
    recorder = RecordingClient(Canned(), path)
    recorder.complete(system="S", user="U", tag="reason")

    replay = ReplayClient(path)
    assert replay.complete(system="S", user="U", tag="reason").text == "reply to reason"
    assert replay.exhausted


def test_replay_preserves_recorded_token_usage(tmp_path):
    path = tmp_path / "run.jsonl"
    RecordingClient(Canned(), path).complete(system="S", user="U", tag="reason")

    assert ReplayClient(path).usage_total().cached_prompt_tokens == 40


def test_replay_refuses_a_prompt_it_never_saw(tmp_path):
    """A silently stale cassette would mean reporting numbers for prompts that
    no longer exist. It has to be loud."""
    path = tmp_path / "run.jsonl"
    RecordingClient(Canned(), path).complete(system="S", user="U", tag="reason")

    with pytest.raises(CassetteMismatch, match="re-record"):
        ReplayClient(path).complete(system="S", user="EDITED", tag="reason")


def test_replay_refuses_to_invent_extra_calls(tmp_path):
    path = tmp_path / "run.jsonl"
    RecordingClient(Canned(), path).complete(system="S", user="U", tag="reason")

    replay = ReplayClient(path)
    replay.complete(system="S", user="U", tag="reason")
    with pytest.raises(CassetteMismatch, match="ran out of recorded calls"):
        replay.complete(system="S", user="U", tag="reason")


def test_digest_separates_the_two_call_kinds():
    assert prompt_digest("S", "U", "reason") != prompt_digest("S", "U", "extract")
