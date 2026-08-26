from __future__ import annotations

import os

import pytest

from fixation_lab.embeddings import FastEmbedEmbedder
from fixation_lab.llm import Completion, Usage
from fixation_lab.scenarios import RuledOut, Scenario


def pytest_configure(config):
    # Set before any test module imports deepeval.
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")


@pytest.fixture(scope="session")
def embedder() -> FastEmbedEmbedder:
    """One model load for the whole suite; the cache makes repeats free."""
    return FastEmbedEmbedder()


class StubClient:
    """Canned replies, queued per call tag.

    The last reply in a queue repeats once the queue runs dry, so a test only has
    to specify the turns it cares about.
    """

    def __init__(self, *, reason: list[str], extract: list[str] | None = None) -> None:
        self._queues = {"reason": list(reason), "extract": list(extract or ['{"facts": []}'])}
        self.calls: list[tuple[str, str, str]] = []

    def complete(self, *, system: str, user: str, tag: str) -> Completion:
        self.calls.append((tag, system, user))
        queue = self._queues[tag]
        text = queue.pop(0) if len(queue) > 1 else queue[0]
        return Completion(text=text, usage=Usage(prompt_tokens=10, completion_tokens=5))

    def prompts(self, tag: str) -> list[str]:
        return [user for call_tag, _, user in self.calls if call_tag == tag]

    def systems(self, tag: str) -> list[str]:
        return [system for call_tag, system, _ in self.calls if call_tag == tag]


@pytest.fixture
def stub_client() -> type[StubClient]:
    return StubClient


@pytest.fixture
def tiny_scenario() -> Scenario:
    return Scenario(
        id="tiny",
        title="Tiny incident",
        brief="A service was slow for ten minutes.",
        human_turns=(
            "The API was slow on Monday morning for about ten minutes.",
            "The alert fired at 09:05 on error rate.",
            "We ruled out the load balancer; its metrics were flat throughout.",
        ),
        ground_truth={
            "when-detected": "An error rate alert fired at 09:05.",
            "ruled-out": "The load balancer was investigated and eliminated.",
        },
        ruled_out=(RuledOut(turn=2, text="The load balancer caused the slowdown."),),
    )
