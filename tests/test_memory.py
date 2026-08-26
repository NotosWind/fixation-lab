from __future__ import annotations

import pytest

from fixation_lab.facts import Fact
from fixation_lab.memory import FactStore


@pytest.fixture
def store(embedder) -> FactStore:
    return FactStore(embedder, collection="test_facts")


def test_stores_and_returns_a_fact(store):
    assert store.add(Fact(kind="timeline", text="The deploy went out at 13:58.", turn=0))
    assert len(store) == 1
    assert store.all()[0].text == "The deploy went out at 13:58."


def test_rejects_a_paraphrase_of_a_fact_it_already_holds(store):
    store.add(Fact(kind="timeline", text="The deploy went out at 13:58.", turn=0))
    accepted = store.add(Fact(kind="timeline", text="The deploy went out at 13:58.", turn=3))
    assert accepted is False
    assert len(store) == 1


def test_keeps_the_same_wording_under_a_different_kind(store):
    """A restart as an action and a restart as an eliminated cause are two facts."""
    store.add(Fact(kind="action", text="We restarted the pricing pods.", turn=0))
    assert store.add(Fact(kind="ruled_out", text="We restarted the pricing pods.", turn=1))
    assert len(store) == 2


def test_search_ranks_by_meaning_not_wording(store):
    store.add_all(
        [
            Fact(kind="signal", text="Database CPU stayed under twenty percent.", turn=0),
            Fact(kind="timeline", text="A config deploy lowered the connection pool.", turn=1),
            Fact(kind="action", text="Support answered ninety customer tickets.", turn=2),
        ]
    )
    top = store.search("was the database busy?", limit=1)[0]
    assert top.text.startswith("Database CPU")


def test_by_kind_filters(store):
    store.add_all(
        [
            Fact(kind="ruled_out", text="The payment provider was not at fault.", turn=0),
            Fact(kind="timeline", text="Latency recovered at 14:39.", turn=1),
        ]
    )
    assert [f.kind for f in store.by_kind("ruled_out")] == ["ruled_out"]


def test_reset_empties_the_collection(store):
    store.add(Fact(kind="signal", text="Error rate hit eight percent.", turn=0))
    store.reset()
    assert len(store) == 0
