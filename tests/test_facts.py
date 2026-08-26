from __future__ import annotations

from fixation_lab.facts import parse_facts, render_facts
from fixation_lab.policy import RUBRIC_IDS

ALLOWED = RUBRIC_IDS


def test_parses_a_plain_object():
    facts = parse_facts(
        '{"facts": [{"kind": "timeline", "text": "Onset at 14:02.", "closes": ["when-detected"]}]}',
        turn=1,
        allowed_ids=ALLOWED,
    )
    assert len(facts) == 1
    assert facts[0].closes == ("when-detected",)
    assert facts[0].turn == 1


def test_parses_a_fenced_block():
    raw = '```json\n{"facts": [{"kind": "signal", "text": "CPU was flat.", "closes": []}]}\n```'
    assert parse_facts(raw, turn=0, allowed_ids=ALLOWED)[0].kind == "signal"


def test_parses_a_bare_list():
    facts = parse_facts('[{"kind": "action", "text": "Rolled back."}]', turn=0, allowed_ids=ALLOWED)
    assert facts[0].kind == "action"


def test_drops_an_unknown_kind():
    raw = '{"facts": [{"kind": "vibes", "text": "It felt wrong."}]}'
    assert parse_facts(raw, turn=0, allowed_ids=ALLOWED) == []


def test_drops_a_hallucinated_checklist_id():
    """A fabricated id would silently corrupt the coverage measurement."""
    raw = '{"facts": [{"kind": "timeline", "text": "Onset at 14:02.", "closes": ["invented-id"]}]}'
    assert parse_facts(raw, turn=0, allowed_ids=ALLOWED)[0].closes == ()


def test_returns_nothing_for_unparseable_output():
    assert parse_facts("I could not find any facts, sorry.", turn=0, allowed_ids=ALLOWED) == []


def test_render_groups_by_kind_and_never_shows_agent_prose():
    facts = parse_facts(
        '{"facts": [{"kind": "ruled_out", "text": "Not the broker."},'
        ' {"kind": "timeline", "text": "Onset at 21:15."}]}',
        turn=2,
        allowed_ids=ALLOWED,
    )
    rendered = render_facts(facts)
    assert rendered.index("TIMELINE:") < rendered.index("RULED OUT:")
    assert "[turn 2]" in rendered
