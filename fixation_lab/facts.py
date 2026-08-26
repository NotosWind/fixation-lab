"""What the agent remembers.

The single most consequential decision in this repository is that memory holds
*facts about the incident* rather than *the agent's own previous replies*. An
agent shown its own prose is being few-shot prompted on its own topic selection
every turn, which is the mechanism of fixation rather than a symptom of it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

KINDS: tuple[str, ...] = ("timeline", "signal", "action", "hypothesis", "ruled_out")

_JSON_BLOCK = re.compile(r"\{.*\}|\[.*\]", re.DOTALL)


@dataclass(frozen=True)
class Fact:
    kind: str
    text: str
    turn: int
    closes: tuple[str, ...] = ()

    def as_payload(self) -> dict:
        return {"kind": self.kind, "text": self.text, "turn": self.turn,
                "closes": list(self.closes)}

    @classmethod
    def from_payload(cls, payload: dict) -> Fact:
        return cls(
            kind=payload["kind"],
            text=payload["text"],
            turn=int(payload["turn"]),
            closes=tuple(payload.get("closes") or ()),
        )


def loads_json(raw: str) -> object | None:
    """Parse JSON out of a model reply that may be fenced or prefaced with prose."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?|```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = _JSON_BLOCK.search(text)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def parse_facts(raw: str, *, turn: int, allowed_ids: tuple[str, ...]) -> list[Fact]:
    """Turn an extraction reply into facts, discarding anything malformed.

    A dropped fact costs one turn of memory; a fabricated rubric id would corrupt
    the coverage measurement for the whole run. Strict beats lenient here.
    """
    parsed = loads_json(raw)
    if isinstance(parsed, dict):
        parsed = parsed.get("facts")
    if not isinstance(parsed, list):
        return []

    facts: list[Fact] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind", "")).strip().lower()
        text = str(item.get("text", "")).strip()
        if kind not in KINDS or not text:
            continue
        closes = tuple(
            c for c in (str(x).strip() for x in item.get("closes") or []) if c in allowed_ids
        )
        facts.append(Fact(kind=kind, text=text, turn=turn, closes=closes))
    return facts


def render_facts(facts: list[Fact]) -> str:
    """The memory block as the agent sees it: grouped by kind, no agent prose."""
    if not facts:
        return "(nothing established yet)"
    lines: list[str] = []
    for kind in KINDS:
        chunk = [f for f in facts if f.kind == kind]
        if not chunk:
            continue
        lines.append(f"{kind.upper().replace('_', ' ')}:")
        lines.extend(f"  - [turn {f.turn}] {f.text}" for f in chunk)
    return "\n".join(lines)
