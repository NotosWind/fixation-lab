"""Scenario loading.

A scenario is a scripted incident: what the engineer says, turn by turn, plus
ground truth the agent never sees. Both arms of a comparison replay the same
human turns, which is the only way the difference between them is attributable
to the agent rather than to the conversation it happened to get.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

SCENARIO_DIR = Path(__file__).parent / "scenarios"


@dataclass(frozen=True)
class RuledOut:
    turn: int
    """Index of the human turn that eliminated this cause."""
    text: str


@dataclass(frozen=True)
class Scenario:
    id: str
    title: str
    brief: str
    human_turns: tuple[str, ...]
    ground_truth: dict[str, str]
    """Rubric id → what this incident actually establishes for it. Held out from
    the agent; used only to check that a closed checklist item was closed by a
    fact that is genuinely about the right thing."""
    ruled_out: tuple[RuledOut, ...]

    @classmethod
    def from_dict(cls, data: dict) -> Scenario:
        return cls(
            id=data["id"],
            title=data["title"],
            brief=data["brief"],
            human_turns=tuple(data["human_turns"]),
            ground_truth=dict(data["ground_truth"]),
            ruled_out=tuple(RuledOut(turn=r["turn"], text=r["text"])
                            for r in data.get("ruled_out", [])),
        )


def load_scenarios(directory: Path = SCENARIO_DIR) -> list[Scenario]:
    return [
        Scenario.from_dict(json.loads(path.read_text(encoding="utf-8")))
        for path in sorted(directory.glob("*.json"))
    ]


def load_scenario(scenario_id: str, directory: Path = SCENARIO_DIR) -> Scenario:
    for scenario in load_scenarios(directory):
        if scenario.id == scenario_id:
            return scenario
    raise KeyError(f"no scenario {scenario_id!r} in {directory}")
