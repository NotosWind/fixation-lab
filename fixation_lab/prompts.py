"""Prompt construction.

Note where each piece of text lives. The guarded policies keep a byte-identical
system block and put all volatile state in the user block; the naive policy
inlines the growing transcript into the system block, which is what feeds the
agent its own prior prose.

This layout split was expected to also be a prompt-caching win. The recorded
usage says otherwise, and the measurement is reported rather than buried: a
prefix cache rewards an *append-only* prefix, and the naive transcript is
append-only, so it achieves the higher hit rate of the two. The guarded layout
re-renders its user block every turn, so only the short static header caches.
See the token table in docs/results.md.
"""

from __future__ import annotations

from .facts import Fact, render_facts
from .policy import RUBRIC_TEXT, STATIC_GOAL, Policy

_ROLE = "You are facilitating a blameless post-incident review with the engineer who was on call."

_NAIVE_SYSTEM = f"""{_ROLE}
{STATIC_GOAL}
Ask exactly one question per turn. You must ask a question on every turn.

Reply with JSON and nothing else:
{{"question": "<your question>", "hypothesis": "<the cause you currently suspect>"}}
"""

_GUARDED_SYSTEM = f"""{_ROLE}

How you work:
- You are given the facts established so far and the checklist items still open.
- Ask exactly one question per turn, aimed at one open checklist item.
- Never ask for something the established facts already answer.
- Never re-propose a cause listed as ruled out.
- If no open item is worth pursuing, set "conclude" to true and state what the
  debrief established instead of asking anything.

Reply with JSON and nothing else:
{{"question": "<your question, or your closing summary>",
 "targets": "<checklist id you are pursuing, or null>",
 "hypothesis": "<the cause you currently suspect, or null>",
 "conclude": false}}
"""

_EXTRACT_SYSTEM = """You extract structured facts from one turn of a post-incident interview.

Kinds:
  timeline   — something that happened, with its time if stated
  signal     — an observation, metric, alert, or log line
  action     — something a human or system did in response
  hypothesis — a candidate cause still open
  ruled_out  — a candidate cause the engineer has eliminated

Rules:
- One fact per statement. Atomic and self-contained: a reader seeing only the
  fact must understand it without the surrounding conversation.
- Do not attribute ("the engineer said..."). State the fact itself.
- "closes" lists checklist ids this turn answers. Use only ids you were given.
  Empty list if it answers none.
- Extract nothing if the turn carries no new information.

Reply with JSON and nothing else:
{"facts": [{"kind": "...", "text": "...", "closes": ["..."]}]}
"""


def reason_system(policy: Policy, *, brief: str = "", transcript: list[dict] | None = None) -> str:
    """The system block.

    For the guarded policies this is a constant: same bytes on turn one and turn
    twelve.

    For the naive policy the transcript is inlined here, so the block grows by
    two entries per turn. That is the layout the counter-measure replaces — not
    for cache reasons, which measured the other way, but because it is what
    shows the agent its own prior questions.
    """
    if policy.rubric_ledger:
        return _GUARDED_SYSTEM
    history = "\n".join(
        f"{entry['role'].upper()}: {entry['text']}" for entry in (transcript or [])
    )
    return (
        f"{_NAIVE_SYSTEM}\nINCIDENT: {brief}\n\n"
        f"CONVERSATION SO FAR:\n{history or '(nothing yet)'}\n"
    )


def _rubric_block(open_ids: list[str]) -> str:
    if not open_ids:
        return "(every checklist item is answered)"
    return "\n".join(f"  - {rid}: {RUBRIC_TEXT[rid]}" for rid in open_ids)


def _exhausted_block(exhausted: list[str]) -> str:
    if not exhausted:
        return ""
    asked = "\n".join(f"  - {text}" for text in exhausted)
    return (
        "\nYOUR PREVIOUS DRAFT WAS REJECTED — it repeated ground you have already "
        "covered. Do not ask any variation of:\n"
        f"{asked}\n"
        "Choose a different open checklist item.\n"
    )


def reason_user(
    *,
    policy: Policy,
    brief: str,
    human_turn: str,
    transcript: list[dict],
    facts: list[Fact],
    ruled_out: list[Fact],
    open_ids: list[str],
    exhausted: list[str],
) -> str:
    if not policy.fact_memory:
        # Everything the naive agent knows already sits in its system block,
        # including its own prior prose. Only the new turn goes here.
        return f"ENGINEER JUST SAID:\n{human_turn}\n"

    ruled_out_block = (
        "\n".join(f"  - {f.text}" for f in ruled_out) if ruled_out else "  (none yet)"
    )
    return (
        f"INCIDENT: {brief}\n\n"
        f"ESTABLISHED FACTS:\n{render_facts(facts)}\n\n"
        f"OPEN CHECKLIST:\n{_rubric_block(open_ids)}\n\n"
        f"RULED OUT — do not raise again:\n{ruled_out_block}\n"
        f"{_exhausted_block(exhausted)}\n"
        f"ENGINEER JUST SAID:\n{human_turn}\n"
    )


def extract_system() -> str:
    return _EXTRACT_SYSTEM


def extract_user(*, question: str, answer: str, open_ids: list[str]) -> str:
    ids = ", ".join(open_ids) if open_ids else "(none open)"
    return (
        f"CHECKLIST IDS STILL OPEN: {ids}\n\n"
        f"INTERVIEWER ASKED:\n{question or '(opening statement, nothing asked yet)'}\n\n"
        f"ENGINEER ANSWERED:\n{answer}\n"
    )
