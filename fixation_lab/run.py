"""Command line entry point: record live runs, or replay them and report.

    fixation-lab record            # needs an API key; writes runs/*.jsonl
    fixation-lab report            # needs nothing; regenerates docs/results.md

Everything reported in the README comes out of `report`, which reads only the
committed cassettes. No number in this repository is typed by hand.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .config import load_settings
from .embeddings import FastEmbedEmbedder
from .graph import ConversationResult, Deps, run_conversation
from .llm import RecordingClient, ReplayClient, build_live_client
from .memory import FactStore
from .metrics import TAU_SWEEP, RunMetrics, evaluate, mean_sd, paired_comparison
from .policy import POLICIES
from .scenarios import Scenario, load_scenario, load_scenarios

RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"
RESULTS_PATH = Path(__file__).resolve().parent.parent / "docs" / "results.md"
DEFAULT_SEEDS = 5


def cassette_path(scenario_id: str, policy: str, seed: int, runs_dir: Path = RUNS_DIR) -> Path:
    return runs_dir / f"{scenario_id}__{policy}__s{seed}.jsonl"


def _deps(llm, embedder, policy_name: str, qdrant_url: str | None,
          collection: str = "debrief_facts") -> Deps:
    return Deps(
        llm=llm,
        store=FactStore(embedder, url=qdrant_url, collection=collection),
        embedder=embedder,
        policy=POLICIES[policy_name],
    )


def _record_one(scenario: Scenario, policy_name: str, seed: int, settings, embedder,
                runs_dir: Path) -> str:
    """Record one conversation, publishing the cassette only if it completes.

    A half-written cassette would fail replay in a way that looks like a prompt
    change rather than an interrupted run, so it is written aside and renamed
    into place at the end.
    """
    path = cassette_path(scenario.id, policy_name, seed, runs_dir)
    partial = path.with_suffix(".jsonl.part")
    client = RecordingClient(build_live_client(settings, seed=seed), partial)
    # Concurrent runs must not share a collection, and the name is the run's own.
    deps = _deps(client, embedder, policy_name, settings.qdrant_url, collection=path.stem)
    run_conversation(scenario, deps, seed=seed)
    partial.replace(path)
    return path.name


def record(args: argparse.Namespace) -> int:
    settings = load_settings()
    embedder = FastEmbedEmbedder()
    scenarios = [s for s in load_scenarios() if args.scenario in (None, s.id)]
    policies = [args.policy] if args.policy else list(POLICIES)

    jobs = [
        (scenario, policy_name, seed)
        for scenario in scenarios
        for policy_name in policies
        for seed in range(args.seeds)
    ]
    print(f"recording {len(jobs)} conversations with {args.workers} workers", flush=True)

    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(_record_one, scenario, policy, seed, settings, embedder, args.runs_dir):
            (scenario.id, policy, seed)
            for scenario, policy, seed in jobs
        }
        for done, future in enumerate(as_completed(futures), start=1):
            label = futures[future]
            try:
                name = future.result()
            except Exception as error:
                # One bad conversation must not abandon the other eighty-nine.
                failures += 1
                print(f"[{done}/{len(jobs)}] FAILED {label}: {error}", file=sys.stderr, flush=True)
            else:
                print(f"[{done}/{len(jobs)}] {name}", flush=True)

    if failures:
        print(f"{failures} conversations failed and were not written", file=sys.stderr)
    return 1 if failures else 0


def replay_one(path: Path, embedder=None) -> tuple[ConversationResult, Scenario]:
    """Re-run one recorded conversation from its cassette.

    The graph is deterministic given the same completions, so this reproduces the
    original run exactly — including which drafts the guard rejected.
    """
    embedder = embedder or FastEmbedEmbedder()
    scenario_id, policy_name, seed_token = path.stem.split("__")
    scenario = load_scenario(scenario_id)
    deps = _deps(ReplayClient(path), embedder, policy_name, None)
    return run_conversation(scenario, deps, seed=int(seed_token.lstrip("s"))), scenario


def replay_all(runs_dir: Path = RUNS_DIR, embedder=None
               ) -> list[tuple[ConversationResult, Scenario]]:
    embedder = embedder or FastEmbedEmbedder()
    return [replay_one(path, embedder) for path in sorted(runs_dir.glob("*.jsonl"))]


def _collect(runs_dir: Path, embedder) -> list[RunMetrics]:
    return [
        evaluate(result, scenario, embedder)
        for result, scenario in replay_all(runs_dir, embedder)
    ]


def cassette_usage(path: Path) -> dict[str, int]:
    """Token accounting for one recorded conversation, read straight off disk."""
    records = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    return {
        "calls": len(records),
        "prompt": sum(r["usage"]["prompt_tokens"] for r in records),
        "cached": sum(r["usage"]["cached_prompt_tokens"] for r in records),
        "completion": sum(r["usage"]["completion_tokens"] for r in records),
    }


def _fmt(mean: float, sd: float, digits: int = 2) -> str:
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def _render(rows: list[RunMetrics], runs_dir: Path) -> str:
    policies = [p for p in POLICIES if any(r.policy == p for r in rows)]
    seeds = sorted({r.seed for r in rows})
    scenarios = sorted({r.scenario_id for r in rows})
    lines: list[str] = [
        "# Results",
        "",
        "Generated by `fixation-lab report` from the cassettes in `runs/`. Do not edit by hand.",
        "",
        f"{len(scenarios)} scenarios x {len(policies)} policies x {len(seeds)} seeds "
        f"= {len(rows)} conversations.",
        "",
        "## Redundant turn rate, by similarity threshold",
        "",
        "Share of agent turns within cosine `τ` of something the agent already said. "
        "Lower is better.",
        "",
        "| policy | " + " | ".join(f"τ={tau:.2f}" for tau in TAU_SWEEP) + " |",
        "|---|" + "---|" * len(TAU_SWEEP),
    ]
    for policy in policies:
        cells = []
        for tau in TAU_SWEEP:
            values = [r.redundancy[tau] for r in rows if r.policy == policy]
            cells.append(_fmt(*mean_sd(values)))
        lines.append(f"| `{policy}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Paired comparison against `naive`",
        "",
        "Same scenario, same seed, byte-identical human turns. "
        "A win is a strictly lower redundant turn rate.",
        "",
        "| policy | " + " | ".join(f"τ={tau:.2f}" for tau in TAU_SWEEP) + " |",
        "|---|" + "---|" * len(TAU_SWEEP),
    ]
    for policy in policies:
        if policy == "naive":
            continue
        cells = []
        for tau in TAU_SWEEP:
            base = {(r.scenario_id, r.seed): r.redundancy[tau] for r in rows if r.policy == "naive"}
            cand = {(r.scenario_id, r.seed): r.redundancy[tau] for r in rows if r.policy == policy}
            wins, ties, losses = paired_comparison(base, cand)
            cells.append(f"{wins}W / {ties}T / {losses}L")
        lines.append(f"| `{policy}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Metrics the guard does not optimise",
        "",
        "| policy | ruled-out recurrence | checklist coverage | turns used | guard rejections |",
        "|---|---|---|---|---|",
    ]
    for policy in policies:
        subset = [r for r in rows if r.policy == policy]
        possible = subset[0].coverage_possible if subset else 0
        lines.append(
            f"| `{policy}` | {_fmt(*mean_sd([r.recurrence for r in subset]))} "
            f"| {_fmt(*mean_sd([r.coverage for r in subset]))} / {possible} "
            f"| {_fmt(*mean_sd([r.turns for r in subset]), 1)} "
            f"| {_fmt(*mean_sd([r.guard_rejections for r in subset]))} |"
        )

    lines += [
        "",
        "## Token cost per conversation",
        "",
        "Read from the recorded `usage` fields, so these are what the provider actually",
        "billed rather than an estimate. Cache hits are charged at a fraction of a miss.",
        "",
        "| policy | LLM calls | prompt tokens | cached | cache hit rate | completion tokens |",
        "|---|---|---|---|---|---|",
    ]
    for policy in policies:
        subset = [r for r in rows if r.policy == policy]
        usage = [cassette_usage(cassette_path(r.scenario_id, r.policy, r.seed, runs_dir))
                 for r in subset]
        prompt = mean_sd([u["prompt"] for u in usage])
        cached = mean_sd([u["cached"] for u in usage])
        rate = prompt[0] and cached[0] / prompt[0]
        lines.append(
            f"| `{policy}` | {_fmt(*mean_sd([u['calls'] for u in usage]), 1)} "
            f"| {_fmt(*prompt, 0)} | {_fmt(*cached, 0)} | {rate:.0%} "
            f"| {_fmt(*mean_sd([u['completion'] for u in usage]), 0)} |"
        )

    lines += ["", "## Per scenario, redundant turn rate at τ=0.85", "",
              "| scenario | " + " | ".join(f"`{p}`" for p in policies) + " |",
              "|---|" + "---|" * len(policies)]
    for scenario_id in scenarios:
        cells = [
            _fmt(*mean_sd([r.redundancy[0.85] for r in rows
                           if r.policy == p and r.scenario_id == scenario_id]))
            for p in policies
        ]
        lines.append(f"| {scenario_id} | " + " | ".join(cells) + " |")

    return "\n".join(lines) + "\n"


def _render_session(rows: list[RunMetrics], runs_dir: Path, embedder) -> str:
    """A side-by-side transcript of the run where the naive agent circled hardest.

    The tables say the counter-measures work. This is so a reader can see the
    failure rather than take the number on trust.
    """
    worst = max((r for r in rows if r.policy == "naive"), key=lambda r: r.redundancy[0.85])
    columns = {
        policy: replay_one(cassette_path(worst.scenario_id, policy, worst.seed, runs_dir),
                           embedder)[0]
        for policy in ("naive", "guarded")
    }
    scenario = load_scenario(worst.scenario_id)

    lines = [
        "# Example session",
        "",
        "Generated by `fixation-lab report`. Do not edit by hand.",
        "",
        f"Scenario `{worst.scenario_id}`, seed {worst.seed} — the recorded run in which the",
        f"naive agent repeated itself most ({worst.redundancy[0.85]:.0%} of turns within",
        "cosine 0.85 of an earlier turn). Both columns received these exact human turns;",
        "nothing differs but the policy.",
        "",
        f"> {scenario.brief}",
        "",
    ]
    for index, human in enumerate(scenario.human_turns):
        lines.append(f"### Turn {index}")
        lines.append("")
        lines.append(f"**Engineer.** {human}")
        lines.append("")
        for policy, result in columns.items():
            turn = next((t for t in result.turns if t.turn == index), None)
            said = turn.question if turn else "_(concluded the debrief earlier)_"
            lines.append(f"- **`{policy}`** — {said}")
        lines.append("")
    return "\n".join(lines) + "\n"


def report(args: argparse.Namespace) -> int:
    embedder = FastEmbedEmbedder()
    rows = _collect(args.runs_dir, embedder)
    if not rows:
        print(f"no cassettes in {args.runs_dir}; run `fixation-lab record` first",
              file=sys.stderr)
        return 1
    rendered = _render(rows, args.runs_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered, encoding="utf-8")
    session_path = args.out.parent / "example-session.md"
    session_path.write_text(_render_session(rows, args.runs_dir, embedder), encoding="utf-8")
    # The tables carry Greek letters; a Windows console defaults to a codepage
    # that cannot encode them and would abort the command on the last line.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(rendered)
    print(f"written to {args.out} and {session_path}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fixation-lab")
    sub = parser.add_subparsers(dest="command", required=True)

    rec = sub.add_parser("record", help="run live against a provider and write cassettes")
    rec.add_argument("--scenario", default=None)
    rec.add_argument("--policy", default=None, choices=sorted(POLICIES))
    rec.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    rec.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    rec.add_argument("--workers", type=int, default=6,
                     help="conversations in flight at once; each is internally sequential")
    rec.set_defaults(func=record)

    rep = sub.add_parser("report", help="replay cassettes and regenerate the results table")
    rep.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    rep.add_argument("--out", type=Path, default=RESULTS_PATH)
    rep.set_defaults(func=report)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
