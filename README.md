# fixation-lab

A conversational agent that runs a blameless incident debrief — and a measurement
of how much it talks in circles, before and after the counter-measures.

Same graph, same scripted interviewee, same seeds; only the policy changes. Every
number below is recomputed from committed transcripts by `pytest` — no API key,
no running service, no Docker.

---

## The problem

Give an LLM agent a goal, a memory, and a dozen turns to work in, and it will
often stop advancing while still producing fluent, plausible text. It re-asks
what it was told two turns ago. It re-proposes a cause the human already
eliminated. It circles one topic and calls it thoroughness.

Nothing crashes. No test fails. Latency and token counts look normal. The
conversation is simply no longer going anywhere, and the only way to see that is
to measure it.

Three things make it happen, and they compound:

- **An objective that cannot complete.** "Find the root cause" is re-injected on
  every turn and no event can discharge it, so it becomes the thing the agent
  keeps returning to.
- **Memory that stores the agent's own output.** An agent shown a transcript of
  its own prior replies is being few-shot prompted on its own topic selection
  every single turn. This is the engine of fixation, not a symptom of it.
- **No legal way to say "nothing further here."** An agent required to produce a
  question every turn, with nothing new to ask, restates its goal instead.

This repository reproduces all three on a neutral domain, measures the result,
fixes them, and measures again.

---

## What it does

The agent facilitates a post-incident review. It interviews the engineer who was
on call, accumulates atomic facts about the incident — timeline events, signals,
actions, hypotheses, and eliminated causes — and on each turn must ask the *next
useful question*.

The domain was chosen because fixation is the natural failure here rather than a
constructed one, and because "did it re-propose a cause that was already ruled
out" is an unambiguous thing to count.

---

## How it works

One LangGraph state graph:

```
                    ┌──────────┐
   human turn ─────►│  ingest  │  facts out of the answer → dedup → Qdrant,
                    └────┬─────┘  close the checklist items it answers
                         ▼
                    ┌──────────┐
                    │ retrieve │  relevant facts + everything ruled out
                    └────┬─────┘
                         ▼
                    ┌──────────┐
                    │  reason  │  LLM → {question, targets, hypothesis, conclude}
                    └────┬─────┘
                         ▼
                    ┌──────────┐   too close to something
                    │  guard   │───already asked? ──┐
                    └────┬─────┘   retry, naming the exhausted topics (max 2)
                         ▼                          │
                        END  ◄────────────── reason ◄┘
```

Three agents run on that graph, differing only by a `Policy` object:

| | `naive` | `memory_only` | `guarded` |
|---|---|---|---|
| Memory in the prompt | raw transcript, its own replies included | extracted facts only | extracted facts only |
| Objective | one static string, never completable | a checklist whose items close as they are answered | same |
| Novelty guard | off | off | on |
| May end the debrief | no | yes | yes |
| Prompt layout | transcript inlined in the system block | static system block, volatile state in the user block | same |

`memory_only` is the ablation and it is the column that matters most — see
[Design decisions](#design-decisions-worth-noting).

---

## Results

6 scenarios × 3 policies × 5 seeds = **90 recorded conversations**, `deepseek-chat`
at temperature 0.7. Full tables in [docs/results.md](docs/results.md), regenerated
by `fixation-lab report`.

**Redundant turn rate** — share of agent turns within cosine `τ` of something the
agent already said. Lower is better.

| policy | τ=0.75 | τ=0.80 | τ=0.85 | τ=0.90 |
|---|---|---|---|---|
| `naive` | 0.85 ± 0.11 | 0.64 ± 0.14 | 0.38 ± 0.16 | 0.19 ± 0.13 |
| `memory_only` | 0.64 ± 0.17 | 0.44 ± 0.18 | 0.22 ± 0.15 | 0.10 ± 0.11 |
| `guarded` | 0.59 ± 0.15 | 0.28 ± 0.14 | 0.01 ± 0.03 | 0.00 ± 0.00 |

The ordering holds at every threshold in the sweep. **Paired** on identical
inputs, over the 30 (scenario, seed) pairs at τ=0.85: `guarded` beats `naive` in
**30 of 30**; `memory_only` in **21, tying 1 and losing 8**.

**Metrics the guard does not optimise:**

| policy | ruled-out recurrence | checklist coverage | guard rejections |
|---|---|---|---|
| `naive` | 1.83 ± 1.88 | 6.00 ± 1.49 / 10 | — |
| `memory_only` | 0.80 ± 1.27 | 6.30 ± 1.49 / 10 | — |
| `guarded` | 0.80 ± 1.10 | 5.90 ± 1.60 / 10 | 3.27 ± 2.12 |

### How to read this

**Discount the guarded column on the headline metric.** The guard rejects drafts
too close to earlier ones, so of course it scores well on a metric that counts
drafts too close to earlier ones — and its threshold, 0.85, is one of the sweep
points. Treat that cell as an upper bound, not as evidence.

The number that carries weight is `memory_only`: **0.38 → 0.22 at τ=0.85, a 42%
reduction with the gate switched off**, from the memory redesign alone. The
`guarded` figures at τ=0.75 and τ=0.80 are also worth more than the τ=0.85 one,
since a gate at 0.85 cannot have caught everything a looser threshold counts —
and there it still runs 0.59 and 0.28 against naive's 0.85 and 0.64.

**The guard contributes nothing to the failure that matters most.** Re-proposing
an eliminated cause falls from 1.83 to 0.80 per conversation — and `guarded` and
`memory_only` are identical on it, 0.80 each. That improvement is entirely the
fact memory, which keeps ruled-out causes in context regardless of retrieval
score. The gate does not help, and had the ablation not been run, it would have
looked like it did.

**Repetition was not traded for progress.** Coverage is 6.00 / 6.30 / 5.90 out of
10 with a spread of about 1.5 — indistinguishable across arms. The counter-measures
do not improve coverage; they just do not buy the repetition number by wandering.

**The cost went the wrong way.** Billed prompt tokens per conversation: `naive`
11.7k at a 49% cache hit rate, `memory_only` 10.2k at 3%, `guarded` 12.5k at 13%.
Extraction is a second LLM call, guard retries add a third, and the naive
append-only transcript is exactly the shape a prefix cache rewards. At twelve
turns the counter-measures are a quality win and a cost loss.

---

## Design decisions worth noting

**The arms are one graph, not two codebases.** `naive`, `memory_only` and
`guarded` are the same four nodes parameterised by a dataclass. If they were
separate implementations, no reader could tell whether a difference came from the
counter-measures or from incidental differences in how each was written.

**Memory holds facts, not replies.** After each answer, an extraction call turns
it into atomic facts — `timeline`, `signal`, `action`, `hypothesis`, `ruled_out` —
which are what the prompt carries. The agent never sees its own prose. This is
the single change with the largest effect, and it is the one nothing in the
headline metric rewards directly.

**Deduplication happens on write, by vector similarity.** Ten paraphrases of "the
deploy went out at 14:02" are not a storage problem; they crowd the retrieved
context and push the agent back onto ground it has finished with. Dedup is
within a kind, so "restarted the pods" as an *action* and as a *ruled-out cause*
remain two different facts.

**Ruled-out causes bypass relevance ranking.** They are always in context
regardless of their retrieval score, because forgetting them is precisely how an
agent re-proposes a dead hypothesis.

**The objective is a checklist that can close.** Ten generic debrief items —
identical for every scenario, containing no knowledge of any particular incident.
Items are removed from the prompt as facts answer them, so the objective shrinks
as the conversation progresses instead of being restated forever.

**The guard can fail, on purpose.** A drafted question within cosine 0.85 of an
earlier one is sent back to the reasoning node with the exhausted topics named —
at most twice, after which it is emitted anyway. A gate that could guarantee
non-repetition would make the metric measure the gate rather than the agent.

**The ablation is the point.** The guard optimises something adjacent to the
headline metric, which is a real threat to the result rather than one to argue
away. `memory_only` runs every counter-measure *except* the guard. Whatever it
gains over `naive` is attributable to the memory redesign alone.

**The threshold is swept, not chosen.** `redundant_turn_rate` depends on a cosine
threshold, and any single value is arbitrary. It is reported at four. The claim
is that the ordering holds across the sweep — not that some number at some
threshold is meaningful.

The sweep does not launder the guard, and the README does not pretend otherwise:
the guard's runtime threshold is 0.85, the same as one of the sweep points, and
moving it would be cosmetic because a gate built on the same similarity function
correlates with the metric at every threshold. That is what the ablation is for.

**Comparison is paired, and coverage is reported next to repetition.** Both arms
receive byte-identical human turns, so pairing on (scenario, seed) cancels
between-scenario variance. And a repetition number on its own is trivially gamed
by an agent that never repeats itself because it never pursues anything —
`coverage` exists to make that visible if it happens.

**Ingest runs before retrieve, not after.** The answer to the previous question
must be in the store before this turn retrieves, or the agent can ask for
something it was told one turn ago. That is the failure being measured, so the
node order is load-bearing.

**Numbers are recomputable without a key.** Live runs write every completion to a
JSONL cassette. `pytest` replays them, and replay is strict: it verifies that the
prompt it is being asked to answer is the prompt that was recorded, so editing a
prompt breaks replay loudly instead of quietly reporting stale figures. CI needs
no secrets and no services — only enough network to install dependencies and
fetch the embedding model, which it caches.

**Embeddings are local.** Every similarity number here — the guard, dedup, the
metric — comes from `bge-small-en-v1.5` running on CPU. Behind a paid endpoint,
none of it would be reproducible by a reader without an account.

**Context precision is the wrong RAGAS metric for this retriever.** It was the
first choice and it scored 0.0 on most turns — correctly, as it turns out. It
asks whether the retrieved context helped produce the response, and this agent's
next question deliberately targets a checklist item the retrieved facts do *not*
cover. Retrieval here exists to stop the agent revisiting what it already holds,
not to answer with it. `ContextRelevance`, which judges retrieval against the
input the store was keyed on, is the metric that matches the pipeline.

**The prompt-caching prediction was wrong, and the table says so.** The
counter-measures keep a byte-stable system block with all volatile state in the
user block, which was expected to preserve the provider's prefix cache. Measured,
it goes the other way: a prefix cache rewards an *append-only* prefix, and the
naive transcript is append-only, so `naive` gets the higher hit rate while
`guarded` caches only its short static header. The token table is generated from
the recorded `usage` fields, so it reports what was actually billed. The
counter-measures are a repetition win and, at twelve turns on this provider, a
cost loss.

---

## Running it

Nothing below needs an API key.

```bash
git clone https://github.com/NotosWind/fixation-lab
cd fixation-lab
python -m venv .venv && .venv/Scripts/activate   # Linux/macOS: source .venv/bin/activate
pip install -e ".[eval,dev]"
pytest
```

`pytest` replays the 90 committed conversations, recomputes every metric, and
asserts the headline claim — that the counter-measures beat the naive agent at
every threshold in the sweep. To regenerate the results tables:

```bash
fixation-lab report
```

Recording fresh runs needs a provider key and, optionally, a real Qdrant:

```bash
cp .env.example .env        # then set DEEPSEEK_API_KEY
docker compose up -d        # optional; without QDRANT_URL the store runs in-process
fixation-lab record --seeds 5
```

`LLM_PROVIDER=anthropic` switches providers; the interface is one method in
`llm.py`, so a third provider is a small class.

The LLM-judged evals — one stock DeepEval conversational metric and one RAGAS
retrieval metric — are deselected by default and run with `pytest -m live`. They
need a key and take roughly half an hour, since a conversational judge grades
every turn one call at a time.

Langfuse activates when `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set
and is a no-op otherwise. With it on, each graph node is a span and the token
split between the static and volatile prompt sections is visible per turn.

---

## Layout

```
fixation_lab/
  graph.py        the four nodes and the guard cycle; run_conversation
  policy.py       the checklist, and what separates the three agents
  prompts.py      system and user blocks, and which state goes where
  facts.py        the fact model and strict parsing of extraction output
  memory.py       Qdrant fact store with write-time dedup
  embeddings.py   local embeddings, cached and thread-safe
  metrics.py      redundancy sweep, ruled-out recurrence, coverage, pairing
  evals.py        DeepEval metrics over a replayed conversation
  llm.py          provider interface, and strict record/replay cassettes
  run.py          record and report commands
  scenarios/      six scripted incidents with held-out ground truth
runs/             recorded conversations; the evidence for every number here
docs/design.md    the design note written before the code
docs/results.md   generated by `fixation-lab report`
```

---

## Limitations

- **The ground truth, the checklist, and the agent's prompts were written by the
  same person.** Scenarios can be shaped, without intending to, toward the
  behaviour the counter-measures produce. This is the weakness a reader should
  weigh most heavily, and it is not fixable by anything inside this repository —
  it would take scenarios authored by someone who had not seen the agent.
- The interviewee is scripted and does not react to what the agent asks. This is
  deliberate — it holds the environment fixed so the arms are comparable — but it
  means a repetitive agent is never punished by an irritated human, and the
  conversations are less realistic than a live interview.
- `redundant_turn_rate` measures semantic self-similarity, which is a proxy for
  fixation rather than fixation itself. A reasonable follow-up question after a
  vague answer can score as a repeat.
- Putting the checklist in the prompt creates a repetition source of its own: the
  model sometimes returns an item's wording verbatim, and two turns that do so
  are identical strings. This was visible in a pilot run and deliberately left
  unfixed — tuning a prompt against a metric after reading the metric is how a
  result stops meaning anything.
- **The memory redesign helps on average, not universally.** With the gate off,
  `memory_only` loses to `naive` in 8 of 30 paired runs at τ=0.85. The mean
  improvement is real; a claim that it always improves things is not supported.
- Fact recall swings from 0.30 to 0.90 depending on the scenario, and
  `queue-backlog` is consistently at the bottom (0.3–0.4 across all five seeds).
  Whether that is the agent, the ground-truth wording, or the 0.60 match
  threshold is not established here.
- Six scenarios is a small sample even at five seeds each, and all of them are
  infrastructure incidents written in one sitting, so they share a house style.
- Recorded against `deepseek-chat` only. Nothing here shows the effect holds for
  another model, and the fixation tendencies of models differ.
- The counter-measures cost more per conversation here, not less: extraction is a
  second LLM call, guard retries add a third, and the naive layout caches better.
  Fact memory keeps the prompt bounded while a transcript grows without limit, so
  the cost curves should cross at some conversation length — but twelve turns is
  not long enough to show it, and nothing here demonstrates where that point is.
- Facts are never revised. An engineer who corrects themselves later in the
  interview leaves both versions in the store.
- The RAGAS retrieval check saturates: context relevance scores 1.0 on every run
  measured. It would catch a broken retriever and it does not distinguish good
  retrieval from adequate retrieval, so it is a sanity check rather than a result.

---

## Provenance

A port of a production diagnosis onto a standard stack. The original was an
agent whose dialogue had collapsed into a loop; the investigation traced it to an
immutable goal string, a memory that stored the agent's own narration, and a
forced-reply rule that turned "nothing to add" into a restatement. That system
was written from scratch, and none of its code, prompts, or data appears here —
only the findings, reimplemented on a neutral domain with the measurement the
original lacked.

Built with LangGraph, Qdrant, Langfuse, DeepEval and RAGAS. MIT licensed.
