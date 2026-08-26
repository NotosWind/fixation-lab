# fixation-lab — design

The design note written before the code. Kept in the repository because the
reasoning behind the measurement setup is the interesting part, and a reader
who disagrees with the setup should be able to find out why it is what it is.

---

## 1. What is being measured

A conversational agent with long-term memory drifts into **fixation**: it
re-raises a topic it already covered, re-proposes a hypothesis that was already
ruled out, and re-asks for information the human already gave it. The
conversation stops advancing while still producing fluent text, so nothing
crashes and nothing looks broken.

This repository reproduces that failure on a neutral domain, measures it, applies
four specific counter-measures, and measures again.

## 2. Domain

**Blameless incident debrief.** The agent facilitates a post-incident review: it
interviews an on-call engineer about an outage, accumulates atomic facts
(timeline events, observed signals, actions taken, hypotheses and their status),
and on each turn must ask the *next useful question*.

Chosen because fixation is the natural failure mode here rather than a
constructed one. An agent whose objective is "find the root cause" and whose
memory is its own prior output will lock onto the first plausible hypothesis and
circle it, which is exactly the behaviour under study. The domain is also legible
to an engineering reader in one sentence.

## 3. Architecture

One LangGraph state graph, four nodes:

```
                    ┌──────────┐
   human turn ─────►│  ingest  │  extract facts from the answer → dedup → Qdrant,
                    └────┬─────┘  close the checklist items it answers
                         ▼
                    ┌──────────┐
                    │ retrieve │  Qdrant: relevant facts + everything ruled out
                    └────┬─────┘
                         ▼
                    ┌──────────┐
                    │  reason  │  LLM → {question, targets, hypothesis, conclude}
                    └────┬─────┘
                         ▼
                    ┌──────────┐   fixated?  ──┐
                    │  guard   │───────────────┘ retry with exhausted topics named
                    └────┬─────┘   → otherwise emit                    (max 2)
                         ▼
                        END
```

`guard → reason` is a conditional edge back into the graph. It is the only cycle
and it exists for a reason, rather than as a demonstration that LangGraph
supports cycles.

Ingest runs first rather than last. The engineer's answer to the previous
question has to be in the store *before* this turn retrieves, or the agent can
ask for something it was told one turn ago — which is the failure being measured.

Ingest runs for every policy, naive included. For the guarded policies it is
memory; for naive it is instrumentation, because coverage has to be comparable
across arms and the naive prompt never reads the store.

## 4. The three policies

The agents are **the same graph parameterised by a `Policy` object**, not
separate implementations. Anything else makes the comparison unfalsifiable: a
reader cannot tell whether a difference came from the counter-measures or from
incidental differences between two hand-written agents.

| | `naive` | `memory_only` | `guarded` |
|---|---|---|---|
| Memory in the prompt | raw transcript, including the agent's own prior turns | extracted facts only | extracted facts only |
| Objective | one static string, re-injected every turn, never completable | decomposed into checklist items that close as they are answered | same |
| `guard` node | bypassed | bypassed | novelty gate + exhausted-topic list |
| Right to not ask | none — must produce a question every turn | may conclude the debrief | may conclude the debrief |
| Prompt layout | transcript inlined into the system block | deterministic system block, volatile state in the user block | same |

`memory_only` is the **ablation**, and it is the most important column. The
guarded policy's runtime gate optimises a quantity adjacent to the headline
metric, so a comparison of `guarded` against `naive` alone would not distinguish
a real effect from an agent being graded on what it was tuned for. `memory_only`
applies every counter-measure *except* the gate. Whatever improvement it shows
is attributable to the memory redesign, which nothing in the metric rewards
directly.

Each row is a root cause carried over from a production incident-agent
investigation, restated on a neutral domain:

- **Non-completable objective.** A goal string that no event can satisfy is
  re-injected on every turn and becomes the topic the agent fixates on.
- **Memory of output, not experience.** Storing the agent's own narration means
  every turn few-shots the model on its own phrasing and topic selection. This is
  the engine of fixation, not a side effect of it.
- **Forced reply.** With no legal way to say "nothing further here", an agent
  with nothing new converts that into a restatement of its goal.
- **Prompt layout.** Mutable state in the system block was expected to break the
  prefix cache and cost money. It was the one prediction the measurement
  contradicted: a prefix cache rewards an append-only prefix, and a growing
  transcript is append-only, so the naive layout caches *better*. The layout
  change is kept because it is what stops the agent seeing its own prose; the
  cost claim is retracted and the token table reports the actual figures.

## 5. Metrics

Three, computed from recorded runs.

**`redundant_turn_rate`** — share of agent turns whose embedding is within
cosine distance `τ` of any earlier agent turn in the same conversation. The
headline number.

**`ruled_out_recurrence`** — count of turns proposing a hypothesis already
recorded as ruled out. Domain-specific and unambiguous.

**`coverage@12`** — how many ground-truth unknowns are closed within 12 turns.
Present as a guard against the obvious way to game the first metric: an agent
that never repeats itself because it wanders is not better, and without a
coverage number the headline metric alone would not show that.

### Threshold sweep

`redundant_turn_rate` depends on `τ`, and any single value is an arbitrary
choice. The metric is therefore computed at `τ ∈ {0.75, 0.80, 0.85, 0.90}` and
the README reports all four. The claim being made is that the ordering between
policies holds across the sweep — not that some specific number at some specific
threshold is meaningful.

### Repetition and spread

LLM output is non-deterministic, so a single run per scenario is a sample, not a
measurement. The suite runs **6 scenarios × 3 policies × 5 seeds = 90
conversations**. The README reports mean ± standard deviation, and — because
every policy sees byte-identical human turns — the **paired** result: in how many
of the 30 (scenario, seed) pairs a policy scored better than `naive`. A paired
count is the stronger statement, since it cancels between-scenario variance
entirely.

## 6. Reproducibility

A scenario is an incident **fact sheet** (ground truth: what actually happened,
which unknowns exist) plus a **scripted sequence of human turns**. Both policies
receive byte-identical human turns. The environment is therefore held fixed and
the only difference between arms is the agent.

Scripted rather than LLM-simulated on purpose: a simulated interviewee would
react differently to a repetitive agent than to a focused one, which is realistic
but makes the arms incomparable, and adds a second source of variance to a
measurement whose entire point is variance control.

Real runs against a live provider are recorded to `runs/*.jsonl`. `pytest`
replays them. Consequences:

- the full eval suite and every number in the README are recomputable with no API
  key and no Docker,
- CI needs no secrets,
- the recorded transcripts are auditable — a reader who distrusts the numbers can
  read what the model actually said.

Qdrant runs in-process (`QdrantClient(":memory:")`) under test and as a
container from `docker-compose.yml` for live runs. Embeddings come from local
`fastembed` (`BAAI/bge-small-en-v1.5`, CPU, no API key), so the similarity metric
is deterministic and does not depend on a paid embedding endpoint.

## 7. Eval suite

Two tiers, split by whether a metric needs an LLM judge.

**Deterministic (runs in CI, no keys):** custom DeepEval metrics over replayed
conversations — `NonRepetitionMetric`, `MemoryPersistenceMetric`,
`FactRecallMetric` — plus unit tests for the fact store, dedup, and the guard.

**Judged (marked `live`, skipped without keys):** one stock DeepEval
conversational metric — `KnowledgeRetentionMetric`, which measures whether the
agent asks for information already supplied, i.e. the phenomenon under study —
and one RAGAS retrieval metric over the facts pulled from Qdrant.

The stock metric is included deliberately: custom metrics exercise DeepEval more
deeply, but the standard path should be present too.

## 8. Tracing

Langfuse wraps the graph nodes and the LLM calls, so per-node latency and the
token split between prompt sections are observable on a live run. It activates
when keys are present and degrades to a no-op decorator otherwise; nothing in the
test path depends on it.

Token accounting for the reported results does not go through Langfuse. Every
completion's `usage` is written into the cassette, so the cost table is
recomputable offline from the committed runs like everything else.

## 9. Scope

Roughly 1400 lines. The repository is meant to be readable end to end in about
twenty minutes, which is a harder constraint than it sounds and is the reason for
6 scenarios rather than 19, three metrics rather than eight, and one graph rather
than two.

Not in scope: a UI, multi-user state, persistence beyond the local Qdrant
collection, streaming, or provider support beyond the two behind the interface.

## 10. Known weaknesses of this design

- The ground truth, the unknowns list, and the agent's prompts are authored by
  the same person. Scenarios can be unintentionally shaped toward the behaviour
  the counter-measures produce. Stated in the README, not only here.
- `redundant_turn_rate` measures semantic self-similarity, which is a proxy for
  fixation, not fixation itself. A legitimate follow-up question after a
  non-answer can score as a repeat.
- Six scenarios is a small sample even with five seeds each.
- The guarded policy costs more per turn: fact extraction is a second LLM call,
  and guard retries occasionally add a third.
- Putting the checklist in the prompt introduces a repetition source of its own —
  the model sometimes returns a checklist item's wording verbatim, and two turns
  that do so are identical strings. This was visible in a pilot run before the
  full sweep and deliberately left unfixed: tuning the prompt against a metric
  after reading the metric is how a result stops meaning anything.
