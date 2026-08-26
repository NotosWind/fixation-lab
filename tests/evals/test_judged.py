"""LLM-judged metrics: one stock DeepEval conversational metric and one RAGAS
retrieval metric.

Marked `live` and deselected by default, because both need an API key. Run with:

    pytest -m live

`KnowledgeRetentionMetric` is the stock metric worth having here: it measures
whether the chatbot asks for information the user already supplied, which is the
phenomenon this repository is about, graded by a judge instead of by cosine
distance. It is a useful cross-check on the deterministic metric precisely
because it does not share its failure modes.
"""

from __future__ import annotations

import os

import pytest

from fixation_lab.evals import conversation_test_case
from fixation_lab.run import RUNS_DIR, replay_one

pytestmark = pytest.mark.live

GUARDED = sorted(RUNS_DIR.glob("*__guarded__s0.jsonl"))


def _judge():
    from deepeval.models import DeepSeekModel

    key = os.getenv("DEEPSEEK_API_KEY")
    if not key:
        pytest.skip("DEEPSEEK_API_KEY not set")
    return DeepSeekModel(model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
                         api_key=key, temperature=0)


@pytest.mark.parametrize("path", GUARDED, ids=lambda p: p.stem)
def test_stock_knowledge_retention(path, embedder):
    from deepeval import assert_test
    from deepeval.metrics import KnowledgeRetentionMetric

    result, scenario = replay_one(path, embedder)
    assert_test(
        conversation_test_case(result, scenario),
        [KnowledgeRetentionMetric(threshold=0.6, model=_judge(), async_mode=False)],
        run_async=False,
    )


@pytest.mark.parametrize("path", GUARDED, ids=lambda p: p.stem)
def test_ragas_context_relevance_of_the_retrieved_facts(path, embedder):
    """Are the facts pulled out of Qdrant pertinent to the turn they were pulled for?

    `ContextPrecisionWithoutReference` was the obvious first choice and it is the
    wrong metric for this pipeline. It asks whether the retrieved context helped
    produce the response, and scored 0.0 on most turns — correctly. This agent's
    next question deliberately targets a checklist item the facts do *not* cover,
    so retrieval is not supposed to support the output. Retrieval here exists to
    stop the agent revisiting what it holds, not to answer with it.

    `ContextRelevance` judges retrieval against the input instead, which is what
    the store is actually keyed on. Note that it saturates at 1.0 on these runs:
    it is a sanity check that would catch a broken retriever, not a discriminating
    measure.
    """
    import asyncio

    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import ContextRelevance

    key = os.getenv("DEEPSEEK_API_KEY")
    if not key:
        pytest.skip("DEEPSEEK_API_KEY not set")

    result, _ = replay_one(path, embedder)
    scored = [t for t in result.turns if t.retrieved]
    if not scored:
        pytest.skip("this run retrieved nothing")

    # AsyncOpenAI, not OpenAI: ragas routes both score() and ascore() through its
    # async generate path and refuses a synchronous client outright.
    metric = ContextRelevance(
        llm=llm_factory(
            os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
            client=AsyncOpenAI(api_key=key, base_url="https://api.deepseek.com"),
        )
    )
    # One event loop for every call. asyncio.run() per turn closes the loop the
    # AsyncOpenAI connection pool is bound to, and the next call dies on it.
    async def score_all():
        results = await asyncio.gather(
            *(
                metric.ascore(user_input=turn.human, retrieved_contexts=turn.retrieved)
                for turn in scored[:4]
            )
        )
        return [result.value for result in results]

    scores = asyncio.run(score_all())
    assert sum(scores) / len(scores) >= 0.7, f"context relevance {scores}"
