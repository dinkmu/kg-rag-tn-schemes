from deepeval import evaluate
from deepeval.evaluate.configs import CacheConfig
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase

from src.guardrails_rag import GuardrailedGraphRAG


def run_deepeval(bot: GuardrailedGraphRAG, questions: list[str]) -> None:
    test_cases: list[LLMTestCase] = []
    for q in questions:
        answer, context, blocked = bot.ask(q)
        print(f"\n[Eval] Q: {q}\nBlocked: {blocked}\nA: {answer}\n" + "-" * 50)
        test_cases.append(
            LLMTestCase(
                input=q,
                actual_output=answer,
                retrieval_context=context,
            )
        )

    metrics = [
        FaithfulnessMetric(threshold=0.7),
        AnswerRelevancyMetric(threshold=0.7),
    ]
    evaluate(
        test_cases=test_cases,
        metrics=metrics,
        cache_config=CacheConfig(write_cache=False),
    )