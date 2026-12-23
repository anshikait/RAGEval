
import os
from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from evals.groq_judge import GroqJudge
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    ContextualRecallMetric,
    ContextualPrecisionMetric,
)

from src.retriever import build_retriever
from evals.harness import (
    load_goldens,
    summarize_by_metric,
    print_summary,
)

load_dotenv()

GOLDEN_PATH = "goldens/retriever_goldens.json"

# Explicit Gemini provider
JUDGE_MODEL = "openai/gpt-oss-20b"

THRESHOLD = 0.7


def run(retriever):

    # 1. Verify API key
    if not os.getenv("GROQ_API_KEY"):
        raise ValueError(
        "GROQ_API_KEY not found. Check your .env file."
    )

    # 2. Load golden dataset
    goldens = load_goldens(GOLDEN_PATH)[3:8]

    print(f"\nLoaded {len(goldens)} golden test cases.")

    # 3. Run retriever
    test_cases = []

    for i, g in enumerate(goldens, start=1):

        print(f"Retrieving context: {i}/{len(goldens)}")

        retrieved = retriever.invoke(g["query"])

        retrieval_context = [
            doc.page_content for doc in retrieved
        ]

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                expected_output=g["ideal_answer"],
                retrieval_context=retrieval_context,
                actual_output="Generator not evaluated in this run."
            )
        )

    # 4. Initialize Groq judge
    judge = GroqJudge(model=JUDGE_MODEL)

    # Define evaluation metrics
    metrics = [
        ContextualRecallMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
            async_mode=False
        ),

        ContextualPrecisionMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
            async_mode=False
        ),
    ]

    # 5. Evaluate with controlled concurrency
    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,

        async_config=AsyncConfig(
            run_async=False,
            max_concurrent=1,
            throttle_value=15
        ),

        hyperparameters={
            "retriever": "Chroma",
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "chunk_size": 1000,
            "chunk_overlap": 150,
            "top_k": 5,
            "judge_model": JUDGE_MODEL,
            "golden_set": GOLDEN_PATH,
        },
    )

    return summarize_by_metric(result)


def run_local():
    """Build retriever and evaluate it."""
    retriever = build_retriever()
    return run(retriever)


if __name__ == "__main__":
    print_summary("retriever", run_local())
