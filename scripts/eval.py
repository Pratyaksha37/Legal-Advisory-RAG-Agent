"""Run LangSmith evaluation on the legal RAG pipeline."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from langsmith import Client
from langsmith.evaluation import evaluate

from src.config.settings import settings

client = Client()


def keyword_presence(output, expected):
    return 1.0 if expected.lower() in output.lower() else 0.0


def main():
    dataset_name = "legal-qa"

    dataset = client.create_dataset(
        dataset_name=dataset_name,
        description="Legal Q&A pairs for Indian law RAG evaluation",
    )

    with open(Path(__file__).parent / "eval_dataset.jsonl") as f:
        examples = [json.loads(line) for line in f if line.strip()]

    inputs = [{"query": ex["query"]} for ex in examples]
    outputs = [{"expected": ex["expected"]} for ex in examples]

    client.create_examples(
        inputs=inputs,
        outputs=outputs,
        dataset_id=dataset.id,
    )

    print(f"Dataset '{dataset_name}' created with {len(examples)} examples.")

    from src.pipeline.orchestrator import PipelineOrchestrator
    from src.retrieval.reranker import NoopReranker

    pipeline = PipelineOrchestrator(reranker=NoopReranker())
    pipeline.initialize()

    def target_func(query: str):
        result = pipeline.ask(query)
        return result.answer

    experiment_results = evaluate(
        target_func,
        data=dataset_name,
        evaluators=[keyword_presence],
        experiment_prefix="legal-rag-eval",
        max_concurrency=4,
    )

    print(f"\nExperiment results: {experiment_results}")
    print(f"Summary: {experiment_results.summary}")


if __name__ == "__main__":
    main()
