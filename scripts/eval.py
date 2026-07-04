"""Run LangSmith evaluation on the legal RAG pipeline."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from openai import OpenAI
from langsmith import Client
from langsmith.evaluation import evaluate

from src.config.settings import settings

client = Client()

JUDGE_BASE_URL = "https://api.groq.com/openai/v1"
JUDGE_MODEL = "llama-3.3-70b-versatile"


def _judge(judge_prompt: str) -> float:
    api_key = settings.llm_api_key
    if not api_key:
        return 0.0
    llm = OpenAI(base_url=JUDGE_BASE_URL, api_key=api_key)
    resp = llm.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": judge_prompt}],
        temperature=0.0,
        max_tokens=10,
    )
    text = resp.choices[0].message.content.strip()
    try:
        return max(0.0, min(1.0, float(text)))
    except ValueError:
        return 0.0


def keyword_presence(output, expected):
    return 1.0 if expected.lower() in output.lower() else 0.0


def correctness(run, example):
    question = example.inputs["query"]
    expected = example.outputs["expected"]
    answer = run.outputs["answer"]
    prompt = f"""You are evaluating a legal RAG system. Score the answer 0-1.

Question: {question}
Expected answer contains: {expected}
Actual answer: {answer}

Score 0-1 based on whether the actual answer correctly addresses the question.
- 0 = wrong or hallucinated
- 0.5 = partially correct but incomplete or has minor errors
- 1 = fully correct and addresses the question

Return only a number between 0 and 1 with no explanation."""
    return {"key": "correctness", "score": _judge(prompt)}


def faithfulness(run, example):
    question = example.inputs["query"]
    answer = run.outputs["answer"]
    prompt = f"""You are evaluating a legal RAG system. Score faithfulness 0-1.

Question: {question}
Answer: {answer}

Does the answer contain any information, statutes, section numbers, or legal principles
that appear to be fabricated or not grounded in actual Indian law? 
- 0 = clearly hallucinated or contains made-up legal content
- 0.5 = some minor uncertainty about accuracy
- 1 = completely faithful, no hallucinations detected

Return only a number between 0 and 1 with no explanation."""
    return {"key": "faithfulness", "score": _judge(prompt)}


def coverage(run, example):
    question = example.inputs["query"]
    expected = example.outputs["expected"]
    answer = run.outputs["answer"]
    prompt = f"""You are evaluating a legal RAG system. Score coverage 0-1.

Question: {question}
Key terms expected in answer: {expected}
Actual answer: {answer}

Score 0-1 based on how many key legal terms from the expected answer appear
or are properly addressed in the actual answer.
- 0 = no key terms addressed
- 0.5 = some key terms addressed but missing others
- 1 = all key legal terms properly addressed

Return only a number between 0 and 1 with no explanation."""
    return {"key": "coverage", "score": _judge(prompt)}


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
        return {"answer": result.answer, "confidence": result.confidence,
                "retrieved_docs": len(result.retrieved_documents)}

    experiment_results = evaluate(
        target_func,
        data=dataset_name,
        evaluators=[keyword_presence, correctness, faithfulness, coverage],
        experiment_prefix="legal-rag-eval",
        max_concurrency=2,
    )

    print(f"\nExperiment results: {experiment_results}")
    print(f"Summary: {experiment_results.summary}")


if __name__ == "__main__":
    main()
