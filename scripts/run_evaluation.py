"""Run RAGAS evaluation against the current index and save a report.

Usage:
    python scripts/run_evaluation.py [--samples <path>]

Reports hit rate, MRR, precision@k, and per-sample scores.
Output saved to data/telemetry/evaluation_report.json
"""

import json
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embeddings import EmbeddingModel
from src.retrieval.hybrid import HybridRetriever
from src.evaluation import RAGASEvaluator, EvaluationSample


def main():
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation")
    parser.add_argument("--samples", default="data/evaluation/samples.json", help="Path to evaluation samples JSON")
    args = parser.parse_args()

    samples_path = Path(args.samples)
    if not samples_path.exists():
        print(f"Samples file not found: {samples_path}")
        sys.exit(1)

    with open(samples_path) as f:
        raw = json.load(f)

    samples = [EvaluationSample(**s) for s in raw]
    print(f"Loaded {len(samples)} evaluation samples")

    # Single retriever shared across evaluator + direct metrics
    emb = EmbeddingModel.get_instance()
    retriever = HybridRetriever(embedding_model=emb)
    retriever.load()

    # Standard evaluator report (precision@10 + citation correctness)
    evaluator = RAGASEvaluator(retriever=retriever)
    report = evaluator.evaluate(samples, top_k=10)
    report_path = evaluator.save_report(report)
    print(f"\nReport saved to: {report_path}")

    # Better retrieval metrics: hit rate, MRR
    hits = 0
    mrr_sum = 0.0
    top3_hits = 0

    for s in samples:
        result = retriever.retrieve(s.query, top_k=10)
        retrieved_ids = [r.chunk_id for r in result.results]
        expected = s.relevant_doc_ids

        found_any = False
        first_rank = None
        for rank, cid in enumerate(retrieved_ids, 1):
            if cid in expected:
                found_any = True
                first_rank = rank
                break

        if found_any:
            hits += 1
            mrr_sum += 1.0 / first_rank
            if first_rank <= 3:
                top3_hits += 1

    n = len(samples)
    print(f"\n=== Retrieval Quality Metrics ===")
    print(f"  Hit@10 rate:          {hits}/{n} = {hits/n:.2%}")
    print(f"  Hit@3 rate:           {top3_hits}/{n} = {top3_hits/n:.2%}")
    print(f"  MRR (Mean Reciprocal Rank): {mrr_sum/n:.4f}")

    print(f"\n=== Per-Sample Scores (precision@10) ===")
    for s in report.per_sample_scores:
        q = s["query"][:55].ljust(55)
        print(f"  {q}  prec@10={s['retrieval_precision']:.2f}")


if __name__ == "__main__":
    main()
