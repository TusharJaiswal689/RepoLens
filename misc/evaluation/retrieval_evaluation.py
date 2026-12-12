import json
from pathlib import Path

BASE_DIR = Path("misc/evaluation_docs")
INPUT_PATH = BASE_DIR / "retrieval_eval_data.json"
OUTPUT_PATH = BASE_DIR / "retrieval_evaluation.json"


def score_chunk_list(
    chunks: list[dict],
    expected_source: str | None,
    expected_pages: list[int],
) -> dict:
    """Computes Hit Rate, Page Recall, Precision, and Reciprocal Rank for a ranked chunk list."""
    if not expected_source:
        return {
            "applicable": False,
            "k": len(chunks),
            "hit": None,
            "page_recall": None,
            "precision": None,
            "reciprocal_rank": None,
            "retrieved_pages": [
                c.get("metadata", {}).get("page_number") for c in chunks
            ],
        }

    k = len(chunks)
    if k == 0:
        return {
            "applicable": True,
            "k": 0,
            "hit": 0,
            "page_recall": 0.0,
            "precision": 0.0,
            "reciprocal_rank": 0.0,
            "retrieved_pages": [],
        }

    expected_page_set = set(expected_pages or [])
    relevant_count = 0
    matched_pages = set()
    first_relevant_rank = None

    for rank, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata", {})
        page = meta.get("page_number")
        src_match = meta.get("source") == expected_source
        page_match = (not expected_page_set) or (page in expected_page_set)

        if src_match and page_match:
            relevant_count += 1
            if page is not None:
                matched_pages.add(page)
            if first_relevant_rank is None:
                first_relevant_rank = rank

    hit = 1 if relevant_count > 0 else 0
    precision = round(relevant_count / k, 4)
    rr = round(1.0 / first_relevant_rank, 4) if first_relevant_rank else 0.0

    if expected_page_set:
        page_recall = round(len(matched_pages) / len(expected_page_set), 4)
    else:
        page_recall = float(hit)

    return {
        "applicable": True,
        "k": k,
        "hit": hit,
        "page_recall": page_recall,
        "precision": precision,
        "reciprocal_rank": rr,
        "retrieved_pages": [c.get("metadata", {}).get("page_number") for c in chunks],
    }


def aggregate_stage(records: list[dict], stage_key: str) -> dict:
    applicable = [
        r[stage_key] for r in records if r[stage_key]["applicable"]
    ]
    n = len(applicable)
    if n == 0:
        return {
            "evaluated_cases": 0,
            "hit_rate": 0.0,
            "avg_page_recall": 0.0,
            "avg_precision": 0.0,
            "mrr": 0.0,
        }

    return {
        "evaluated_cases": n,
        "hit_rate": round(sum(x["hit"] for x in applicable) / n, 4),
        "avg_page_recall": round(sum(x["page_recall"] for x in applicable) / n, 4),
        "avg_precision": round(sum(x["precision"] for x in applicable) / n, 4),
        "mrr": round(sum(x["reciprocal_rank"] for x in applicable) / n, 4),
    }


def evaluate_retrieval() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Retrieval input data not found at: {INPUT_PATH}")

    records = json.loads(INPUT_PATH.read_text(encoding="utf-8"))
    per_case_results = []

    for item in records:
        expected_source = item.get("expected_source")
        expected_pages = item.get("expected_pages", [])

        pre_metrics = score_chunk_list(
            item.get("retrieved_chunks", []), expected_source, expected_pages
        )
        post_metrics = score_chunk_list(
            item.get("reranked_chunks", []), expected_source, expected_pages
        )

        # False-positive retrieval check on negative/out-of-domain queries
        negative_leak_count = None
        if not expected_source:
            negative_leak_count = len(item.get("reranked_chunks", []))

        per_case_results.append(
            {
                "id": item["id"],
                "category": item.get("category"),
                "query": item["query"],
                "rewritten_query": item.get("rewritten_query"),
                "query_keywords": item.get("query_keywords", []),
                "expected_source": expected_source,
                "expected_pages": expected_pages,
                "pre_rerank": pre_metrics,
                "post_rerank": post_metrics,
                "negative_chunks_passed": negative_leak_count,
                "latency": item.get("latency", {}),
            }
        )

    pre_summary = aggregate_stage(per_case_results, "pre_rerank")
    post_summary = aggregate_stage(per_case_results, "post_rerank")

    # Compute reranker lift (positive = reranker improved ranking/precision)
    reranker_lift = {
        "hit_rate_delta": round(
            post_summary["hit_rate"] - pre_summary["hit_rate"], 4
        ),
        "precision_delta": round(
            post_summary["avg_precision"] - pre_summary["avg_precision"], 4
        ),
        "mrr_delta": round(post_summary["mrr"] - pre_summary["mrr"], 4),
    }

    # Latency averages
    latencies = [r["latency"] for r in per_case_results if r.get("latency")]
    n_lat = max(len(latencies), 1)
    avg_latency = {
        "avg_rewrite_s": round(
            sum(l.get("rewrite_s") or 0.0 for l in latencies) / n_lat, 4
        ),
        "avg_retrieval_s": round(
            sum(l.get("retrieval_s") or 0.0 for l in latencies) / n_lat, 4
        ),
        "avg_rerank_s": round(
            sum(l.get("rerank_s") or 0.0 for l in latencies) / n_lat, 4
        ),
    }

    report = {
        "summary": {
            "total_cases": len(per_case_results),
            "pre_rerank": pre_summary,
            "post_rerank": post_summary,
            "reranker_lift": reranker_lift,
            "latency": avg_latency,
        },
        "results": per_case_results,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n================ RETRIEVAL EVALUATION SUMMARY ================")
    print(f"Total Cases        : {report['summary']['total_cases']}")
    print(f"Pre-Rerank  (Top-K): {pre_summary}")
    print(f"Post-Rerank (Top-N): {post_summary}")
    print(f"Reranker Lift      : {reranker_lift}")
    print(f"Avg Latency (s)    : {avg_latency}")
    print(f"\nReport saved to -> {OUTPUT_PATH}")


if __name__ == "__main__":
    evaluate_retrieval()
