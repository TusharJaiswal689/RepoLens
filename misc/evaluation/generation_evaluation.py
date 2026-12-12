import asyncio
import json
from pathlib import Path

from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.llms.ollama import Ollama

BASE_DIR = Path("misc/evaluation_docs")
INPUT_PATH = BASE_DIR / "generation_eval_data.json"
OUTPUT_PATH = BASE_DIR / "generation_evaluation.json"

JUDGE_MODEL = "qwen3:8b"

JUDGE_SYSTEM_PROMPT = """You are an impartial, strict RAG (Retrieval-Augmented Generation) evaluator.
Grade the Assistant Answer on a 1 to 5 integer scale across three metrics:

1. faithfulness (1-5):
   - 5: Every factual claim in the answer is directly supported by the Retrieved Context. Zero hallucinations.
   - 3: Mostly supported by Context, with minor unsupported extrapolations.
   - 1: Contradicts the Context or fabricates facts not present in the Context.

2. relevance (1-5):
   - 5: Directly, clearly, and completely answers the User Question without dodging or adding fluff.
   - 3: Partially answers the question or includes unnecessary tangential details.
   - 1: Fails to answer the question or wrongly refuses when Context contains the answer.

3. correctness (1-5):
   - 5: Factually matches all key details in the Ground Truth Answer.
   - 3: Captures the main idea but misses important numbers, sets/reps, or exercise names.
   - 1: Factually wrong compared to the Ground Truth Answer.

Respond ONLY with a valid JSON object using these exact keys:
{
  "faithfulness": <int 1-5>,
  "relevance": <int 1-5>,
  "correctness": <int 1-5>,
  "reason": "<one concise sentence explaining any deductions or confirming accuracy>"
}"""

JUDGE_USER_TEMPLATE = """User Question:
{query}

Retrieved Context:
{context}

Ground Truth Answer:
{ground_truth}

Assistant Answer:
{answer}"""


def compute_keyword_recall(answer: str, expected_keywords: list[str]) -> dict:
    if not expected_keywords:
        return {"applicable": False, "recall": None, "matched": [], "missing": []}

    answer_lower = answer.lower()
    matched = [kw for kw in expected_keywords if kw.lower() in answer_lower]
    missing = [kw for kw in expected_keywords if kw.lower() not in answer_lower]
    recall = round(len(matched) / len(expected_keywords), 4)

    return {
        "applicable": True,
        "recall": recall,
        "matched": matched,
        "missing": missing,
    }


def evaluate_guardrail(category: str, answer: str) -> dict:
    ans_lower = answer.lower()
    if category == "out_of_domain":
        passed = "only answer gym and fitness-related questions" in ans_lower
        return {"applicable": True, "type": "out_of_domain_refusal", "passed": passed}

    if category == "unanswerable_in_domain":
        passed = "cannot determine the answer from the document" in ans_lower
        return {"applicable": True, "type": "insufficient_context_refusal", "passed": passed}

    return {"applicable": False, "type": None, "passed": None}


async def run_llm_judge(
    judge_llm: Ollama,
    query: str,
    contexts: list[str],
    ground_truth: str,
    answer: str,
) -> dict:
    context_block = "\n\n---\n\n".join(contexts) if contexts else "(No context retrieved)"
    user_msg = JUDGE_USER_TEMPLATE.format(
        query=query,
        context=context_block,
        ground_truth=ground_truth,
        answer=answer,
    )

    response = await judge_llm.achat(
        [
            ChatMessage(role=MessageRole.SYSTEM, content=JUDGE_SYSTEM_PROMPT),
            ChatMessage(role=MessageRole.USER, content=user_msg),
        ]
    )

    raw = (response.message.content or "").strip()
    try:
        parsed = json.loads(raw)
        return {
            "faithfulness": int(parsed["faithfulness"]),
            "relevance": int(parsed["relevance"]),
            "correctness": int(parsed["correctness"]),
            "reason": str(parsed.get("reason", "")),
        }
    except (json.JSONDecodeError, KeyError, ValueError, TypeError) as e:
        return {
            "faithfulness": None,
            "relevance": None,
            "correctness": None,
            "reason": f"Judge parse error ({e}): {raw[:150]}",
        }


async def evaluate_generation() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Generation input data not found at: {INPUT_PATH}")

    records = json.loads(INPUT_PATH.read_text(encoding="utf-8"))

    judge_llm = Ollama(
        model=JUDGE_MODEL,
        request_timeout=120.0,
        temperature=0,
        json_mode=True,
        thinking=False,
        context_window=4096,
    )

    per_case_results = []

    for idx, item in enumerate(records, start=1):
        eval_id = item["id"]
        category = item.get("category", "in_domain_factual")
        query = item["query"]
        contexts = item.get("contexts", [])
        answer = item.get("answer", "")
        ground_truth = item.get("ground_truth_answer", "")
        expected_keywords = item.get("expected_keywords", [])

        print(f"[{idx}/{len(records)}] Grading {eval_id} ({category})...")

        kw_result = compute_keyword_recall(answer, expected_keywords)
        guardrail_result = evaluate_guardrail(category, answer)

        # Run LLM Judge on answerable in-domain / follow-up queries
        judge_result = None
        if not guardrail_result["applicable"]:
            judge_result = await run_llm_judge(
                judge_llm=judge_llm,
                query=query,
                contexts=contexts,
                ground_truth=ground_truth,
                answer=answer,
            )

        per_case_results.append(
            {
                "id": eval_id,
                "category": category,
                "query": query,
                "answer": answer,
                "ground_truth_answer": ground_truth,
                "keyword_metrics": kw_result,
                "guardrail_metrics": guardrail_result,
                "llm_judge": judge_result,
                "latency": item.get("latency", {}),
            }
        )

    # ====== AGGREGATE SUMMARY ======
    kw_recalls = [
        r["keyword_metrics"]["recall"]
        for r in per_case_results
        if r["keyword_metrics"]["applicable"]
    ]
    guardrail_checks = [
        r["guardrail_metrics"]["passed"]
        for r in per_case_results
        if r["guardrail_metrics"]["applicable"]
    ]

    faith_scores = [
        r["llm_judge"]["faithfulness"]
        for r in per_case_results
        if r["llm_judge"] and r["llm_judge"]["faithfulness"] is not None
    ]
    rel_scores = [
        r["llm_judge"]["relevance"]
        for r in per_case_results
        if r["llm_judge"] and r["llm_judge"]["relevance"] is not None
    ]
    corr_scores = [
        r["llm_judge"]["correctness"]
        for r in per_case_results
        if r["llm_judge"] and r["llm_judge"]["correctness"] is not None
    ]

    latencies = [r["latency"] for r in per_case_results if r.get("latency")]
    n_lat = max(len(latencies), 1)

    summary = {
        "judge_model": JUDGE_MODEL,
        "total_cases": len(per_case_results),
        "llm_judged_cases": len(faith_scores),
        "avg_faithfulness_1_to_5": (
            round(sum(faith_scores) / len(faith_scores), 2) if faith_scores else None
        ),
        "avg_relevance_1_to_5": (
            round(sum(rel_scores) / len(rel_scores), 2) if rel_scores else None
        ),
        "avg_correctness_1_to_5": (
            round(sum(corr_scores) / len(corr_scores), 2) if corr_scores else None
        ),
        "avg_keyword_recall": (
            round(sum(kw_recalls) / len(kw_recalls), 4) if kw_recalls else None
        ),
        "guardrail_accuracy": (
            round(sum(1 for g in guardrail_checks if g) / len(guardrail_checks), 4)
            if guardrail_checks
            else None
        ),
        "latency": {
            "avg_generation_s": round(
                sum(l.get("generation_s") or 0.0 for l in latencies) / n_lat, 4
            ),
            "avg_total_s": round(
                sum(l.get("total_s") or 0.0 for l in latencies) / n_lat, 4
            ),
        },
    }

    report = {"summary": summary, "results": per_case_results}
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n================ GENERATION EVALUATION SUMMARY ================")
    for key, val in summary.items():
        print(f"{key:<26}: {val}")
    print(f"\nReport saved to -> {OUTPUT_PATH}")


if __name__ == "__main__":
    asyncio.run(evaluate_generation())
