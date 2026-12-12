import asyncio
import json
import logging
from pathlib import Path
from uuid import UUID

from sqlalchemy import delete

from app.core.db_config import AsyncSessionLocal, engine
from app.core.dependency import Dependencies
from app.database.models.models import Conversation
from app.services.retriever.retrieval_pipeline import RetrievalPipeline
from misc.evaluation.retrieval_diagnostics import setup_retrieval_logger
from app.core.db_config import db_dependency

# ====== PATHS & CONFIG ======
TEST_USER_ID = UUID("589e650a-73ac-4475-9329-66603cce9d57")

BASE_DIR = Path("misc/evaluation_docs")
DATASET_PATH = BASE_DIR / "evaluation_dataset.json"
RETRIEVAL_OUT_PATH = BASE_DIR / "retrieval_eval_data.json"
GENERATION_OUT_PATH = BASE_DIR / "generation_eval_data.json"


async def collect_evaluation_data() -> None:
    setup_retrieval_logger(level=logging.WARNING)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Evaluation dataset not found at: {DATASET_PATH}")

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    # Initialize shared models and vector store once
    embed_model = Dependencies.get_embed_model()
    gen_model = Dependencies.get_gen_model()
    rewriter_model = Dependencies.get_rewriter_model()
    reranker = Dependencies.get_reranker()
    vector_store = Dependencies.get_vector_store()

    retrieval_records: list[dict] = []
    generation_records: list[dict] = []

    async with AsyncSessionLocal() as test_db:
        pipeline = RetrievalPipeline(
            db=test_db,
            embed_model=embed_model,
            gen_model=gen_model,
            rewriter_model=rewriter_model,
            reranker=reranker,
            vector_store=vector_store,
        )

        for idx, item in enumerate(dataset, start=1):
            eval_id = item.get("id", f"eval_{idx:03d}")
            category = item.get("category", "in_domain_factual")
            query = item["query"]
            chat_history = item.get("chat_history", [])

            print(f"[{idx}/{len(dataset)}] Running {eval_id}: {query}")

            # Isolate each test case by clearing prior test turns
            await test_db.execute(
                delete(Conversation).where(Conversation.user_id == TEST_USER_ID)
            )
            await test_db.commit()

            output = await pipeline.evaluate_run(
                user_id=TEST_USER_ID,
                query=query,
                chat_history=chat_history,
            )

            latency = output.get("latency", {})

            # 1. Retrieval-oriented slice
            retrieval_records.append(
                {
                    "id": eval_id,
                    "category": category,
                    "query": output["query"],
                    "rewritten_query": output["rewritten_query"],
                    "query_keywords": output["query_keywords"],
                    "expected_source": item.get("expected_source"),
                    "expected_pages": item.get("expected_pages", []),
                    "retrieved_chunks": output["retrieved_chunks"],
                    "reranked_chunks": output["reranked_chunks"],
                    "sources": output["sources"],
                    "latency": {
                        "rewrite_s": latency.get("rewrite_s"),
                        "retrieval_s": latency.get("retrieval_s"),
                        "rerank_s": latency.get("rerank_s"),
                    },
                }
            )

            # 2. Generation-oriented slice
            generation_records.append(
                {
                    "id": eval_id,
                    "category": category,
                    "chat_history": chat_history,
                    "query": output["query"],
                    "contexts": [chunk["text"] for chunk in output["reranked_chunks"]],
                    "answer": output["answer"],
                    "ground_truth_answer": item.get("ground_truth_answer", ""),
                    "expected_keywords": item.get("expected_keywords", []),
                    "latency": {
                        "generation_s": latency.get("generation_s"),
                        "total_s": latency.get("total_s"),
                    },
                }
            )

    await engine.dispose()

    BASE_DIR.mkdir(parents=True, exist_ok=True)
    RETRIEVAL_OUT_PATH.write_text(
        json.dumps(retrieval_records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    GENERATION_OUT_PATH.write_text(
        json.dumps(generation_records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\nSaved retrieval data  -> {RETRIEVAL_OUT_PATH}")
    print(f"Saved generation data -> {GENERATION_OUT_PATH}")


if __name__ == "__main__":
    asyncio.run(collect_evaluation_data())
