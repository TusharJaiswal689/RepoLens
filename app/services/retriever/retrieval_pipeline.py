import asyncio
import json
import logging
import re
from time import perf_counter
from uuid import UUID

from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.memory import Memory
from llama_index.core.schema import NodeWithScore, QueryBundle
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db_config import AsyncSessionLocal
from app.core.dependency import Dependencies
from app.database.ops.conversation import ConversationStore
from app.services.retriever.context_selector import select_recent_messages
from app.services.retriever.prompt_templates import (
    QA_TEMPLATE,
    REWRITE_TEMPLATE,
)
from misc.evaluation.retrieval_diagnostics import RetrievalDiagnostics

logger = logging.getLogger("app.retrieval")

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "at", "to",
    "for", "of", "with", "and", "or", "what", "which", "who", "whom", "how",
    "do", "does", "did", "can", "should", "would", "could", "i", "me", "my",
}

class RetrievalPipeline:
    def __init__(
        self,
        db: AsyncSession,
        embed_model,
        gen_model,
        rewriter_model,
        reranker,
        vector_store,
        diagnostics: RetrievalDiagnostics | None = None,
    ):
        self.db = db
        self.embed_model = embed_model
        self.gen_model = gen_model
        self.rewriter_model = rewriter_model
        self.reranker = reranker
        self.vector_store = vector_store
        self.diagnostics = diagnostics or RetrievalDiagnostics(logger=logger)

    @staticmethod
    def format_history(history: list[ChatMessage]) -> str:
        return "\n\n".join(f"{msg.role.value}: {msg.content}" for msg in history)

    @staticmethod
    def extract_query_keywords(query: str) -> list[str]:
        tokens = re.findall(r"[a-zA-Z0-9]+", query.lower())
        seen = set()
        keywords = []
        for tok in tokens:
            if tok not in _STOPWORDS and tok not in seen:
                seen.add(tok)
                keywords.append(tok)
        return keywords

    @staticmethod
    def format_stream_sources(reranked_chunks: list[NodeWithScore]) -> list[dict]:
        """Deduplicated source citations emitted at the end of the SSE stream."""
        seen = set()
        sources = []
        for item in reranked_chunks:
            meta = item.node.metadata or {}
            source_name = meta.get("source", "Unknown")
            page_num = meta.get("page_number")
            key = (source_name, page_num)
            if key in seen:
                continue
            seen.add(key)
            sources.append(
                {
                    "source": source_name,
                    "page_number": page_num,
                    "score": round(float(item.score), 4) if item.score is not None else None,
                }
            )
        return sources

    @staticmethod
    def serialize_nodes(nodes: list[NodeWithScore]) -> list[dict]:
        """Full node details (text, score, complete metadata) for evaluation."""
        return [
            {
                "node_id": item.node.node_id,
                "score": round(float(item.score), 4) if item.score is not None else None,
                "text": item.node.text,
                "metadata": dict(item.node.metadata or {}),
            }
            for item in nodes
        ]

    async def _setup_retriever_and_memory(
        self,
        user_id: UUID,
        override_history: list[dict] | None = None,
    ) -> None:
        filters = Dependencies.get_user_filters(user_id)
        index = Dependencies.get_index(self.vector_store, self.embed_model)
        self.hybrid_retriever = Dependencies.get_hybrid_retriever(index, filters)

        persisted_messages = (
            override_history
            if override_history is not None
            else await ConversationStore.get_messages(self.db, user_id)
        )
        role_map = {
            "user": MessageRole.USER,
            "assistant": MessageRole.ASSISTANT,
        }
        chat_history = [
            ChatMessage(role=role_map[msg["role"]], content=msg["content"])
            for msg in persisted_messages
            if msg.get("role") in role_map
        ]
        chat_history = select_recent_messages(chat_history, 1000)

        self.memory = Memory.from_defaults(
            chat_history=chat_history,
            token_limit=1000,
        )
        self.diagnostics.report_memory_loaded(len(chat_history))

    # ====== PRODUCTION STREAMING PIPELINE (POST /chat) ======
    async def run(self, user_id: UUID, query: str):
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Query cannot be empty.")

        total_start = perf_counter()
        await self._setup_retriever_and_memory(user_id)

        rewritten_query, _ = await self.rewrite_query(clean_query)
        retrieved_chunks, _ = await self.retrieve_chunks(rewritten_query)
        reranked_chunks, _ = await self.rerank_chunks(rewritten_query, retrieved_chunks)

        return self.generate_response(
            user_id=user_id,
            og_query=clean_query,
            reranked_chunks=reranked_chunks,
            total_start=total_start,
        )

    # ====== OFFLINE EVALUATION PIPELINE (Single JSON Response) ======
    async def evaluate_run(
        self,
        user_id: UUID,
        query: str,
        chat_history: list[dict] | None = None,
    ) -> dict:
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Query cannot be empty.")

        total_start = perf_counter()
        await self._setup_retriever_and_memory(user_id, override_history=chat_history)

        rewritten_query, rewrite_s = await self.rewrite_query(clean_query)
        retrieved_chunks, retrieval_s = await self.retrieve_chunks(rewritten_query)
        reranked_chunks, rerank_s = await self.rerank_chunks(
            rewritten_query, retrieved_chunks
        )

        gen_start = perf_counter()
        if not reranked_chunks:
            answer = "I cannot determine the answer from the document."
        else:
            conversation = self.format_history(self.memory.get())
            context = "\n\n".join(node.node.text for node in reranked_chunks)
            messages = QA_TEMPLATE.format_messages(
                context_str=context,
                history=conversation or "None",
                query_str=clean_query,
            )
            llm_response = await self.gen_model.achat(messages)
            answer = (llm_response.message.content or "").strip()

        generation_s = perf_counter() - gen_start
        total_s = perf_counter() - total_start
        self.diagnostics.report_synthesis(generation_s)
        self.diagnostics.report_query_summary(total_s)

        await ConversationStore.save_turn(
            db=self.db,
            user_id=user_id,
            user_message=clean_query,
            assistant_message=answer,
        )

        return {
            "query": clean_query,
            "rewritten_query": rewritten_query,
            "query_keywords": self.extract_query_keywords(rewritten_query),
            "answer": answer,
            "retrieved_chunks": self.serialize_nodes(retrieved_chunks),
            "reranked_chunks": self.serialize_nodes(reranked_chunks),
            "sources": [dict(item.node.metadata or {}) for item in reranked_chunks],
            "latency": {
                "rewrite_s": round(rewrite_s, 4),
                "retrieval_s": round(retrieval_s, 4),
                "rerank_s": round(rerank_s, 4),
                "generation_s": round(generation_s, 4),
                "total_s": round(total_s, 4),
            },
        }

    # ====== PIPELINE STAGES ======
    async def rewrite_query(self, query: str) -> tuple[str, float]:
        recent_history = self.memory.get()
        conversation = self.format_history(recent_history)
        prompt = REWRITE_TEMPLATE.format_messages(query=query, history=conversation)

        start = perf_counter()
        response = await self.rewriter_model.achat(prompt)
        rewriting_time = perf_counter() - start

        rewritten_query = (response.message.content or "").strip()
        fell_back = not bool(rewritten_query)
        if fell_back:
            rewritten_query = query

        self.diagnostics.report_rewrite(
            original_query=query,
            rewritten_query=rewritten_query,
            duration=rewriting_time,
            fell_back=fell_back,
        )
        return rewritten_query, rewriting_time

    async def retrieve_chunks(
        self, rewritten_query: str
    ) -> tuple[list[NodeWithScore], float]:
        start = perf_counter()
        retrieved_chunks = await self.hybrid_retriever.aretrieve(rewritten_query)
        retrieval_time = perf_counter() - start

        self.diagnostics.report_retrieval(
            nodes=retrieved_chunks,
            duration=retrieval_time,
        )
        return retrieved_chunks, retrieval_time

    async def rerank_chunks(
        self, rewritten_query: str, retrieved_chunks: list[NodeWithScore]
    ) -> tuple[list[NodeWithScore], float]:
        if not retrieved_chunks:
            return [], 0.0

        start = perf_counter()
        reranked_chunks = await asyncio.to_thread(
            self.reranker.postprocess_nodes,
            retrieved_chunks,
            query_bundle=QueryBundle(query_str=rewritten_query),
        )
        reranking_time = perf_counter() - start

        self.diagnostics.report_rerank(
            nodes=reranked_chunks,
            duration=reranking_time,
        )
        return reranked_chunks, reranking_time

    async def generate_response(
        self,
        user_id: UUID,
        og_query: str,
        reranked_chunks: list[NodeWithScore],
        total_start: float | None = None,
    ):
        conversation = self.format_history(self.memory.get())
        gen_start = perf_counter()
        sources_payload = self.format_stream_sources(reranked_chunks)

        if not reranked_chunks:
            answer = "I cannot determine the answer from the document."
            yield f"data: {json.dumps({'token': answer})}\n\n"
            yield f"data: {json.dumps({'sources': []})}\n\n"
            yield "data: [DONE]\n\n"

            gen_s = perf_counter() - gen_start
            self.diagnostics.report_synthesis(gen_s)
            if total_start is not None:
                self.diagnostics.report_query_summary(perf_counter() - total_start)

            async with AsyncSessionLocal() as db:
                await ConversationStore.save_turn(
                    db=db,
                    user_id=user_id,
                    user_message=og_query,
                    assistant_message=answer,
                )

            self.memory.put(ChatMessage(role=MessageRole.USER, content=og_query))
            self.memory.put(ChatMessage(role=MessageRole.ASSISTANT, content=answer))
            return

        context = "\n\n".join(node.node.text for node in reranked_chunks)
        messages = QA_TEMPLATE.format_messages(
            context_str=context,
            history=conversation or "None",
            query_str=og_query,
        )

        chunks: list[str] = []
        stream = await self.gen_model.astream_chat(messages)
        async for token in stream:
            delta = token.delta
            if delta:
                chunks.append(delta)
                yield f"data: {json.dumps({'token': delta})}\n\n"

        # Emit deduplicated source citations right before [DONE]
        yield f"data: {json.dumps({'sources': sources_payload})}\n\n"
        yield "data: [DONE]\n\n"

        gen_s = perf_counter() - gen_start
        self.diagnostics.report_synthesis(gen_s)
        if total_start is not None:
            self.diagnostics.report_query_summary(perf_counter() - total_start)

        full_answer = "".join(chunks)
        if full_answer.strip():
            async with AsyncSessionLocal() as db:
                await ConversationStore.save_turn(
                    db=db,
                    user_id=user_id,
                    user_message=og_query,
                    assistant_message=full_answer,
                )

        self.memory.put(ChatMessage(role=MessageRole.USER, content=og_query))
        self.memory.put(ChatMessage(role=MessageRole.ASSISTANT, content=full_answer))
