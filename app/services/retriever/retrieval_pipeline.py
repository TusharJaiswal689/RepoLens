import asyncio
import logging
from time import perf_counter
from uuid import UUID
import json

from llama_index.core import get_response_synthesizer
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.memory import Memory
from llama_index.core.schema import QueryBundle
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependency import Dependencies
from app.core.db_config import AsyncSessionLocal
from app.database.ops.conversation import ConversationStore
from app.services.retriever.context_selector import select_recent_messages
from app.services.retriever.prompt_templates import (
    QA_TEMPLATE,
    REWRITE_TEMPLATE
)
from misc.evaluation.retrieval_diagnostics import RetrievalDiagnostics

logger = logging.getLogger("app.retrieval")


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
        self.synthesizer = get_response_synthesizer(
            llm=self.gen_model,
            response_mode="compact",
            text_qa_template=QA_TEMPLATE,
            # refine_template=REFINE_TEMPLATE,
        )

    @staticmethod
    def format_history(history: list[ChatMessage]) -> str:
        return "\n\n".join(f"{msg.role.value}: {msg.content}" for msg in history)

    async def run(self, user_id: UUID, query: str) -> dict:
        # 1. Build user-isolated retriever
        filters = Dependencies.get_user_filters(user_id)
        index = Dependencies.get_index(self.vector_store, self.embed_model)
        self.semantic_retriever = Dependencies.get_semantic_retriever(index, filters)

        # 2. Load user's conversation history from async DB session
        persisted_messages = await ConversationStore.get_messages(self.db, user_id)
        role_map = {
            "user": MessageRole.USER,
            "assistant": MessageRole.ASSISTANT,
        }
        chat_history = [
            ChatMessage(role=role_map[msg["role"]], content=msg["content"])
            for msg in persisted_messages
        ]
        chat_history = select_recent_messages(chat_history, 1000)

        self.memory = Memory.from_defaults(
            chat_history=chat_history,
            token_limit=1000,
        )
        self.diagnostics.report_memory_loaded(len(chat_history))

        # 3. Execute query and return result
        return await self.query(user_id=user_id, query=query)

    async def query(self, user_id: UUID, query: str):
        query = query.strip()
        if not query:
            raise ValueError("Query cannot be empty.")

        start = perf_counter()

        rewritten_query = await self.rewrite_query(query)
        retrieved_chunks = await self.retrieve_chunks(rewritten_query)
        reranked_chunks = await self.rerank_chunks(rewritten_query, retrieved_chunks)

        # Return the async generator instead of awaiting it
        stream = self.generate_response(user_id, query, reranked_chunks)
        return stream

    async def rewrite_query(self, query: str) -> str:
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
        return rewritten_query

    async def retrieve_chunks(self, rewritten_query: str):
        start = perf_counter()
        retrieved_chunks = await self.semantic_retriever.aretrieve(rewritten_query)
        retrieval_time = perf_counter() - start

        self.diagnostics.report_retrieval(
            nodes=retrieved_chunks,
            duration=retrieval_time,
        )
        return retrieved_chunks

    async def rerank_chunks(self, rewritten_query: str, retrieved_chunks):
        if not retrieved_chunks:
            return []

        start = perf_counter()
        # SentenceTransformerRerank is CPU-bound sync; offload to threadpool so event loop stays responsive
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
        return reranked_chunks

    async def generate_response(
        self, user_id: UUID, og_query: str, reranked_chunks
    ):
        conversation = self.format_history(self.memory.get())
        start = perf_counter()

        if not reranked_chunks:
            answer = "I cannot determine the answer from the document."
            yield f"data: {json.dumps({'token': answer})}\n\n"
            yield "data: [DONE]\n\n"

            self.diagnostics.report_synthesis(perf_counter() - start)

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

        # Build the prompt manually
        context = "\n\n".join(node.node.text for node in reranked_chunks)
        messages = QA_TEMPLATE.format_messages(
            context_str=context,
            history=conversation or "None",
            query_str=og_query,
        )

        # Stream tokens directly from the LLM
        chunks: list[str] = []
        stream = await self.gen_model.astream_chat(messages)
        async for token in stream:
            delta = token.delta
            if delta:
                chunks.append(delta)
                yield f"data: {json.dumps({'token': delta})}\n\n"

        yield "data: [DONE]\n\n"

        self.diagnostics.report_synthesis(perf_counter() - start)
        full_answer = "".join(chunks)

        # Open a fresh DB session because FastAPI already closed `self.db`
        # when StreamingResponse was returned by the router.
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

