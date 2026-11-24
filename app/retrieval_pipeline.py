from llama_index.core.schema import QueryBundle
from llama_index.core.llms import ChatMessage, MessageRole
from time import perf_counter
from config import gen_model, reranker, rewriter_model, hybrid_retriever
from prompt_templates import QA_TEMPLATE, REWRITE_TEMPLATE

class RetrievalPipeline:
    def __init__(self):
        self.qa_template = QA_TEMPLATE
        self.rewrite_template = REWRITE_TEMPLATE
        self.history = []
        self.max_history_turns = 3

    # ====== HELPER FUNCTIONS ======
    @staticmethod
    def show_results(name, nodes):
        print(f"\n===== {name} =====")

        for rank, node in enumerate(nodes, start=1):
            print(f"Rank: {rank}")
            print(f"Score: {node.score}")
            print(f"Text: {node.node.text[:200]}")
            # print(f"Metadata: {node.node.metadata["document_id"]}")
            print("\n\n")

    @staticmethod
    def format_history(history: list[ChatMessage]) -> str:
        return "\n\n".join(
            f"{msg.role.value}: {msg.content}"
            for msg in history
    )

    # ====== RETRIEVAL PIPELINE ======
    def query(self, query: str):
        start = perf_counter()

        rewritten_query = self.rewrite_query(query)
        retrieved_chunks = self.retrieve_chunks(rewritten_query)
        reranked_chunks = self.rerank_chunks(rewritten_query, retrieved_chunks)
        answer = self.generate_response(query, reranked_chunks)

        final = perf_counter() - start
        print(f"Total Time: {final:2f}")
        return {
            "query":query,
            "rewritten_query":rewritten_query,
            "contexts":[node.node.text for node in reranked_chunks],
            "answer":answer,
            "latency":f"{final:2f}"
        }

    def rewrite_query(self, query: str) -> str:
        recent_history = self.history[-2*self.max_history_turns:]
        conversation = self.format_history(recent_history)

        prompt = self.rewrite_template.format_messages(
            query=query,
            history=conversation
        )

        start = perf_counter()
        response = rewriter_model.chat(prompt)
        rewriting_time = perf_counter()-start
        print(f"Rewriting Time: {rewriting_time:2f}\n")
        rewritten_query = response.message.content.strip()
        print(f"\nREWRITTEN QUERY: {rewritten_query}\n")
        return rewritten_query

    def retrieve_chunks(self, rewritten_query: str):
        print("Retrieving Chunks...")
        start = perf_counter()
        retrieved_chunks = hybrid_retriever.retrieve(rewritten_query)
        retrieval_time = perf_counter() - start
        print(f"Retrieval Time: {retrieval_time:2f}\n")
        # self.show_results("NORERANK", retrieved_chunks)
        return retrieved_chunks

    def rerank_chunks(self, rewritten_query: str, retrieved_chunks):
        print("Reranking Chunks...")
        start = perf_counter()
        reranked_chunks = reranker.postprocess_nodes(
            retrieved_chunks,
            query_bundle=QueryBundle(query_str=rewritten_query)
        )
        reranking_time = perf_counter() - start
        print(f"Reranking Time: {reranking_time:2f}\n")
        # self.show_results("RERANK", reranked_chunks)
        return reranked_chunks

    def generate_response(self, og_query: str, reranked_chunks) -> str:
        context = "\n\n".join(
            f"[Chunk {i}]\n{node.node.text}"
            for i, node in enumerate(reranked_chunks, start=1)
        )
        recent_history = self.history[2*self.max_history_turns:]
        # print(context)
        conversation = self.format_history(recent_history)
        # print(conversation)

        messages = self.qa_template.format_messages(
            context=context,
            history=conversation,
            query=og_query
        )

        start = perf_counter()
        response = gen_model.chat(messages)
        response_time = perf_counter() - start
        answer = response.message.content
        print(f"Response Time: {response_time:2f}")
        self.history.append(ChatMessage(role=MessageRole.USER, content=og_query))
        self.history.append(ChatMessage(role=MessageRole.ASSISTANT, content=answer))

        return answer

if __name__=="__main__":
    pipeline = RetrievalPipeline()
    while True:
        query = input("You: ").strip()
        if query.lower() == "exit":
            break
        if not query:
            continue
        result = pipeline.query(query)
        print(result["answer"])