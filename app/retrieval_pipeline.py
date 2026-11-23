from llama_index.core.schema import QueryBundle
from llama_index.core.llms import ChatMessage
from time import perf_counter
from config import gen_model, reranker, rewriter_model, hybrid_retriever

class RetrievalPipeline:
    def __init__(self, query:str):
        start = perf_counter()
        rewritten_query = self.rewrite_query(query)
        retrieved_chunks = self.retrieve_chunks(rewritten_query)
        reranked_chunks = self.rerank_chunks(rewritten_query, retrieved_chunks)
        self.generate_response(query, reranked_chunks)
        final = perf_counter() - start
        print(f"Total Time: {final:3f}")

    # ====== COMPARE SCORE ======
    @staticmethod
    def show_results(name, retriever, query):
        print(f"\n===== {name} =====")

        results = retriever.retrieve(query)

        for rank, result in enumerate(results, start=1):
            print(f"Rank: {rank}")
            print(f"Score: {result.score}")
            print(f"Text: {result.node.text[:200]}")
            # print(f"Metadata: {result.node.metadata["document_id"]}")
            print()

    # ====== RETRIEVAL PIPELINE ======
    def rewrite_query(self, query: str) -> str:
        print("Rewriting Query...")
        prompt = f"""
        You rewrite search queries for gym training documents.

        Rewrite the following query to improve document retrieval.
        Preserve the original meaning.
        Do not answer the question.
        Return only one rewritten query.

        Query: {query}
        Rewritten query:
        """
        start = perf_counter()
        response = rewriter_model.complete(prompt)
        rewriting_time = perf_counter()-start
        print(f"Rewriting Time: {rewriting_time:3f}\n")
        return response.text.strip()

    def retrieve_chunks(self, rewritten_query: str):
        print("Retrieving Chunks...")
        start = perf_counter()
        retrieved_chunks = hybrid_retriever.retrieve(rewritten_query)
        retrieval_time = perf_counter() - start
        print(f"Retrieval Time: {retrieval_time:3f}\n")
        return retrieved_chunks

    def rerank_chunks(self, rewritten_query: str, retrieved_chunks):
        print("Reranking Chunks...")
        start = perf_counter()
        reranked_chunks = reranker.postprocess_nodes(
            retrieved_chunks,
            query_bundle=QueryBundle(query_str=rewritten_query)
        )
        reranking_time = perf_counter() - start
        print(f"Reranking Time: {reranking_time:3f}\n")
        return reranked_chunks

    def generate_response(self, query: str, reranked_chunks) -> str:
        context = "\n\n".join(
            f"[Chunk {i}]\n{node.text}"
            for i, node in enumerate(reranked_chunks, start=1)
        )

        prompt = f"""
        "Use the provided context to answer the user's question. "
        "If the context does not contain enough information, "
        "say that you cannot determine the answer from the document."

        Context:
        {context}

        Query:
        {query}

        Answer:
        """
        # messages = [
        #     ChatMessage(
        #         role="system",
        #         content=(
        #             "Use the provided context to answer the user's question. "
        #             "If the context does not contain enough information, "
        #             "say that you cannot determine the answer from the document."
        #         ),
        #     ),
        #     ChatMessage(
        #         role="user",
        #         content=f"Context:\n{context}\n\nQuestion:\n{query} /no_think",
        #     ),
        # ]

        start = perf_counter()
        response = gen_model.complete(prompt)
        response_time = perf_counter() - start
        print(response.text)
        print(f"Response Time: {response_time}")

query = "What exercises should I do on day one?"
RetrievalPipeline(query)