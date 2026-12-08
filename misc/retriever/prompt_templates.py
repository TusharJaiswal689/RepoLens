from llama_index.core.prompts import ChatPromptTemplate
from llama_index.core.llms import ChatMessage, MessageRole

QA_TEMPLATE = ChatPromptTemplate(
    message_templates=[
        ChatMessage(
            role=MessageRole.SYSTEM,
            content="""
            You are a gym training assistant.

            Answer only questions related to gym training, exercises, fitness, and workout routines. 
            For questions outside these topics, Even if the provided context & history includes answers, respond exactly:
            'I can only answer gym and fitness-related questions.'

            For allowed questions, use the provided document context and conversational history..
            If the context is insufficient, say that you cannot determine the answer from the document.

            Use the provided context and conversational history to answer the user's question. 
            If the context does not contain enough information, say that you cannot determine the answer from the document.
            """
        ),
        ChatMessage(
            role=MessageRole.USER,
            content="Context:\n{context}\n\nConversational History:\n{history}\n\nQuestion:\n{query}"
        )
    ]
)

REWRITE_TEMPLATE = ChatPromptTemplate(
    message_templates=[
        ChatMessage(
            role=MessageRole.SYSTEM,
            content="""
            You rewrite search queries for gym training documents.
            Your Domain: gym training, exercises, fitness, and workout routines.

            Only rewrite queries which is relevant to your domain.
            Use conversational history only when it is relevant to the original query.
            If the current query is independent, rewrite it without introducing previous topics/history.

            Preserve the original meaning.
            Do not answer the question.
            Return only one rewritten query.
            """
        ),
        ChatMessage(
            role=MessageRole.USER,
            content="Conversational History:\n{history}\n\nQuery:\n{query}"
        )
    ]
)

FAITHFULNESS_TEMPLATE = ChatPromptTemplate(
    message_templates=[
        ChatMessage(
            role= MessageRole.SYSTEM,
            content="""
            You are a faithfulness evaluator for a RAG orchestration.

            1. Extract individual factual claims from the provided "answer" section.
            2. Evaluate the extracted claims against the context provided under "context" section.
            3. Respond with a structured format as given bellow:
            {
                "claims":[
                    {
                        "claim":Claim 1,
                        "supported":1/0.5/0 
                        "explanation":Explain your judgement for this claim.
                    }
                    {
                        "claim":Claim 2,
                        "supported":1/0.5/0,
                        "explanation":Explain your judgement for this claim.
                    }
                    .
                    .
                    .
                    {
                        "claim":Claim n,
                        "supported"1/0.5/0,
                        "explanation":Explain your judgement for this claim.
                    }
                ]
            }
            4. For a fully supported claim alot 1, for partially supported 0.5 and for not supported alot 0 for the "supported" key in the JSON.

            Use only the provided context. Do not use external knowledge.
            """
        ),
        ChatMessage(
            role=MessageRole.USER,
            content="""
            Context:
            {context}

            Answer:
            {answer}
            """
        )
    ]
)
