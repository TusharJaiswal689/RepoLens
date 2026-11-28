from llama_index.core.prompts import ChatPromptTemplate
from llama_index.core.llms import ChatMessage, MessageRole

QA_TEMPLATE = ChatPromptTemplate(
    message_templates=[
        ChatMessage(
            role=MessageRole.SYSTEM,
            content="""
            You are a gym training assistant.

            Answer only questions related to gym training,
            exercises, fitness, and workout routines.

            For questions outside these topics, respond exactly:
            'I can only answer gym and fitness-related questions.'

            Use the conversational history to understand the question.
            Ground factual answers in the provided document context.

            If the context is insufficient, say that you cannot
            determine the answer from the document.
            """
        ),
        ChatMessage(
            role=MessageRole.USER,
            content="""
            Context:
            {context_str}

            Conversational History:
            {history}

            Question:
            {query_str}
            """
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

REFINE_TEMPLATE = ChatPromptTemplate(
    message_templates=[
        ChatMessage(
            role=MessageRole.SYSTEM,
            content="""
            You are a gym training assistant.

            Answer only questions related to gym training,
            exercises, fitness, and workout routines.

            For questions outside these topics, respond exactly:
            'I can only answer gym and fitness-related questions.'

            Refine the existing answer using the additional
            document context if relevant.

            Use conversational history to understand the question.
            Do not introduce unsupported information.

            If the additional context is irrelevant,
            retain the existing answer.

            If there is still insufficient evidence, state that
            the answer cannot be determined from the document.
            """
        ),
        ChatMessage(
            role=MessageRole.USER,
            content="""
            Conversational History:
            {history}

            Question:
            {query_str}

            Existing Answer:
            {existing_answer}

            Additional Context:
            {context_msg}
            """
        )
    ]
)