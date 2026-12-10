from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User question for RAG retrieval")


# class ChatResponse(BaseModel):
#     query: str
#     rewritten_query: str
#     contexts: list[str]
#     answer: str
#     latency: float
