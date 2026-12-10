from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status

from app.core.dependency import get_retrieval_pipeline
from app.retriever.retrieval_pipeline import RetrievalPipeline
from app.schemas.chat import ChatRequest, ChatResponse

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post("", response_model=ChatResponse, status_code=status.HTTP_200_OK)
async def chat(
    user_id: UUID,
    payload: ChatRequest,
    retriever: RetrievalPipeline = Depends(get_retrieval_pipeline),
):
    try:
        return await retriever.run(user_id=user_id, query=payload.query)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
