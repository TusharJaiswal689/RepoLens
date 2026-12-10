from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from app.core.dependency import get_retrieval_pipeline
from app.retriever.retrieval_pipeline import RetrievalPipeline
from app.schemas.chat import ChatRequest

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post("")
async def chat(
    user_id: UUID,
    payload: ChatRequest,
    retriever: RetrievalPipeline = Depends(get_retrieval_pipeline),
):
    try:
        token_stream = await retriever.run(user_id=user_id, query=payload.query)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return StreamingResponse(
    token_stream,
    media_type="text/event-stream",
    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
)

