from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from app.core.dependency import CurrentUser, get_retrieval_pipeline
from app.services.retriever.retrieval_pipeline import RetrievalPipeline
from app.schemas.chat import ChatRequest

router = APIRouter(prefix="/chat", tags=["Chat"])

@router.post("", status_code=status.HTTP_200_OK)
async def chat(
    payload: ChatRequest,
    current_user: CurrentUser,
    retriever: RetrievalPipeline = Depends(get_retrieval_pipeline),
):
    try:
        token_stream = await retriever.run(
            user_id=current_user.id, query=payload.query
        )
        return StreamingResponse(
            token_stream,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
