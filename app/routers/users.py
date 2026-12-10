from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.core.db_config import db_dependency
from app.core.dependency import get_document_lifecycle
from app.database.models.models import User
from app.database.ops.document_registry import DocumentRegistry
from app.file_handling.document_lifecycle import DocumentLifecycle
from app.schemas.user import UserCreateRequest, UserResponse

router = APIRouter(prefix="/users", tags=["Users"])


@router.post("", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
async def create_user(payload: UserCreateRequest, db: db_dependency):
    new_user = User(username=payload.username.strip())
    db.add(new_user)
    try:
        await db.commit()
        await db.refresh(new_user)
    except IntegrityError:
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Username '{payload.username}' already exists.",
        )

    return new_user


@router.delete("/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_user(
    user_id: UUID,
    db: db_dependency,
    lifecycle: DocumentLifecycle = Depends(get_document_lifecycle),
):
    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalars().first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found.")

    user_docs = await DocumentRegistry.list_by_user(db, user_id=user_id)
    for doc in user_docs:
        parent_ids = await lifecycle.get_existing_parent_ids(
            user_id, str(doc.logical_doc_id)
        )
        await lifecycle.delete_parent_units(parent_ids)

    await db.delete(user)
    await db.commit()
