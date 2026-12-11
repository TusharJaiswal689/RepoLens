from fastapi import APIRouter, Depends, HTTPException, status

from app.core.db_config import db_dependency
from app.core.dependency import CurrentUser, get_document_lifecycle
from app.schemas.user import (
    TokenResponse,
    UserLoginRequest,
    UserCreateRequest,
    UserResponse,
)
from app.services.auth.user import (
    Authentication,
    InvalidCredentialsError,
    UsernameAlreadyExistsError,
    UserNotFoundError,
)
from app.services.file_handling.document_lifecycle import DocumentLifecycle

router = APIRouter(prefix="/users", tags=["Users"])

@router.post("/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
async def create_user(
    db: db_dependency,
    payload: UserCreateRequest,
    auth: Authentication = Depends(Authentication),
):
    username = payload.username.strip()
    try:
        return await auth.register_user(db, username=username, password=payload.password)
    except UsernameAlreadyExistsError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))

@router.post("/login", response_model=TokenResponse, status_code=status.HTTP_200_OK)
async def login(
    db: db_dependency,
    payload: UserLoginRequest,
    auth: Authentication = Depends(Authentication),
):
    username = payload.username.strip()
    try:
        user, token = await auth.login_user(
            db, username=username, password=payload.password
        )
        return TokenResponse(access_token=token, user_id=user.id)
    except InvalidCredentialsError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(e),
            headers={"WWW-Authenticate": "Bearer"},
        )

@router.get("/me", response_model=UserResponse, status_code=status.HTTP_200_OK)
async def get_me(current_user: CurrentUser):
    return current_user

@router.delete("/me", status_code=status.HTTP_204_NO_CONTENT)
async def delete_me(
    db: db_dependency,
    current_user: CurrentUser,
    lifecycle: DocumentLifecycle = Depends(get_document_lifecycle),
    auth: Authentication = Depends(Authentication),
):
    try:
        await auth.delete_user(
            db=db,
            user =current_user,
            lifecycle=lifecycle
        )
    except UserNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except InvalidCredentialsError as e:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(e))
