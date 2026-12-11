import asyncio
from datetime import datetime, timedelta, timezone
from uuid import UUID

import bcrypt
import jwt
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import ACCESS_TOKEN_EXPIRY, ALGORITHM, SECRET
from app.database.models.models import User
from app.database.ops.document_registry import DocumentRegistry
from app.services.file_handling.document_lifecycle import DocumentLifecycle


class UsernameAlreadyExistsError(Exception):
    pass


class InvalidCredentialsError(Exception):
    pass


class UserNotFoundError(Exception):
    pass


class Authentication:
    @staticmethod
    def _hash_password_sync(password: str) -> str:
        salt = bcrypt.gensalt(rounds=12)
        return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")

    @staticmethod
    def _verify_password_sync(password: str, hashed_password: str) -> bool:
        try:
            return bcrypt.checkpw(
                password.encode("utf-8"), hashed_password.encode("utf-8")
            )
        except ValueError:
            return False

    async def hash_password(self, password: str) -> str:
        return await asyncio.to_thread(self._hash_password_sync, password)

    async def verify_password(self, password: str, hashed_password: str) -> bool:
        return await asyncio.to_thread(
            self._verify_password_sync, password, hashed_password
        )

    def create_jwt(self, user_id: UUID) -> str:
        now = datetime.now(timezone.utc)
        payload = {
            "sub": str(user_id),
            "exp": now + timedelta(minutes=ACCESS_TOKEN_EXPIRY),
            "iat": now,
        }
        return jwt.encode(payload, SECRET, algorithm=ALGORITHM)

    def decode_jwt(self, token: str) -> UUID:
        try:
            payload = jwt.decode(token, SECRET, algorithms=[ALGORITHM])
            sub = payload.get("sub")
            if not sub:
                raise InvalidCredentialsError("Token missing subject claim.")
            return UUID(sub)
        except jwt.ExpiredSignatureError as e:
            raise InvalidCredentialsError("Token has expired.") from e
        except (jwt.InvalidTokenError, ValueError) as e:
            raise InvalidCredentialsError("Invalid authentication token.") from e


    async def register_user(
        self, db: AsyncSession, username: str, password: str
    ) -> User:
        hashed = await self.hash_password(password)
        new_user = User(username=username, hash_password=hashed)
        db.add(new_user)

        try:
            await db.commit()
            await db.refresh(new_user)
        except IntegrityError as e:
            await db.rollback()
            raise UsernameAlreadyExistsError(
                f"Username '{username}' is already taken."
            ) from e

        return new_user

    async def login_user(
        self, db: AsyncSession, username: str, password: str
    ) -> tuple[User, str]:
        result = await db.execute(select(User).where(User.username == username))
        user = result.scalars().first()

        # Return the same error whether username or password is wrong to prevent user enumeration
        if user is None or not await self.verify_password(password, user.hash_password):
            raise InvalidCredentialsError("Invalid username or password.")

        access_token = self.create_jwt(user.id)
        return user, access_token

    async def delete_user(
        self,
        db: AsyncSession,
        user,
        lifecycle: DocumentLifecycle,
    ) -> None:
        try:
            # 1. Clean up LlamaIndex vector store & docstore units first
            user_docs = await DocumentRegistry.list_by_user(db, user_id=user.id)
            for doc in user_docs:
                parent_ids = await lifecycle.get_existing_parent_ids(
                    user.id, str(doc.logical_doc_id)
                )
                await lifecycle.delete_parent_units(parent_ids)

            # 2. Delete User -> ON DELETE CASCADE cleans up `documents` & `conversations`
            await db.delete(user)
            await db.commit()
        except Exception:
            await db.rollback()
            raise
