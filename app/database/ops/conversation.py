from uuid import UUID
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models.models import Conversation


class ConversationStore:
    @staticmethod
    async def get_messages(db: AsyncSession, user_id: UUID) -> list[dict]:
        statement = (
            select(Conversation)
            .where(Conversation.user_id == user_id)
            .order_by(Conversation.created_at.asc())
        )
        result = await db.execute(statement)
        messages = result.scalars().all()

        return [
            {
                "role": message.role,
                "content": message.content,
                "created_at": message.created_at,
            }
            for message in messages
        ]

    @staticmethod
    async def save_turn(
        db: AsyncSession,
        user_id: UUID,
        user_message: str,
        assistant_message: str,
    ) -> tuple[Conversation, Conversation]:
        user_msg = Conversation(
            user_id=user_id,
            role="user",
            content=user_message,
        )
        assistant_msg = Conversation(
            user_id=user_id,
            role="assistant",
            content=assistant_message,
        )

        db.add_all([user_msg, assistant_msg])
        await db.commit()
        await db.refresh(user_msg)
        await db.refresh(assistant_msg)

        return user_msg, assistant_msg
