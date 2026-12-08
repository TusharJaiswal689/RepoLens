
from sqlalchemy import select

from app.core.db_config import SessionLocal
from app.database.models.conversation_model import ConversationMessage


class ConversationStore:

    @staticmethod
    def save_message(role: str, content: str):
        with SessionLocal() as session:
            message = ConversationMessage(
                role=role,
                content=content
            )

            session.add(message)
            session.commit()
            session.refresh(message)

            return message

    @staticmethod
    def get_messages():
        with SessionLocal() as session:
            statement = (
                select(ConversationMessage)
                .order_by(ConversationMessage.id)
            )

            messages = session.scalars(statement).all()

            return [
                {
                    "role": message.role,
                    "content": message.content,
                    "created_at": message.created_at
                }
                for message in messages
            ]

    @staticmethod
    def save_turn(user_message: str, assistant_message: str):
        with SessionLocal() as session:
            user = ConversationMessage(
                role="user",
                content=user_message
            )

            assistant = ConversationMessage(
                role="assistant",
                content=assistant_message
            )

            session.add_all([user, assistant])
            session.commit()

            return user, assistant

