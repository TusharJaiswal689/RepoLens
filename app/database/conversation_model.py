
from datetime import datetime

from sqlalchemy import Integer, String, Text, DateTime, func
from sqlalchemy.orm import Mapped, mapped_column

from app.database.db_config import Base


class ConversationMessage(Base):
    __tablename__ = "conversation_messages"

    id: Mapped[int] = mapped_column(Integer,primary_key=True,autoincrement=True)

    role: Mapped[str] = mapped_column(String(10),nullable=False)

    content: Mapped[str] = mapped_column(Text,nullable=False)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True),nullable=False,server_default=func.now())
