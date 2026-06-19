from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy import Integer, Text

from app.database.base import Base


class User(Base):
    __tablename__ = "User"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True
    )

    name: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    email: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        unique=True  
    )

    password: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    role: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )