from datetime import datetime

from sqlalchemy import Integer, Text, DateTime
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base


class Patient(Base):
    __tablename__ = "Patient"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True
    )

    name: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    age: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True
    )

    gender: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    createdAt: Mapped[datetime] = mapped_column(
        DateTime,
        nullable=False
    )

    # One Patient → Many Analysis
    analyses = relationship(
        "Analysis",
        back_populates="patient"
    )