# from datetime import datetime

# from sqlalchemy import (
#     Integer,
#     Text,
#     Float,
#     DateTime,
#     ForeignKey
# )

# from sqlalchemy.orm import (
#     Mapped,
#     mapped_column,
#     relationship
# )

# from app.database.base import Base


# class Analysis(Base):
#     __tablename__ = "Analysis"

#     id: Mapped[int] = mapped_column(
#         Integer,
#         primary_key=True
#     )

#     patientId: Mapped[int] = mapped_column(
#         ForeignKey("Patient.id"),
#         nullable=False
#     )

#     imageUrl: Mapped[str | None] = mapped_column(
#         Text,
#         nullable=True
#     )

#     analysisType: Mapped[str | None] = mapped_column(
#         Text,
#         nullable=True
#     )

#     riskLevel: Mapped[str | None] = mapped_column(
#         Text,
#         nullable=True
#     )

#     status: Mapped[str | None] = mapped_column(
#         Text,
#         nullable=True
#     )

#     createdAt: Mapped[datetime] = mapped_column(
#         DateTime,
#         nullable=False
#     )

#     organType: Mapped[str | None] = mapped_column(
#         Text,
#         nullable=True
#     )

#     confidence: Mapped[float | None] = mapped_column(
#         Float,
#         nullable=True
#     )

#     heatmapUrl: Mapped[str | None] = mapped_column(
#         Text,
#         nullable=True
#     )

#     location: Mapped[str | None] = mapped_column(
#         Text,
#         nullable=True
#     )

#     maskUrl: Mapped[str | None] = mapped_column(
#         Text,
#         nullable=True
#     )

#     prediction: Mapped[str | None] = mapped_column(
#         Text,
#         nullable=True
#     )

#     tumorSize: Mapped[str | None] = mapped_column(
#         Text,
#         nullable=True
#     )

#     # Many Analysis → One Patient
#     patient = relationship(
#         "Patient",
#         back_populates="analyses"
#     )


from sqlalchemy import Column, String, Float, JSON
from app.database.base import Base


class Analysis(Base):
    __tablename__ = "analyses"

    id = Column(String, primary_key=True, index=True)

    type = Column(String)
    confidence = Column(Float)

    tumor = Column(JSON)
    risk_assessment = Column(JSON)
    segmentation = Column(JSON)