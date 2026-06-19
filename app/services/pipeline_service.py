import uuid
import random

from app.services.quality_service import predict_quality
from app.services.classifier_service import predict_class
from app.services.detection_service import detect_tumor
from app.services.segmentation_service import segment_tumor

from app.models.analysis import Analysis
from app.database.session import SessionLocal


def save_analysis(result):
    db = SessionLocal()

    analysis = Analysis(
        id=result["analysis_id"],
        type=result["type"],
        confidence=result["confidence"],
        tumor=result["tumor"],
        risk_assessment=result["risk_assessment"],
        segmentation=result["segmentation"]
    )

    db.add(analysis)
    db.commit()
    db.close()


def run_pipeline(image_bytes: bytes):

    analysis_id = f"AN-{uuid.uuid4().hex[:8]}"

    # 1. Quality check
    quality = predict_quality(image_bytes)

    if quality["class"] != "Medical":
        return {
            "analysis_id": analysis_id,
            "status": "rejected",
            "reason": quality["class"]
        }

    # 2. Classification
    cls = predict_class(image_bytes)

    # 3. Detection
    detection = detect_tumor(image_bytes)

    # 4. Segmentation
    segmentation = segment_tumor(image_bytes, image_bytes) or {}

    # 5. Risk score
    risk_score = round(random.uniform(0.6, 0.95), 2)

    risk_level = (
        "High" if risk_score > 0.75 else
        "Medium" if risk_score > 0.5 else
        "Low"
    )

    result = {
        "analysis_id": analysis_id,

        "type": cls["class"],
        "confidence": cls["confidence"],

        "tumor": {
            "size_cm": detection.get("size", 0),
            "location": detection.get("location", "Unknown"),
            "risk_level": risk_level
        },

        "risk_assessment": {
            "score": risk_score,
            "level": risk_level
        },

        "segmentation": segmentation
    }

   
    save_analysis(result)

    return result