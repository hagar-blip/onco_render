from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
import traceback

from sqlalchemy.orm import Session

from app.services.pipeline_service import run_pipeline
from app.models.analysis import Analysis
from app.database.session import get_db


router = APIRouter(
    prefix="/analysis",
    tags=["Analysis"]
)


# =========================
# POST: Run AI Pipeline
# =========================
@router.post("/")
async def analyze_image(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()

        result = run_pipeline(image_bytes)

        return result

    except Exception as e:
        print("\n========= ERROR =========")
        traceback.print_exc()
        print("=========================\n")

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# =========================
# GET: All Analyses
# =========================
@router.get("/")
def get_all_analyses(db: Session = Depends(get_db)):
    return db.query(Analysis).all()