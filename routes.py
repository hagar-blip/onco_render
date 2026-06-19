from fastapi import APIRouter, UploadFile, File
from app.services.pipeline_service import run_pipeline

router = APIRouter()

@router.post("/predict")
async def predict(file: UploadFile = File(...)):

    image_bytes = await file.read()

    result = run_pipeline(image_bytes)

    return {
        "success": True,
        "result": result
    }