from fastapi import FastAPI

from app.api.analysis import router as analysis_router


app = FastAPI(
    title="OncoVision AI API",
    description="AI-powered medical image analysis API",
    version="1.0.0"
)


app.include_router(analysis_router)


@app.get("/")
def home():
    return {
        "message": "Welcome to OncoVision AI API",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }