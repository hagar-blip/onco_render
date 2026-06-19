import torch
import numpy as np
import cv2

from ultralytics import YOLO
from PIL import Image
from io import BytesIO


MODEL_PATH = "app/ai_models/breast/best.pt"


# Load YOLO model once
model = YOLO(MODEL_PATH)


def detect_tumor(image_bytes):
    """
    Detect breast tumor using YOLO model
    """

    # Convert bytes to image
    image = Image.open(
        BytesIO(image_bytes)
    ).convert("RGB")

    image = np.array(image)


    # Run YOLO prediction
    results = model.predict(
        source=image,
        conf=0.25,
        verbose=False
    )


    boxes = results[0].boxes


    # No tumor detected
    if len(boxes) == 0:
        return {
            "detected": False,
            "confidence": 0,
            "location": "Not detected",
            "size": 0
        }


    # Get highest confidence detection
    best_box = boxes[0]


    confidence = round(
        float(best_box.conf[0]),
        4
    )


    # Get box coordinates
    x1, y1, x2, y2 = best_box.xyxy[0].tolist()


    # Simple size estimation
    width = x2 - x1
    height = y2 - y1


    size = round(
        max(width, height) / 100,
        2
    )


    # Simple location estimation
    center_x = (x1 + x2) / 2

    if center_x < image.shape[1] / 2:
        location = "Left"
    else:
        location = "Right"


    return {
        "detected": True,
        "confidence": confidence,
        "location": location,
        "size": size
    }