import os
import torch
import torch.nn as nn
import cv2
import numpy as np
import io
from torchvision import models, transforms
from PIL import Image




MODEL_PATH = (
    "app/ai_models/breast/quality_gate_best.pt"
)




DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)



# Classes


CLASSES = [
    "Blurry",
    "Non-medical",
    "Medical"
]



# CLAHE Transform


class CLAHETransform:
    def __init__(
        self,
        clipLimit=2.0,
        tileGridSize=(8, 8)
    ):
        self.clahe = cv2.createCLAHE(
            clipLimit=clipLimit,
            tileGridSize=tileGridSize
        )

    def __call__(self, img):
        img = np.array(img)

        lab = cv2.cvtColor(
            img,
            cv2.COLOR_RGB2LAB
        )

        l, a, b = cv2.split(lab)

        cl = self.clahe.apply(l)

        merged = cv2.merge(
            (cl, a, b)
        )

        img = cv2.cvtColor(
            merged,
            cv2.COLOR_LAB2RGB
        )

        return transforms.functional.to_tensor(img)



# Image preprocessing


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    CLAHETransform(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])



# Load Model


model = models.mobilenet_v2(weights=None)

model.classifier[1] = nn.Linear(
    model.last_channel,
    3
)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )
)

model.to(DEVICE)
model.eval()



# Prediction Function


def predict_quality(image_bytes):

    image = Image.open(
        io.BytesIO(image_bytes)
    ).convert("RGB")

    image = transform(image)

    image = image.unsqueeze(0)

    image = image.to(DEVICE)

    with torch.no_grad():

        output = model(image)

        probabilities = torch.softmax(
            output,
            dim=1
        )[0]

        confidence, prediction = torch.max(
            probabilities,
            dim=0
        )

    return {
        "class": CLASSES[
            prediction.item()
        ],
        "confidence": round(
            confidence.item(),
            4
        )
    }