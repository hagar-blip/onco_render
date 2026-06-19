import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from io import BytesIO

CLASSES = ['Benign', 'Malignant', 'Normal']

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))

MODEL_PATH = "app/ai_models/breast/best_breast_classifier_final.pt"
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))

model = model.to(DEVICE)
model.eval()

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


def predict_class(image_bytes: bytes):

    img = Image.open(BytesIO(image_bytes)).convert("RGB")

    img = transform(img)
    img = img.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(img)
        probs = torch.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)

    return {
        "class": CLASSES[pred.item()],
        "confidence": float(conf.item())
    }