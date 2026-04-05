from io import BytesIO
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from torchvision import transforms

try:
    from .model import RiskPredictionCNN
except ImportError:
    from model import RiskPredictionCNN


CLASS_LABELS = {
    "high": "High Risk",
    "low": "Low Risk",
    "medium": "Medium Risk",
}
DEFAULT_MEAN = [0.485, 0.456, 0.406]
DEFAULT_STD = [0.229, 0.224, 0.225]

service_dir = Path(__file__).resolve().parent
model_path = service_dir / "model.pth"

app = FastAPI(title="AquaSense Local ML API")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = RiskPredictionCNN(num_classes=3, pretrained_backbone=False).to(device)
class_names = ["high", "low", "medium"]
transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=DEFAULT_MEAN, std=DEFAULT_STD),
    ]
)


def load_model() -> None:
    global class_names
    global transform

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found at {model_path}. Run python ml-service/train.py first.")

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    class_names = checkpoint.get("class_names", class_names)
    image_size = checkpoint.get("image_size", 224)
    mean = checkpoint.get("mean", DEFAULT_MEAN)
    std = checkpoint.get("std", DEFAULT_STD)
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    model.eval()


@app.on_event("startup")
def startup_event() -> None:
    load_model()


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_loaded": model_path.exists(),
        "class_names": class_names,
        "device": str(device),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Uploaded file could not be decoded as an image.") from exc

    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]
        predicted_index = outputs.argmax(dim=1).item()

    predicted_class = class_names[predicted_index]
    predicted_label = CLASS_LABELS.get(predicted_class, "Medium Risk")
    confidence = round(float(probabilities[predicted_index].item() * 100), 2)
    probability_map = {
        CLASS_LABELS.get(class_name, class_name): round(float(probability.item() * 100), 2)
        for class_name, probability in zip(class_names, probabilities)
    }
    raw_probability_map = {
        class_name: round(float(probability.item() * 100), 2)
        for class_name, probability in zip(class_names, probabilities)
    }

    return {
        "prediction": predicted_label,
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": probability_map,
        "raw_probabilities": raw_probability_map,
    }
