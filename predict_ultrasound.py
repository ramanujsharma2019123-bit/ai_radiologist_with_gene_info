import os
import sys

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "models/ultra_model.pth"


CLASS_IDS = [
    "adenocarcinoma",
    "squamous_cell_carcinoma",
    "normal",
    "large_cell_carcinoma",
]

CLASS_LABELS = [
    "Adenocarcinoma",
    "Squamous Cell Carcinoma",
    "Normal",
    "Large Cell Carcinoma",
]


def _build_model(num_classes: int = 4):
    model = models.resnet50(weights=None)
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes),
    )
    return model


def _resolve_class_names(checkpoint):
    if isinstance(checkpoint, dict):
        class_names = checkpoint.get("class_names")
        if class_names and len(class_names) == 4:
            return class_names
    return CLASS_IDS


def load_model():
    model = _build_model(num_classes=4)
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(DEVICE)
    model.eval()
    return model, _resolve_class_names(checkpoint)


def predict(image_path, loaded):
    if isinstance(loaded, tuple):
        model, class_ids = loaded
    else:
        model = loaded
        class_ids = CLASS_IDS

    img = Image.open(image_path).convert("RGB")

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    img_tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs_tensor = torch.softmax(outputs, dim=1)[0]
        probabilities = probs_tensor.cpu().numpy()

    predicted_idx = int(np.argmax(probabilities))
    class_id = class_ids[predicted_idx]

    label_by_id = {
        "adenocarcinoma": "Adenocarcinoma",
        "large_cell_carcinoma": "Large Cell Carcinoma",
        "normal": "Normal",
        "squamous_cell_carcinoma": "Squamous Cell Carcinoma",
        "sqamous_cell_carcinoma": "Squamous Cell Carcinoma",
    }
    class_label = label_by_id.get(class_id, CLASS_LABELS[predicted_idx])

    probs_by_id = {
        class_ids[i]: float(probabilities[i])
        for i in range(min(len(class_ids), len(probabilities)))
    }

    probs_by_label = {
        label_by_id.get(class_ids[i], class_ids[i]): float(probabilities[i])
        for i in range(min(len(class_ids), len(probabilities)))
    }

    return {
        "class": class_label,
        "class_id": class_id,
        "confidence": float(probabilities[predicted_idx]),
        "final_prediction": f"{class_label} ({float(probabilities[predicted_idx]) * 100:.2f}%)",
        "probabilities": probs_by_label,
        "probabilities_by_id": probs_by_id,
    }


if __name__ == "__main__":
    print("Loading ultrasound model...")
    loaded_model = load_model()
    print("Model loaded.\n")

    if len(sys.argv) < 2:
        print("Usage: python predict_ultrasound.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]
    if not os.path.exists(image_path):
        print(f"Error: File not found: {image_path}")
        sys.exit(1)

    result = predict(image_path, loaded_model)
    print(f"Predicted Diagnosis: {result['class']}")
    print(f"Class ID: {result['class_id']}")
    print(f"Confidence: {result['confidence'] * 100:.2f}%")
    print(f"Final Prediction: {result['final_prediction']}")
    print("\nProbabilities:")
    for class_name, prob in result["probabilities"].items():
        print(f"  {class_name}: {prob * 100:.2f}%")
