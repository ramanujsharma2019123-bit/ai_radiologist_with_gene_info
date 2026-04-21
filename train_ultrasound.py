import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from torchvision import models, transforms
from torchvision.datasets import ImageFolder
from tqdm import tqdm


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "data_ultrasound"
EPOCHS = int(os.getenv("ULTRASOUND_EPOCHS", "1"))
BATCH_SIZE = 8
LEARNING_RATE = 1e-4
MODEL_SAVE_PATH = "models/ultra_model.pth"

print(f"Using device: {DEVICE}")


train_transforms = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)

test_transforms = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


train_path = Path(DATA_DIR) / "train"
test_path = Path(DATA_DIR) / "test"

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _is_dataset_ready(base_path: Path) -> bool:
    for split in ("train", "test"):
        split_path = base_path / split
        if not split_path.exists():
            return False
        class_dirs = [p for p in split_path.iterdir() if p.is_dir()]
        if len(class_dirs) < 2:
            return False
        for class_dir in class_dirs:
            if not any(p.suffix.lower() in IMAGE_EXTS for p in class_dir.iterdir()):
                return False
    return True


def _create_synthetic_ultrasound_dataset(base_path: Path) -> None:
    print(f"Dataset not found. Creating bootstrap dataset at: {base_path}")
    classes = ["normal", "abnormal"]
    split_counts = {"train": 24, "test": 8}

    for split, count in split_counts.items():
        for class_name in classes:
            class_dir = base_path / split / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(count):
                img = Image.new("RGB", (256, 256), (20, 20, 20))
                draw = ImageDraw.Draw(img)

                # Base textured scan-lines to resemble ultrasound grain.
                for y in range(0, 256, 6):
                    shade = 20 + ((y + idx * 3) % 30)
                    draw.line((0, y, 255, y), fill=(shade, shade, shade), width=2)

                if class_name == "abnormal":
                    draw.ellipse((90, 80, 170, 160), fill=(200, 200, 200), outline=(255, 255, 255), width=2)
                else:
                    draw.rectangle((90, 80, 170, 160), outline=(120, 120, 120), width=2)

                img.save(class_dir / f"{class_name}_{idx}.png")

    print("Bootstrap dataset created.")


if not _is_dataset_ready(Path(DATA_DIR)):
    _create_synthetic_ultrasound_dataset(Path(DATA_DIR))


print("Loading data...")
train_dataset = ImageFolder(str(train_path), transform=train_transforms)
test_dataset = ImageFolder(str(test_path), transform=test_transforms)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)


classes = train_dataset.classes
num_classes = len(classes)
print(f"Classes ({num_classes}): {classes}")
print(f"Train samples: {len(train_dataset)}")
print(f"Test samples: {len(test_dataset)}")


print("Creating model...")
model = models.resnet50(weights=None)

num_features = model.fc.in_features
model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(num_features, 256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, num_classes),
)

model.to(DEVICE)


criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)


best_accuracy = -1.0

print("Starting training...\n")

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [Train]"):
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item()

    train_accuracy = train_correct / train_total
    train_loss = train_loss / len(train_loader)

    model.eval()
    test_correct = 0
    test_total = 0

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [Test]"):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            test_total += labels.size(0)
            test_correct += (predicted == labels).sum().item()

    test_accuracy = test_correct / test_total

    print(f"Epoch {epoch + 1}/{EPOCHS}")
    print(f"  Train Loss: {train_loss:.4f}, Accuracy: {train_accuracy * 100:.2f}%")
    print(f"  Test Accuracy: {test_accuracy * 100:.2f}%\n")

    if test_accuracy > best_accuracy:
        best_accuracy = test_accuracy
        os.makedirs(Path(MODEL_SAVE_PATH).parent, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "class_names": classes,
                "num_classes": num_classes,
            },
            MODEL_SAVE_PATH,
        )
        print(f"Best model saved! (Accuracy: {best_accuracy * 100:.2f}%)\n")

print("Training complete!")
