import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm


if not torch.cuda.is_available():
    raise RuntimeError("No GPU found! Training requires a CUDA-capable GPU.")

DEVICE = torch.device('cuda')
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True

print(f"Using device: {DEVICE}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

DATA_DIR        = 'data'
EPOCHS          = 15
BATCH_SIZE      = 32
LEARNING_RATE   = 1e-4
MODEL_SAVE_PATH = 'models/xray_model.pth'

Path('models').mkdir(exist_ok=True)


train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


print("\nLoading data...")
train_dataset = ImageFolder(f'{DATA_DIR}/train', transform=train_transforms)
test_dataset  = ImageFolder(f'{DATA_DIR}/test',  transform=test_transforms)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    pin_memory=True,
    num_workers=4
)
test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    pin_memory=True,
    num_workers=4
)

classes = train_dataset.classes
print(f"Classes       : {classes}")
print(f"Train samples : {len(train_dataset)}")
print(f"Test samples  : {len(test_dataset)}")

print("\nCreating model...")
model = models.resnet50(pretrained=True)

num_features = model.fc.in_features
model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(num_features, 256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, len(classes))          
)

model.to(DEVICE)
print(f"Model on GPU  : {next(model.parameters()).device}")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

best_accuracy = 0.0
print("\nStarting training...\n")

for epoch in range(EPOCHS):

    model.train()
    train_loss    = 0.0
    train_correct = 0
    train_total   = 0

    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]"):
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss    += loss.item()
        _, predicted   = torch.max(outputs.data, 1)
        train_total   += labels.size(0)
        train_correct += (predicted == labels).sum().item()

    train_accuracy = train_correct / train_total
    train_loss     = train_loss / len(train_loader)

    model.eval()
    test_correct = 0
    test_total   = 0

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Test] "):
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            outputs      = model(images)
            _, predicted = torch.max(outputs.data, 1)
            test_total   += labels.size(0)
            test_correct += (predicted == labels).sum().item()

    test_accuracy = test_correct / test_total
    scheduler.step()

    print(f"\nEpoch {epoch+1}/{EPOCHS}")
    print(f"  Train Loss : {train_loss:.4f} | Train Acc : {train_accuracy*100:.2f}%")
    print(f"  Test Acc   : {test_accuracy*100:.2f}%")
    print(f"  LR         : {scheduler.get_last_lr()[0]:.6f}")


    allocated = torch.cuda.memory_allocated(0)  / 1e9
    reserved  = torch.cuda.memory_reserved(0)   / 1e9
    print(f"  VRAM Used  : {allocated:.2f} GB allocated / {reserved:.2f} GB reserved")

    if test_accuracy > best_accuracy:
        best_accuracy = test_accuracy
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"  ✓ Best model saved! (Acc: {best_accuracy*100:.2f}%)")

    print()

print(f"✓ Training complete! Best Test Accuracy: {best_accuracy*100:.2f}%")