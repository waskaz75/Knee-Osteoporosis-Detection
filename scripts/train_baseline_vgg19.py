import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader
import os
import numpy as np
import csv
from datetime import datetime

# Device (CPU or GPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model_name = "VGG19_partial_finetune_more_layers_lr5e5_learning_rate"

# Paths
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
train_dir = os.path.join(BASE_DIR, "dataset", "train")
val_dir = os.path.join(BASE_DIR, "dataset", "val")

# Transforms
to_rgb = transforms.Lambda(lambda img: img.convert("RGB"))

train_transform = transforms.Compose([
    to_rgb,
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    to_rgb,
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# Datasets
train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

# Compute class weights for balancing (using inverse frequency weighting)
from collections import Counter
class_counts = Counter(train_dataset.targets)
total_samples = len(train_dataset.targets)
num_classes = len(train_dataset.classes)
weights = [total_samples / (num_classes * class_counts[i]) for i in range(num_classes)]
class_weights = torch.tensor(weights, dtype=torch.float)

# Print class information for debugging
print("Class names:", train_dataset.classes)
print("Class counts:", [class_counts[i] for i in range(num_classes)])
print("Class weights:", weights)

# Model (start with VGG-19)
model = models.vgg19(weights=models.VGG19_Weights.DEFAULT)
model.classifier[6] = nn.Linear(4096, 3)

# Freeze all layers
for param in model.parameters():
    param.requires_grad = False

# Unfreeze all classifier layers
for param in model.classifier.parameters():
    param.requires_grad = True

# Unfreeze the previous and last convolutional blocks in features (layers 15-24)
for i in range(15, 25):
    for param in model.features[i].parameters():
        param.requires_grad = True
print("Unfrozen feature layers 15-24 and all classifier layers for partial fine-tuning")

model = model.to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=0.00005
)

# Learning rate scheduler (ReduceLROnPlateau)
scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

# Unweighted loss for validation (unbiased evaluation)
val_criterion = nn.CrossEntropyLoss()

# Training loop (run longer to observe behavior)
epochs = 20

# Initialize best validation accuracy for checkpoint saving
best_val_accuracy = 0.0

# Run identifier for CSV logging
run_id = datetime.now().isoformat()

for epoch in range(epochs):
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    avg_train_loss = running_loss / len(train_loader) if len(train_loader) > 0 else 0.0
    print(f"Epoch {epoch+1}, Train Loss: {avg_train_loss:.4f}")

    # Validation
    model.eval()
    correct = 0
    total = 0
    val_loss = 0.0

    with torch.no_grad():
        y_true = []
        y_pred = []
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = val_criterion(outputs, labels)
            val_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            y_true.extend(labels.cpu().numpy().tolist())
            y_pred.extend(predicted.cpu().numpy().tolist())

    avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0.0
    accuracy = 100 * correct / total if total > 0 else 0.0
    print(f"Validation Loss: {avg_val_loss:.4f}, Accuracy: {accuracy:.2f}%")

    # Save best model checkpoint if validation accuracy improved
    if accuracy > best_val_accuracy:
        best_val_accuracy = accuracy
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': epoch + 1,
            'best_val_accuracy': best_val_accuracy,
            'model_name': model_name
        }
        checkpoint_path = os.path.join(BASE_DIR, "checkpoints", "best_vgg19_partial_finetune_more_layers_lr5e5.pth")
        torch.save(checkpoint, checkpoint_path)
        print(f"Saved new best model checkpoint with validation accuracy: {accuracy:.2f}%")

    # Step the learning rate scheduler with validation loss
    scheduler.step(avg_val_loss)
    current_lr = optimizer.param_groups[0]['lr']
    print(f"Current learning rate: {current_lr}")

    # Confusion matrix and per-class metrics
    classes = train_dataset.classes
    n_classes = len(classes)
    conf = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        conf[int(t), int(p)] += 1

    print("\nConfusion matrix:")
    print(conf)
    print("\nPer-class metrics:")
    for i, cls in enumerate(classes):
        tp = conf[i, i]
        fn = conf[i, :].sum() - tp
        fp = conf[:, i].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        print(f"  {cls}: precision={precision:.3f}, recall={recall:.3f}, f1={f1:.3f}")

    # --- Write results to CSV (append, create header if missing) ---
    csv_path = os.path.join(BASE_DIR, "results", "training_results.csv")
    expected_classes = ["Normal", "Osteopenia", "Osteoporosis"]

    # build a mapping for per-class metrics
    metrics_by_class = {}
    for i, cls in enumerate(classes):
        tp = conf[i, i]
        fn = conf[i, :].sum() - tp
        fp = conf[:, i].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        metrics_by_class[cls] = (precision, recall, f1)

    header = [
        "run_id",
        "model_name",
        "epoch",
        "train_loss",
        "val_loss",
        "val_accuracy",
    ]
    for cls in expected_classes:
        header += [f"{cls}_precision", f"{cls}_recall", f"{cls}_f1"]

    row = [
        run_id,
        model_name,
        epoch + 1,
        f"{avg_train_loss:.6f}",
        f"{avg_val_loss:.6f}",
        f"{accuracy:.4f}",
    ]

    for cls in expected_classes:
        if cls in metrics_by_class:
            p, r, f = metrics_by_class[cls]
        else:
            p, r, f = (0.0, 0.0, 0.0)
        row += [f"{p:.6f}", f"{r:.6f}", f"{f:.6f}"]

    write_header = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as csvfile:
        writer = csv.writer(csvfile)
        if write_header:
            writer.writerow(header)
        writer.writerow(row)