import torch
import torch.nn as nn
import torch.nn.functional as F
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

model_name = "Hybrid_VGG19_Fuzzy_proj12_noBN_epoch50"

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

# Custom Gaussian Fuzzy Layer
class GaussianFuzzyLayer(nn.Module):
    def __init__(self, num_features, num_memberships):
        super(GaussianFuzzyLayer, self).__init__()
        self.num_features = num_features
        self.num_memberships = num_memberships
        # Trainable centers and raw sigmas
        self.centers = nn.Parameter(
            torch.linspace(-1.0, 1.0, steps=num_memberships).repeat(num_features, 1)
        )
        self.raw_sigmas = nn.Parameter(
            torch.ones(num_features, num_memberships) * 0.5
        )

    def forward(self, x):
        # x shape: (batch_size, num_features)
        # Compute positive sigmas
        sigmas = F.softplus(self.raw_sigmas) + 1e-6  # shape: (num_features, num_memberships)
        # Expand for batch
        x_expanded = x.unsqueeze(2)  # (batch, num_features, 1)
        centers_expanded = self.centers.unsqueeze(0)  # (1, num_features, num_memberships)
        sigmas_expanded = sigmas.unsqueeze(0)  # (1, num_features, num_memberships)
        # Compute Gaussian memberships
        memberships = torch.exp(-0.5 * ((x_expanded - centers_expanded) / sigmas_expanded) ** 2)
        return memberships  # (batch, num_features, num_memberships)

# Custom Hybrid VGG19 + Fuzzy Model
class HybridVGG19Fuzzy(nn.Module):
    def __init__(self):
        super(HybridVGG19Fuzzy, self).__init__()
        # Load pretrained VGG19
        vgg19 = models.vgg19(weights=models.VGG19_Weights.DEFAULT)
        # Keep features and avgpool
        self.features = vgg19.features
        self.avgpool = vgg19.avgpool
        # Keep classifier layers up to 4096 features (classifier[0] to classifier[5])
        self.classifier_base = nn.Sequential(*list(vgg19.classifier.children())[:6])
        # Projection layer
        self.projection = nn.Sequential(
            nn.Linear(4096, 12)
        )
        # Fuzzy layer
        self.fuzzy = GaussianFuzzyLayer(num_features=12, num_memberships=3)
        # Final classifier
        self.final_classifier = nn.Sequential(
            nn.Linear(12 * 3, 12),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(12, 3)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier_base(x)
        x = self.projection(x)
        x = self.fuzzy(x) # (batch, 12, 3)
        x = x.reshape(x.size(0), -1)  # Flatten to (batch, 36)
        x = self.final_classifier(x)
        return x

# Model
model = HybridVGG19Fuzzy()

# Freeze all layers
for param in model.parameters():
    param.requires_grad = False

# Unfreeze projection, fuzzy, final_classifier, VGG dense features (classifier_base), and feature layers 15-24
for param in model.projection.parameters():
    param.requires_grad = True
for param in model.fuzzy.parameters():
    param.requires_grad = True
for param in model.final_classifier.parameters():
    param.requires_grad = True
for param in model.classifier_base.parameters():
    param.requires_grad = True
for i in range(15, 25):
    for param in model.features[i].parameters():
        param.requires_grad = True
print("Unfrozen: projection layer, fuzzy layer, final classifier, VGG classifier_base (dense features), and feature layers 15-24")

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
epochs = 50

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
        checkpoint_path = os.path.join(BASE_DIR, "checkpoints", "best_hybrid_vgg19_fuzzy_proj12_noBN_epoch50.pth")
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