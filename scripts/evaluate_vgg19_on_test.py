import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader
import os
import numpy as np
import csv

# Device (CPU or GPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
print("Evaluating saved baseline VGG19 model on test set...\n")

# Paths
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
test_dir = os.path.join(BASE_DIR, "dataset", "test")

# Test transforms (same as validation)
to_rgb = transforms.Lambda(lambda img: img.convert("RGB"))
test_transform = transforms.Compose([
    to_rgb,
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# Test dataset and loader
test_dataset = datasets.ImageFolder(test_dir, transform=test_transform)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

print(f"Test set class names: {test_dataset.classes}")
print(f"Test set size: {len(test_dataset)}\n")

# Recreate baseline VGG19 model architecture
model = models.vgg19(weights=models.VGG19_Weights.DEFAULT)
model.classifier[6] = nn.Linear(4096, 3)
model = model.to(device)

# Load checkpoint
checkpoint_path = os.path.join(BASE_DIR, "checkpoints", "best_vgg19_partial_finetune_more_layers_lr5e5.pth")
if not os.path.exists(checkpoint_path):
    print(f"ERROR: Checkpoint file not found at {checkpoint_path}")
    exit(1)

checkpoint = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
print(f"Loaded checkpoint from: {checkpoint_path}")
if 'epoch' in checkpoint:
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
if 'best_val_accuracy' in checkpoint:
    print(f"Checkpoint best validation accuracy: {checkpoint['best_val_accuracy']:.2f}%")
print()

# Loss function (unweighted for test evaluation)
criterion = nn.CrossEntropyLoss()

# Evaluation on test set
model.eval()
correct = 0
total = 0
test_loss = 0.0

y_true = []
y_pred = []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)
        test_loss += loss.item()

        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        y_true.extend(labels.cpu().numpy().tolist())
        y_pred.extend(predicted.cpu().numpy().tolist())

avg_test_loss = test_loss / len(test_loader) if len(test_loader) > 0 else 0.0
test_accuracy = 100 * correct / total if total > 0 else 0.0

print(f"Test Loss: {avg_test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.2f}%\n")

# Confusion matrix and per-class metrics
classes = test_dataset.classes
n_classes = len(classes)
conf = np.zeros((n_classes, n_classes), dtype=int)
for t, p in zip(y_true, y_pred):
    conf[int(t), int(p)] += 1

print("Confusion matrix:")
print(conf)
print("\nPer-class metrics:")

# Initialize per-class metric variables
precision_normal = recall_normal = f1_normal = 0.0
precision_osteopenia = recall_osteopenia = f1_osteopenia = 0.0
precision_osteoporosis = recall_osteoporosis = f1_osteoporosis = 0.0

for i, cls in enumerate(classes):
    tp = conf[i, i]
    fn = conf[i, :].sum() - tp
    fp = conf[:, i].sum() - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    
    # Assign to variables based on class name
    if cls.lower() == 'normal':
        precision_normal, recall_normal, f1_normal = precision, recall, f1
    elif cls.lower() == 'osteopenia':
        precision_osteopenia, recall_osteopenia, f1_osteopenia = precision, recall, f1
    elif cls.lower() == 'osteoporosis':
        precision_osteoporosis, recall_osteoporosis, f1_osteoporosis = precision, recall, f1
    
    print(f"  {cls}: precision={precision:.3f}, recall={recall:.3f}, f1={f1:.3f}")

print("\nTest evaluation complete.")

# Save results to CSV
csv_path = os.path.join(BASE_DIR, "results", "test_results.csv")

row = [
    "VGG19_partial_finetune_more_layers_lr5e5_learning_rate",
    "best_vgg19_partial_finetune_more_layers_lr5e5.pth",
    test_accuracy,
    avg_test_loss,
    precision_normal, recall_normal, f1_normal,
    precision_osteopenia, recall_osteopenia, f1_osteopenia,
    precision_osteoporosis, recall_osteoporosis, f1_osteoporosis
]

file_exists = os.path.isfile(csv_path)

with open(csv_path, mode='a', newline='') as file:
    writer = csv.writer(file)

    if not file_exists:
        writer.writerow([
            "model_name", "checkpoint",
            "test_accuracy", "test_loss",
            "precision_normal", "recall_normal", "f1_normal",
            "precision_osteopenia", "recall_osteopenia", "f1_osteopenia",
            "precision_osteoporosis", "recall_osteoporosis", "f1_osteoporosis"
        ])

    writer.writerow(row)

print("\nSaved test results to CSV.")