import torch
import torch.nn as nn
from torchvision import models, datasets, transforms
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Note: May require installation with: pip install grad-cam
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

# Device (CPU or GPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
print("Generating Grad-CAM visualizations for baseline VGG19 model (incorrect predictions)...\n")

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

# Test dataset
test_dataset = datasets.ImageFolder(test_dir, transform=test_transform)

# Baseline VGG19 Model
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
model.eval()

# Select 1 incorrectly predicted image per class
selected_images = {}
incorrect_count = {cls: 0 for cls in test_dataset.classes}

for idx, (img_path, label) in enumerate(test_dataset.samples):
    cls_name = test_dataset.classes[label]
    
    # Stop if we have 1 incorrect prediction for all classes
    if all(count >= 1 for count in incorrect_count.values()):
        break
    
    # Skip if we already have 1 for this class
    if incorrect_count[cls_name] >= 1:
        continue
    
    # Load and check prediction
    image = Image.open(img_path).convert('RGB')
    input_tensor = test_transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        confidence, pred_label = torch.max(probs, 1)
        pred_cls = test_dataset.classes[pred_label.item()]
    
    # Only keep incorrectly predicted images
    if pred_cls != cls_name:
        if cls_name not in selected_images:
            selected_images[cls_name] = []
        selected_images[cls_name].append((idx, img_path, label, pred_label.item(), confidence.item()))
        incorrect_count[cls_name] += 1

total_selected = sum(len(images) for images in selected_images.values())
print(f"Selected {total_selected} incorrectly predicted images for Grad-CAM analysis.\n")

# Create output directory
output_dir = os.path.join(BASE_DIR, "gradcam_outputs_vgg19_baseline_incorrect")
os.makedirs(output_dir, exist_ok=True)

target_layers = [model.features[34]]  # Last convolutional layer
cam = GradCAM(model=model, target_layers=target_layers)

# Process each selected image
for cls_name, images_list in selected_images.items():
    for idx, img_path, true_label, pred_label_int, confidence in images_list:
        print(f"Processing image: {os.path.basename(img_path)}")

        # Load and preprocess image
        image = Image.open(img_path).convert('RGB')
        input_tensor = test_transform(image).unsqueeze(0).to(device)

        # Get prediction (already computed, but compute again for consistency)
        with torch.no_grad():
            outputs = model(input_tensor)
            _, pred_label = torch.max(outputs, 1)
            pred_cls = test_dataset.classes[pred_label.item()]

        print(f"  True class: {cls_name}")
        print(f"  Predicted class: {pred_cls}")
        print(f"  Confidence: {confidence:.4f}")

        targets = [ClassifierOutputTarget(pred_label.item())]

        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
        grayscale_cam = grayscale_cam[0, :]

        # Prepare image for overlay
        rgb_img = np.array(image.resize((224, 224))) / 255.0

        # Create visualization
        visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

        # Save with confidence score in filename
        confidence_str = f"{confidence:.2f}".replace('.', '_')
        save_filename = f"baseline_true-{cls_name}_pred-{pred_cls}_conf-{confidence_str}_idx-{idx}.png"
        save_path = os.path.join(output_dir, save_filename)
        plt.imsave(save_path, visualization)

        print(f"  Saved Grad-CAM to: {save_path}\n")

print("Grad-CAM generation complete.")