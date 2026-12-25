import pandas as pd
import matplotlib.pyplot as plt
import os

# Paths
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
test_csv = os.path.join(BASE_DIR, "results", "test_results.csv")
training_csv = os.path.join(BASE_DIR, "results", "training_results.csv")

# Create graphs folder
graphs_dir = os.path.join(BASE_DIR, "graphs")
os.makedirs(graphs_dir, exist_ok=True)

# Read CSVs
test_df = pd.read_csv(test_csv)
training_df = pd.read_csv(training_csv)

print("=" * 80)
print("PLOTTING PROJECT RESULTS")
print("=" * 80)

# Model names
cnn_model = "VGG19_partial_finetune_more_layers_lr5e5_learning_rate"
hybrid_model = "Hybrid_VGG19_Fuzzy_proj12_noBN_epoch50"

# === TEST RESULTS ===
print("\n--- Test Results ---")
cnn_test = test_df[test_df['model_name'] == cnn_model].iloc[-1]
hybrid_test = test_df[test_df['model_name'] == hybrid_model].iloc[-1]

print(f"\nCNN Test Result:")
print(cnn_test)
print(f"\nHybrid Test Result:")
print(hybrid_test)

# Graph 1: Test accuracy comparison
fig, ax = plt.subplots(figsize=(8, 6))
models = ['CNN', 'Hybrid']
accuracies = [cnn_test['test_accuracy'], hybrid_test['test_accuracy']]
ax.bar(models, accuracies, color=['#1f77b4', '#ff7f0e'])
ax.set_ylabel('Accuracy (%)')
ax.set_title('Test Accuracy Comparison')
ax.set_ylim([0, 100])
for i, v in enumerate(accuracies):
    ax.text(i, v + 1, f'{v:.2f}%', ha='center', va='bottom')
plt.tight_layout()
plt.savefig(os.path.join(graphs_dir, 'test_accuracy_comparison.png'), dpi=300)
print(f"\nSaved: test_accuracy_comparison.png")
plt.close()

# Graph 2: Per-class F1 comparison
fig, ax = plt.subplots(figsize=(10, 6))
classes = ['Normal', 'Osteopenia', 'Osteoporosis']
cnn_f1s = [cnn_test['f1_normal'], cnn_test['f1_osteopenia'], cnn_test['f1_osteoporosis']]
hybrid_f1s = [hybrid_test['f1_normal'], hybrid_test['f1_osteopenia'], hybrid_test['f1_osteoporosis']]

x = range(len(classes))
width = 0.35
ax.bar([i - width/2 for i in x], cnn_f1s, width, label='CNN', color='#1f77b4')
ax.bar([i + width/2 for i in x], hybrid_f1s, width, label='Hybrid', color='#ff7f0e')
ax.set_xlabel('Class')
ax.set_ylabel('F1 Score')
ax.set_title('Per-Class F1 Score Comparison')
ax.set_xticks(x)
ax.set_xticklabels(classes)
ax.legend()
ax.set_ylim([0, 1])
plt.tight_layout()
plt.savefig(os.path.join(graphs_dir, 'per_class_f1_comparison.png'), dpi=300)
print(f"Saved: per_class_f1_comparison.png")
plt.close()

# === TRAINING RESULTS ===
print("\n--- Training Results ---")

# Get latest run_id for each model
cnn_runs = training_df[training_df['model_name'] == cnn_model]['run_id'].unique()
hybrid_runs = training_df[training_df['model_name'] == hybrid_model]['run_id'].unique()

cnn_latest_run = cnn_runs[-1]  # Last occurrence
hybrid_latest_run = hybrid_runs[-1]  # Last occurrence

print(f"\nCNN latest run_id: {cnn_latest_run}")
print(f"Hybrid latest run_id: {hybrid_latest_run}")

# Filter training data by run_id
cnn_training = training_df[(training_df['model_name'] == cnn_model) & 
                           (training_df['run_id'] == cnn_latest_run)]
hybrid_training = training_df[(training_df['model_name'] == hybrid_model) & 
                              (training_df['run_id'] == hybrid_latest_run)]

print(f"\nCNN training rows: {len(cnn_training)}")
print(f"Hybrid training rows: {len(hybrid_training)}")

# Graph 3: Validation accuracy curve
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(cnn_training['epoch'], cnn_training['val_accuracy'], 
        marker='o', label='CNN', color='#1f77b4')
ax.plot(hybrid_training['epoch'], hybrid_training['val_accuracy'], 
        marker='s', label='Hybrid', color='#ff7f0e')
ax.set_xlabel('Epoch')
ax.set_ylabel('Validation Accuracy (%)')
ax.set_title('Validation Accuracy Over Epochs')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(graphs_dir, 'validation_accuracy_curve.png'), dpi=300)
print(f"Saved: validation_accuracy_curve.png")
plt.close()

# Graph 4a: CNN loss curve
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(cnn_training['epoch'], cnn_training['train_loss'], 
        marker='o', label='Training Loss', color='#1f77b4')
ax.plot(cnn_training['epoch'], cnn_training['val_loss'], 
        marker='s', label='Validation Loss', color='#ff7f0e')
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.set_title('CNN Training and Validation Loss')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(graphs_dir, 'cnn_loss_curve.png'), dpi=300)
print(f"Saved: cnn_loss_curve.png")
plt.close()

# Graph 4b: Hybrid loss curve
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(hybrid_training['epoch'], hybrid_training['train_loss'], 
        marker='o', label='Training Loss', color='#1f77b4')
ax.plot(hybrid_training['epoch'], hybrid_training['val_loss'], 
        marker='s', label='Validation Loss', color='#ff7f0e')
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.set_title('Hybrid Training and Validation Loss')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(graphs_dir, 'hybrid_loss_curve.png'), dpi=300)
print(f"Saved: hybrid_loss_curve.png")
plt.close()

print("\n" + "=" * 80)
print("All graphs saved to: " + graphs_dir)
print("=" * 80)
