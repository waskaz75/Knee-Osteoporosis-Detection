
# Knee Osteoporosis Detection Using Hybrid CNN-Fuzzy Deep Learning

A medical image classification project that investigates the integration of convolutional neural networks and trainable Gaussian fuzzy membership functions for detecting osteopenia and osteoporosis from knee X-ray images.

**Author:** Waseem Kazali  
**Institution:** Georgia State University  
**Completed:** Spring 2026

## Project Overview

This project investigates whether incorporating fuzzy logic into a deep learning architecture can improve the classification of knee X-ray images across three categories:

- Normal
- Osteopenia
- Osteoporosis

A pretrained VGG19 convolutional neural network serves as the baseline for comparison against a custom hybrid CNN-fuzzy architecture implemented in PyTorch.

Gradient-weighted Class Activation Mapping (Grad-CAM) is used to investigate model attention and analyze both correct and incorrect classifications.

## Key Results

The hybrid model achieved a reported test accuracy of **86.35%**, compared with **84.98%** for the baseline VGG19 model.

| Metric | Baseline VGG19 | Hybrid CNN-Fuzzy |
|---|---:|---:|
| Test Accuracy | 84.98% | **86.35%** |
| Test Loss | 0.3969 | **0.3838** |
| Normal F1-Score | 0.9009 | **0.9244** |
| Osteopenia F1-Score | **0.8028** | 0.7907 |
| Osteoporosis F1-Score | 0.8288 | **0.8448** |
| Osteoporosis Recall | 77.31% | **82.35%** |

![Test Accuracy Comparison](graphs/test_accuracy_comparison.png)

The hybrid architecture demonstrated a 1.37 percentage-point improvement in overall test accuracy and a 5.04 percentage-point improvement in osteoporosis recall.

However, osteopenia classification remained challenging, and the hybrid model did not improve every evaluation metric.

## Technical Contributions

- Implemented a custom hybrid CNN-fuzzy neural network using PyTorch.
- Developed a differentiable Gaussian fuzzy membership layer with trainable centers and standard deviations.
- Applied transfer learning and selective fine-tuning to pretrained VGG19 models.
- Addressed class imbalance using weighted cross-entropy loss.
- Conducted experiments involving feature projection dimensions, learning rates, training duration, and class-balancing strategies.
- Implemented validation-based model checkpointing.
- Developed timestamped experiment tracking using CSV files.
- Implemented multiclass evaluation using confusion matrices, precision, recall, and F1-scores.
- Applied Grad-CAM for model explainability and misclassification analysis.
- Automated performance visualization using Matplotlib.

## Technologies

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- OpenCV
- Grad-CAM
- NVIDIA CUDA

## Model Architecture

### Baseline VGG19

The baseline model uses VGG19 pretrained on ImageNet. The original output layer is replaced with a three-class classification layer.

Selected convolutional layers and classifier layers are fine-tuned on the knee X-ray dataset.

```mermaid
flowchart TD
    A["Knee X-ray: 224 x 224 x 3"] --> B["Pretrained VGG19 Features"]
    B --> C["Adaptive Average Pooling"]
    C --> D["Fully Connected Layers"]
    D --> E["4096-Dimensional Feature Vector"]
    E --> F["Linear Classifier: 4096 to 3"]
    F --> G["Classification Logits"]
```

### Hybrid CNN-Fuzzy Model

The hybrid architecture extends VGG19 by introducing a feature projection layer and a custom Gaussian fuzzy membership layer before the final classification network.

```mermaid
flowchart TD
    A["Knee X-ray: 224 x 224 x 3"] --> B["Pretrained VGG19 Features"]
    B --> C["Adaptive Average Pooling"]
    C --> D["4096-Dimensional Feature Vector"]
    D --> E["Feature Projection: 4096 to 12"]
    E --> F["Trainable Gaussian Fuzzy Layer"]
    F --> G["36 Membership Values"]
    G --> H["Fully Connected Layer: 36 to 12"]
    H --> I["ReLU and Dropout"]
    I --> J["Linear Classifier: 12 to 3"]
    J --> K["Classification Logits"]
```

### Gaussian Fuzzy Membership Layer

The custom fuzzy layer transforms projected CNN features into Gaussian membership values.

Each of the 12 projected features is associated with three trainable Gaussian membership functions, producing 36 membership values.

The membership function is defined as:

$$
\mu(x)=\exp\left(-\frac{(x-c)^2}{2\sigma^2}\right)
$$

Where:

- $x$ represents a projected CNN feature.
- $c$ represents a trainable Gaussian center.
- $\sigma$ represents a trainable positive standard deviation.
- $\mu(x)$ represents the resulting membership value.

A Softplus transformation ensures positive standard deviations. The fuzzy membership parameters are optimized through backpropagation alongside the trainable neural network parameters.

## Dataset

The project uses the Multi-Class Knee Osteoporosis X-Ray Dataset available on Kaggle.

[Download the dataset](https://www.kaggle.com/datasets/mohamedgobara/multi-class-knee-osteoporosis-x-ray-dataset)

The dataset contains approximately 1,900 knee X-ray images across three diagnostic categories.

### Dataset Attribution and Licensing

The Multi-Class Knee Osteoporosis X-Ray Dataset was made available on Kaggle by Mohamed Gobara.

- **Dataset:** [Multi-Class Knee Osteoporosis X-Ray Dataset](https://www.kaggle.com/datasets/mohamedgobara/multi-class-knee-osteoporosis-x-ray-dataset)
- **Declared Dataset License:** [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)
- **License Documentation:** [Dataset License](licenses/DATASET-LICENSE.txt)

The dataset is listed under the Apache License 2.0 on its Kaggle Data Card.

According to the dataset description, the images were collected from multiple sources. The licensing and ownership of individual source images have not been independently verified.

The full dataset is not redistributed in this repository. Users must obtain the dataset separately from its original Kaggle page and comply with applicable licensing requirements.

Grad-CAM visualizations generated by this project are modified representations of the original X-ray images created for academic analysis and model explainability.

The dataset license applies to the dataset material and does not automatically establish a license for the original source code developed for this project.

### Dataset Splitting

| Subset | Proportion |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

Images are split separately within each class using a fixed random seed of 42.

### Image Preprocessing

- RGB conversion
- Resizing to 224 x 224 pixels
- ImageNet normalization
- Random horizontal flipping during training
- Random rotation during training

The validation and test datasets do not use random augmentation.

## Experimental Methodology

Multiple baseline and hybrid model configurations were investigated during development.

Experiments explored:

- Learning rates
- Selective layer fine-tuning
- Class-balancing strategies
- Feature projection dimensions
- Batch normalization configurations
- Training duration

Training and validation metrics were recorded for each epoch, with timestamped identifiers distinguishing individual experimental runs.

Model checkpoints were saved whenever validation accuracy improved, preserving the best-performing epoch within each training run.

### Representative Training Configuration

| Hyperparameter | Baseline | Hybrid |
|---|---|---|
| Optimizer | Adam | Adam |
| Learning Rate | 0.00005 | 0.00005 |
| Batch Size | 16 | 16 |
| Training Loss | Weighted Cross-Entropy | Weighted Cross-Entropy |
| LR Scheduler | ReduceLROnPlateau | ReduceLROnPlateau |
| Scheduler Factor | 0.5 | 0.5 |
| Scheduler Patience | 2 | 2 |
| Training Epochs | 20 | 50 |
| Checkpoint Criterion | Validation Accuracy | Validation Accuracy |

These settings describe the training implementations retained in this repository. Multiple configurations were investigated during the original research.

## Performance Analysis

### Per-Class F1-Score

![Per-Class F1 Comparison](graphs/per_class_f1_comparison.png)

The hybrid model improved F1-scores for normal and osteoporosis classifications, while the baseline retained a slightly higher F1-score for osteopenia.

### Validation Accuracy

![Validation Accuracy](graphs/validation_accuracy_curve.png)

### Baseline Training and Validation Loss

![Baseline Loss Curve](graphs/cnn_loss_curve.png)

### Hybrid Training and Validation Loss

![Hybrid Loss Curve](graphs/hybrid_loss_curve.png)

The training curves represent selected historical experimental runs. They should not be interpreted as verified training histories of the exact checkpoints associated with every reported test result.

## Explainable AI: Grad-CAM

Gradient-weighted Class Activation Mapping (Grad-CAM) was implemented to investigate which image regions influenced model predictions.

Separate visualization scripts are provided for:

- Correct baseline classifications
- Incorrect baseline classifications
- Correct hybrid classifications
- Incorrect hybrid classifications

This analysis supports qualitative investigation of model behavior, attention regions, and classification errors.

Grad-CAM examples and their discussion were included in the original research paper.

Generated Grad-CAM image directories are excluded from version control. Users can generate their own visualizations locally using the provided scripts, dataset, and trained model checkpoints.

## Repository Structure

```text
Knee_Osteoporosis_Detection/
├── checkpoints/
│   └── .gitkeep
├── docs/
│   └── research_paper.pdf
├── graphs/
│   ├── test_accuracy_comparison.png
│   ├── per_class_f1_comparison.png
│   ├── validation_accuracy_curve.png
│   ├── cnn_loss_curve.png
│   └── hybrid_loss_curve.png
├── licenses/
│   └── DATASET-LICENSE.txt
├── results/
│   ├── training_results.csv
│   └── test_results.csv
├── scripts/
│   ├── check_split.py
│   ├── inspect_dataset.py
│   ├── split_dataset.py
│   ├── train_baseline_vgg19.py
│   ├── train_hybrid_vgg19.py
│   ├── evaluate_vgg19_on_test.py
│   ├── evaluate_hybrid_on_test.py
│   ├── gradcam_baseline_vgg19.py
│   ├── gradcam_baseline_vgg19_incorrect.py
│   ├── gradcam_hybrid_vgg19.py
│   ├── gradcam_hybrid_vgg19_incorrect.py
│   └── plot_project_results.py
├── .gitignore
├── requirements.txt
├── requirements-original.txt
└── README.md
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/waskaz75/Knee-Osteoporosis-Detection.git
cd Knee-Osteoporosis-Detection
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Install PyTorch

Install PyTorch and Torchvision using the appropriate configuration for your operating system and hardware.

Refer to the official [PyTorch installation guide](https://pytorch.org/get-started/locally/).

The original development environment used:

- PyTorch 2.11.0
- Torchvision 0.26.0
- CUDA 12.8

### 4. Install Remaining Dependencies

```bash
pip install -r requirements.txt
```

The original development environment's complete dependency list is preserved in `requirements-original.txt` for reference.

A CUDA-compatible GPU is recommended for training. CPU execution is supported but may require significantly more time.

## Usage

Run the following commands from the project root directory.

**Important:** The CSV files included in the results directory preserve historical experimental results from the original research project. Back up these files before conducting new experiments, as training and evaluation scripts append additional results to them.

### 1. Prepare the Dataset

Download and extract the dataset into the following directory structure:

```text
raw_dataset/
├── Normal/
├── Osteopenia/
└── Osteoporosis/
```

### 2. Split the Dataset

```bash
python scripts/split_dataset.py
```

This generates training, validation, and test directories.

Optional dataset verification:

```bash
python scripts/inspect_dataset.py
python scripts/check_split.py
```

### 3. Train the Models

Train the baseline VGG19 model:

```bash
python scripts/train_baseline_vgg19.py
```

Train the hybrid CNN-fuzzy model:

```bash
python scripts/train_hybrid_vgg19.py
```

Training generates model checkpoints and records experimental metrics in the results directory.

**Note:** Training may overwrite existing checkpoints with the same filename.

### 4. Evaluate the Models

After training, evaluate the saved checkpoints on the test dataset:

```bash
python scripts/evaluate_vgg19_on_test.py
python scripts/evaluate_hybrid_on_test.py
```

Evaluation produces:

- Test accuracy
- Test loss
- Confusion matrices
- Per-class precision
- Per-class recall
- Per-class F1-scores

Results are appended to `results/test_results.csv`.

### 5. Generate Performance Graphs

```bash
python scripts/plot_project_results.py
```

Historical performance graphs can be generated directly from the included CSV files without downloading the dataset or training the models.

If new experimental results have been appended, the generated graphs may reflect newer experimental runs rather than the original research results.

### 6. Generate Grad-CAM Visualizations

Trained model checkpoints are required.

Baseline:

```bash
python scripts/gradcam_baseline_vgg19.py
python scripts/gradcam_baseline_vgg19_incorrect.py
```

Hybrid:

```bash
python scripts/gradcam_hybrid_vgg19.py
python scripts/gradcam_hybrid_vgg19_incorrect.py
```

The scripts automatically create output directories containing the generated Grad-CAM visualizations.

## Research Paper

The original IEEE-formatted academic research paper provides additional details regarding the methodology, related work, experimental results, confusion matrices, and Grad-CAM analysis.

**Paper Title:** Hybrid Convolutional Neural Network-Fuzzy System Detection of Osteopenia and Osteoporosis with Grad-CAM Explainability

[Read the Research Paper](docs/research_paper.pdf)

This paper was completed as part of an academic research project at Georgia State University during Spring 2026.

## Reproducibility

This repository preserves the source code and historical experimental results from the original Spring 2026 research project.

The original trained model checkpoints are not included. New checkpoints can be generated using the provided training scripts.

Historical hybrid experiment labels contain an inconsistency between the recorded model name and checkpoint filename. Consequently, the exact checkpoint associated with the reported hybrid test accuracy has not been independently reverified.

The reported results are preserved as historical experimental findings rather than guaranteed outcomes of a new training run.

The original development environment is documented for reference. Compatibility with newly installed dependency versions and different hardware configurations has not been independently verified.

## Limitations and Future Work

- Relatively limited medical imaging dataset.
- Class imbalance, particularly for osteopenia.
- Different training budgets across experimental configurations.
- No external clinical validation.
- Potential sensitivity to dataset composition and training initialization.
- Further controlled experiments are needed to isolate the contribution of the fuzzy membership layer.

Future work could investigate alternative CNN backbones, additional fuzzy membership configurations, controlled ablation studies, larger datasets, and external validation.

## Disclaimer

This project was developed for academic research and educational purposes. It is not a clinically validated diagnostic system and should not be used as a substitute for professional medical evaluation.

## Author

**Waseem Kazali**

Georgia State University

[GitHub Profile](https://github.com/waskaz75)
