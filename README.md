# 🧠 Brain Tumor Detection using Deep Learning

A deep learning project for binary classification of brain MRI images to detect the presence of tumors using transfer learning with VGG16 architecture.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 📋 Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Key Features](#key-features)
- [Dependencies](#dependencies)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

This project implements a binary classification system to detect brain tumors from MRI scans using deep learning. The model achieves **98.67% training accuracy**, **97.83% validation accuracy**, and **96.67% test accuracy** through transfer learning with a fine-tuned VGG16 architecture.

### Key Highlights
- 🔬 **High Accuracy**: 96.67% test accuracy
- 🚀 **Transfer Learning**: Fine-tuned VGG16 with Block 5 trainable
- 📊 **Data Augmentation**: Extensive augmentation for robust training
- 🖼️ **Smart Preprocessing**: Automated brain region cropping
- ⚡ **Optimized Training**: Differential learning rates and early stopping

## 📊 Dataset

The project uses the [Brain Tumor Detection Dataset](https://www.kaggle.com/datasets/brain-tumor) from Kaggle containing MRI images categorized into two classes:
- **YES**: Images with brain tumors
- **NO**: Images without brain tumors

### Data Split
```
Test: First 300
Train: Next 80%
Validation: Rest 
```

### Preprocessing Pipeline
1. **Brain Region Extraction**: Automated contour detection and cropping
2. **Image Resizing**: All images resized to 224×224 pixels
3. **Normalization**: ImageNet mean and standard deviation
4. **Augmentation**: Applied during training (rotation, flips, affine transforms, color jitter)

## 🏗️ Model Architecture

### Base Model: VGG16 (Pretrained on ImageNet)

**Architecture Configuration:**
- **Blocks 1-4**: Frozen (feature extraction)
- **Block 5**: Trainable (fine-tuning)
- **Custom Classifier Head**:
  ```
  Flatten
  → BatchNorm1d(25088)
  → Linear(25088 → 256)
  → BatchNorm1d(256)
  → ReLU + Dropout(0.5)
  → Linear(256 → 1)
  → Sigmoid (Binary Classification)
  ```

### Training Configuration
- **Loss Function**: Binary Cross-Entropy with Logits
- **Optimizer**: Adam with differential learning rates
  - Block 5: 1e-5
  - Classifier: 2e-4
- **Scheduler**: ReduceLROnPlateau (patience=3, factor=0.5)
- **Early Stopping**: Patience=6, mode='max'
- **Batch Size**: 32
- **Image Size**: 224×224×3

## 📈 Results

### Performance Metrics

| Metric | Score |
|--------|-------|
| **Training Accuracy** | 98.67% |
| **Validation Accuracy** | 97.83% |
| **Test Accuracy** | 96.67% |
| **ROC-AUC Score** | ~0.9923 |
| **Sensitivity (Recall)** | ~97%+ |
| **Specificity** | ~96%+ |
| **Precision** | ~97%+ |
| **F1-Score** | ~0.97+ |

### Training History

Training and validation metrics over epochs showing excellent convergence and minimal overfitting:

![Training History](results/training_history.png)

### Confusion Matrix - Test Set

The confusion matrix demonstrates strong classification performance with minimal false positives and false negatives:

![Confusion Matrix](results/confusion_matrix_test.png)

### ROC Curve

ROC-AUC score demonstrates excellent model discrimination ability:

![ROC Curve](results/roc_curve.png)

### Sample Predictions

Visual examples of model predictions on test set images:

![Sample Predictions](results/sample_predictions.png)

## 🚀 Installation

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (recommended)

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/toastmaster-Pritam/brain-tumor-detection.git
cd brain-tumor-detection
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Download dataset**
- Download from [Kaggle Brain Tumor Dataset](https://www.kaggle.com/datasets/toastmasterpritam/brain-tumor)
- Extract to `./data/brain-tumor/`

## 💻 Usage

### Training the Model

```python
# Run the main training script
python train.py

# Or use Jupyter notebook
jupyter notebook brain_tumor_detection.ipynb
```

### Making Predictions

```python
import torch
from PIL import Image
from torchvision import transforms

# Load trained model
model = VGG16Binary(base_vgg)
checkpoint = torch.load('vgg16_brain_tumor_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Prepare image
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                       std=[0.229, 0.224, 0.225])
])

# Predict
image = Image.open('path/to/mri_scan.jpg')
image_tensor = transform(image).unsqueeze(0)

with torch.no_grad():
    output = model(image_tensor)
    probability = torch.sigmoid(output).item()
    prediction = "TUMOR DETECTED" if probability > 0.5 else "NO TUMOR"
    
print(f"Prediction: {prediction} (Confidence: {probability*100:.2f}%)")
```

## 📁 Project Structure

```
brain-tumor-detection/
│
├── data/
│   └── Brain_Tumor_Detection/    # Raw dataset
│
├── notebooks/
│   └── brain_tumor_detection.ipynb
│
├── models/
│   └── vgg16_brain_tumor_model.pth
│
├── src/
│   ├── preprocessing.py          # Image preprocessing utilities
│   ├── model.py                  # Model architecture
│   ├── train.py                  # Training script
│   └── evaluate.py               # Evaluation utilities
│
├── results/
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── training_history.png
│
├── requirements.txt
├── README.md
```

## ✨ Key Features

### 1. **Intelligent Preprocessing**
- Automated brain region detection using contour analysis
- Gaussian blur and thresholding for noise reduction
- Erosion and dilation for better contour extraction

### 2. **Advanced Data Augmentation**
- Random rotation (±15°)
- Horizontal and vertical flips
- Random affine transformations
- Color jitter (brightness, contrast, saturation)

### 3. **Transfer Learning Strategy**
- Leverages ImageNet pre-trained weights
- Fine-tunes top convolutional block (Block 5)
- Custom classifier head optimized for binary classification

### 4. **Training Optimizations**
- Differential learning rates for different layers
- Learning rate scheduling with ReduceLROnPlateau
- Early stopping to prevent overfitting
- Mixed precision training support (if using GPU)

### 5. **Comprehensive Evaluation**
- Confusion matrix analysis
- ROC-AUC score calculation
- Precision, Recall, F1-Score metrics
- Sensitivity and Specificity reporting

## 📦 Dependencies

```
torch>=2.0.0
torchvision>=0.15.0
opencv-python>=4.8.0
imutils>=0.5.4
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.3.0
Pillow>=10.0.0
tqdm>=4.65.0
```

## 🔬 Future Improvements

- [ ] Implement Grad-CAM for visualization
- [ ] Add multi-class tumor classification (glioma, meningioma, pituitary)
- [ ] Experiment with other architectures (ResNet, EfficientNet, Vision Transformers)
- [ ] Deploy as web application using Flask/FastAPI
- [ ] Create Docker container for easy deployment
- [ ] Add model explainability features
- [ ] Implement ensemble methods for improved accuracy

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 🙏 Acknowledgments

- Dataset: [Kaggle Brain Tumor Detection Dataset](https://www.kaggle.com/datasets/toastmasterpritam/brain-tumor)
- Pre-trained Model: VGG16 from PyTorch's torchvision
- Inspiration: Medical AI research community

---

⭐ If you find this project useful, please consider giving it a star!

**Disclaimer**: This project is for educational and research purposes only. It should not be used as a substitute for professional medical diagnosis.