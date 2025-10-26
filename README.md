# 🐶🐱 Dog vs Cat Image Classification — MLP vs CNN Comparison

## 🧠 Project Overview
This project explores and compares two deep learning architectures — a **Multilayer Perceptron (MLP)** and a **Convolutional Neural Network (CNN)** — for **binary image classification** of cats and dogs.  
The focus is on understanding the impact of architecture choice, hyperparameter tuning, and regularization techniques on model performance and overfitting.

Both models were implemented using **TensorFlow / Keras**, trained on an image dataset of cats and dogs, and evaluated based on accuracy and loss trends.

---

## 🧩 Model Architectures

### 🔹 MLP (Multilayer Perceptron)
- Input: Flattened 150×150×3 image tensor  
- Hidden Layers: Dense(512, ReLU) → Dense(256, ReLU)  
- Output Layer: Dense(1, Sigmoid)  
- Limitations: Loses spatial structure of the image, leading to weaker feature extraction

### 🔹 CNN (Convolutional Neural Network)
- Conv2D(32, 3×3, ReLU) → MaxPooling  
- Conv2D(64, 3×3, ReLU) → MaxPooling  
- Conv2D(128, 3×3, ReLU) → MaxPooling  
- Flatten → Dense(512, ReLU) → Dense(1, Sigmoid)  
- Strength: Preserves spatial patterns, enabling better feature learning

---

## ⚙️ Data Preprocessing
Both models use the same preprocessing pipeline via `ImageDataGenerator`:
- Resized all images to **150×150**
- Normalized pixel values with `rescale=1./255`
- Split dataset into **80% training** and **20% validation**

For the improved CNN version:
- Applied **Data Augmentation** (rotation, width/height shift, zoom, horizontal flip)
- Increased batch size and adjusted learning rate for smoother convergence

---

## 🔬 Regularization & Improvements

### CNN Enhancements:
- **Data Augmentation** for diversity  
- **Learning Rate decay** (lower LR = better convergence stability)  
- **Increased batch size** → improved generalization  
- **Reduced Overfitting** via dropout and early stopping  

### MLP Enhancements:
- Added **Batch Normalization**  
- Applied **L2 Regularization** and **Dropout**  
- Increased hidden layer capacity  
- Implemented **EarlyStopping** callback  

---

## 📊 Results & Analysis

| Model | Training Accuracy | Validation Accuracy | Overfitting | Notes |
|:------|:------------------:|:-------------------:|:------------:|:------|
| **MLP (Initial)** | ~57% | ~50% | ❌ Underfitting | Fails to capture spatial features |
| **CNN (Initial)** | ~99% | ~94% → 83% | ⚠️ Overfitting | Strong learning but unstable |
| **MLP (Improved)** | 55–71% | 62–65% | ⚠️ Slight | Limited by architecture |
| **CNN (Improved)** | 58→83% | 72→82% | ✅ Controlled | Stable and smooth learning curve |

**Key Insight:**  
CNN significantly outperforms MLP on image data due to its ability to preserve spatial hierarchies and automatically extract relevant visual features.

---

## 🚀 How to Run

### Requirements
```bash
pip install tensorflow matplotlib numpy
