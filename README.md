# 🔍 Gravitational Lens Classification (Multi-Class CNN)

## 📌 Overview

This project focuses on solving a **multi-class image classification problem** involving gravitational lensing data. The goal is to classify astronomical images into three categories:

* **No Substructure**
* **Subhalo**
* **Vortex**

We implemented a **lightweight Convolutional Neural Network (CNN)** to efficiently train and evaluate the model under limited computational resources (CPU-only environment).

---

## 🚀 Motivation

In real-world scientific applications like astrophysics, detecting substructures in gravitational lensing images is crucial for understanding dark matter distribution.

However:

* Large datasets
* Heavy models (ResNet, EfficientNet)
* GPU requirements

…make it difficult to experiment quickly.

👉 Therefore, we designed a **simple, fast, and effective pipeline** that works even without GPU support.

---

## 🧠 Approach

### 1. Data Pipeline

* Custom `Dataset` class (`LensDataset`)
* Supports:

  * `.png`, `.jpg`, `.tiff`, `.npy`
* Automatic normalization and preprocessing
* Data augmentation:

  * Random crops
  * Flips
  * Rotation
  * Color jitter
  * Gaussian noise

---

### 2. Model Architecture

We implemented a **Simple CNN**:

* 3 Convolutional layers
* ReLU activations
* MaxPooling layers
* Adaptive Average Pooling (to handle dynamic input sizes)
* Fully connected classifier

This design ensures:

* ✅ Stability (no shape mismatch issues)
* ✅ Fast training on CPU
* ✅ Minimal memory usage

---

### 3. Training Strategy

* Loss Function: CrossEntropyLoss
* Optimizer: Adam
* Batch Size: 8 (optimized for CPU)
* Epochs: 1 (fast training mode for demonstration)
* Dataset Subsampling:

  * First 50 training batches
  * First 20 validation batches

👉 This allows quick experimentation while maintaining pipeline correctness.

---

## ⚙️ Project Structure

```
project/
│
├── dataset.py        # Data loading & augmentation
├── main.py           # Training script
├── utils.py          # Seed & device utilities
├── outputs/
│   └── model.pth     # Saved trained model
├── notebooks/
│   └── inference.ipynb
```

---

## ▶️ How to Run

### 1. Install Dependencies

```
pip install torch torchvision numpy matplotlib scikit-learn pillow
```

---

### 2. Train the Model

```
python main.py
```

Output:

```
Epoch 1 | Loss: X.XXXX | Val Acc: X.XXXX
```

Model will be saved at:

```
outputs/model.pth
```

---

### 3. Run Inference / Evaluation

In notebook or script:

```python
from main import SimpleCNN
import torch

model = SimpleCNN(3)
model.load_state_dict(torch.load("outputs/model.pth", map_location="cpu"))
model.eval()
```

---

## 📊 Evaluation Metrics

We evaluated the model using:

* Accuracy
* Multi-class ROC Curve
* AUC Score (per class)

### ROC Curve

* One-vs-Rest strategy
* Probability outputs via Softmax
* Class-wise AUC computation

---

## ⚠️ Challenges Faced

### 1. Shape Mismatch Errors

* Fixed using **AdaptiveAvgPool2d**
* Removed dependency on fixed feature size

---

### 2. CPU Constraints

* Training large dataset was slow
* Solution:

  * Batch limiting using `islice`
  * Reduced batch size

---

### 3. Model Loading Issues

* Architecture mismatch caused errors
* Fixed by:

  * Saving and loading consistent model definition

---

### 4. Device Errors (CPU vs GPU)

* Tensor mismatch errors
* Fixed by explicitly controlling `.to(device)`

---

## ✅ Results

* Model successfully trains and evaluates
* Produces valid predictions and probability scores
* ROC curves generated for all classes

⚠️ Note:
Due to CPU-only training and reduced dataset usage, results are **demonstrative**, not optimized for maximum accuracy.

---

## 🔮 Future Improvements

* Use pretrained models (ResNet / EfficientNet)
* Train on full dataset with GPU
* Hyperparameter tuning
* Class imbalance handling
* Advanced augmentations
* Deployment as API or web app

---

## 🏁 Conclusion

This project demonstrates a **complete deep learning pipeline**:

* Data preprocessing
* Model design
* Training
* Evaluation
* Visualization

All achieved under **limited computational resources**, making it practical and reproducible.

---

## 👨‍💻 Author

Piyush Kumar
Computer Science & Data Science Student

---

## 📌 Note

This project is optimized for:

* Quick experimentation
* Educational purposes
* CPU-based environments

For production-level performance, GPU training is recommended.
