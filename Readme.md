# Hybrid Autoencoder–CNN Framework for Wafer Defect Detection and Classification

This repository contains the **research paper** and **evaluation notebooks** for a hybrid deep learning framework that combines an **Autoencoder** with **Convolutional Neural Networks (CNNs)** to detect and classify semiconductor wafer defects.  
The models are evaluated using the **WM-811K wafer map dataset**, focusing on improving accuracy, robustness, and automation in VLSI manufacturing defect analysis.

---

## 🧠 Project Overview

Traditional rule-based and classical ML methods for wafer defect detection face challenges such as:
- Highly imbalanced data distributions  
- Overlapping or mixed defect patterns  
- Noise sensitivity and limited generalization  

This work explores **two hybrid deep learning pipelines** that integrate **unsupervised anomaly detection** using an Autoencoder with **supervised defect classification** using CNNs (EfficientNetB0).  
The evaluation notebooks demonstrate the performance of both hybrid models, while training was conducted separately (training notebooks are not included in this repository).

---


- **AE_8ClassCNN_Evaluation.ipynb**  
  Evaluates a **single-stage hybrid model** consisting of:
  - Autoencoder for anomaly detection  
  - CNN classifier (EfficientNetB0) for **8-class classification**  
    *(7 defect categories + 1 non-defective)*  

- **AE_Binary_7ClassCNN_Evaluation.ipynb**  
  Evaluates a **two-stage hybrid model** consisting of:
  - Autoencoder for anomaly filtering  
  - Binary CNN for defective vs non-defective classification  
  - Secondary CNN for **7-class defect type classification** among defective wafers  

- **BVLSI_Project_Conference_Paper.pdf**  
  The original research paper presenting the full methodology, dataset details, experiments, and comparative results.

---

## 📊 Dataset

**WM-811K Wafer Map Dataset**  
A publicly available dataset containing die-level pass/fail data from semiconductor manufacturing.

- ~811,000 wafer maps  
- 9 major defect categories:  
  `Center`, `Donut`, `Edge-Loc`, `Edge-Ring`, `Local`, `Random`, `Scratch`, `Near-Full`, `None` (non-defective)
- ~85% non-defective samples (highly imbalanced)
- Preprocessing steps:
  - Grayscale normalization to [0,1]  
  - Resizing to 128×128  
  - Augmentation (rotation, flipping, scaling)

Dataset link:  
[WM-811K on Kaggle](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map)

---

## ⚙️ Model Architectures

### 1. Autoencoder (AE)
- Learns reconstruction of normal wafer structures  
- Detects anomalies via **Mean Squared Error (MSE)**  
- Reconstruction error threshold determined empirically  
- Used for filtering rare patterns (e.g., *Near-Full*)  

### 2. CNN Classifiers (EfficientNetB0)
- **8-Class CNN:** 7 defect types + non-defective  
- **Binary CNN:** defective vs non-defective  
- **7-Class CNN:** defect type classification  
- Activation: ReLU  
- Optimizer: Adam (lr = 0.001)  
- Loss: Categorical Cross-Entropy  
- Regularization: Dropout + Early Stopping  

---

## 🧩 Model Pipelines

### **Pipeline 1 – AE + 8-Class CNN**
**Single-stage hybrid model:**
1. Autoencoder filters anomalies based on reconstruction error  
2. CNN classifies wafer maps into 8 categories  
   *(7 defect types + non-defective)*  

**Notebook:** `AE_8ClassCNN_Evaluation.ipynb`

---

### **Pipeline 2 – AE + Binary CNN + 7-Class CNN**
**Two-stage hierarchical model:**
1. Autoencoder identifies anomalous wafers  
2. Binary CNN classifies wafers as defective or non-defective  
3. Defective wafers are passed to a 7-class CNN for detailed classification  

**Notebook:** `AE_Binary_7ClassCNN_Evaluation.ipynb`

---

## 📈 Evaluation Metrics

Each notebook computes:
- **Accuracy**  
- **Precision**  
- **Recall**  
- **F1-score**  
- **Confusion Matrix**

Training was performed separately using balanced subsets of WM-811K.  
These notebooks focus on **model evaluation**, **result comparison**, and **performance visualization** (e.g., loss curves, accuracy curves).

---

## ✅ Key Results (from the research paper)

| Model | Accuracy | F1-Score | Description |
|--------|-----------|----------|--------------|
| Autoencoder (Anomaly Detection) | 0.99 | 0.99 | Excellent separation of anomalies |
| AE + 8-Class CNN | 91.78% | 0.9173 | Single-stage hybrid classification |
| AE + Binary + 7-Class CNN | 91.29% | 0.913 | Two-stage hierarchical classification |

Both pipelines improved detection reliability, reduced false positives, and handled overlapping defects effectively.

---



