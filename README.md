🔬 Deep Learning–Based Polyp Segmentation in Colonoscopy Images

## Overview

This project implements a state-of-the-art pipeline for automatic polyp segmentation in colonoscopy images. Accurate segmentation is vital for early colorectal cancer detection, assisting clinicans by highlighting suspicious regions in real-time.

We provide implementations of **U-Net** and **Attention U-Net**, optimized for medical imaging datasets like **Kvasir-SEG** and **CVC-ClinicDB**.

## 🧠 Why This Works (Theoretical Foundation)

### 1. U-Net Architecture
The core of this project is the U-Net architecture. Unlike standard CNNs, U-Net uses a "U" shape with symmetric **Encoder** (contraction) and **Decoder** (expansion) paths.
- **Skip Connections**: This is the "magic" of U-Net. Low-level spatial information from the encoder is concatenated with the high-level semantic features in the decoder. This allows the model to precisely localize polyp boundaries that might be lost during pooling.

### 2. Attention Mechanism (Attention U-Net)
Standard U-Net can struggle with noisy backgrounds or small polyps. Our **Attention U-Net** implementation adds **Soft Attention Blocks** to the skip connections.
- **Focus**: The attention block uses a gating signal from the deeper layer to highlight relevant spatial features in the skip connection.
- **Suppression**: It suppresses activations in irrelevant regions (like shadows or specular reflections), effectively reducing false positives.

### 3. CLAHE Preprocessing
Medical images often suffer from varying illumination. We apply **Contrast Limited Adaptive Histogram Equalization (CLAHE)**.
- **Mechanism**: It enhances contrast locally across different segments of the image.
- **Why?**: Polyps often have similar color profiles to healthy tissue. CLAHE exaggerates the local texture differences, making the "edges" more visible to the neural network.

### 4. Hybrid Loss (BCEDice)
Training uses a combination of **Binary Cross Entropy (BCE)** and **Dice Loss**.
- **Stabilization**: BCE provides a smooth gradient for pixel-level classification.
- **Overlap Optimization**: Dice Loss directly optimizes the overlap ratio, which is crucial for handling class imbalance (polyps are small compared to the total image area).

## 📂 Repository Structure

```text
├── data/
│   ├── raw/             # Raw dataset downloads (CVC, Kvasir)
│   └── processed/       # Merged and organized train/val splits
├── models/
│   ├── unet.py          # Baseline U-Net
│   └── attention_unet.py # Attention U-Net
├── training/
│   ├── train.py         # Mixed-precision training core
│   └── evaluate.py      # Multi-metric evaluation (Dice, IoU, Hausdorff)
├── utils/
│   ├── prepare_data.py  # Multi-dataset splitting utility
│   ├── loss.py          # Hybrid loss implementation
│   ├── metrics.py       # Scipy-based Hausdorff Distance
│   ├── transforms.py    # CLAHE & Augmentations
│   └── visualize.py     # Results plotting
└── main.py              # Entry point with Config class
```

## 🚀 Getting Started

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Prepare Data
The system supports **automatic merging** of CVC-ClinicDB and Kvasir-SEG.
```bash
python utils/prepare_data.py
```
This script will cross-link datasets and create a balanced training pool in `data/processed`.

### 3. Training
Configurations are managed via the `Config` class in `main.py`.
```bash
python main.py
```
- **Best Model**: The script automatically tracks the best validation Dice score and saves it as `best_model.pth.tar`.

## 📊 Evaluation Metrics

- **Dice Coefficient**: Focal overlap metric.
- **IoU (Jaccard Index)**: Conservative overlap metric.
- **Hausdorff Distance (HD)**: Measures the maximum boundary error. A lower HD indicates better shape preservation and fewer clinical "false positive" hallucinations far from the lesion.

## 🏥 Clinical Significance
This project is designed to address the **"Missed Polyp"** problem in clinical gastroenterology. 
- **CADe (Detection)**: High-recall segmentations act as a real-time second observer, potentially increasing the **Adenoma Detection Rate (ADR)**.
- **Surface Integrity**: By optimizing for **Hausdorff Distance**, we ensure the model doesn't just "overlap" pixels but respects the biological boundaries of lesions, crucial for surgical planning.
- **Resect & Discard**: Precise characterization supports strategies that reduce unnecessary biopsies, lowering patient risk and healthcare costs.

## ⚔️ Competitive Analysis (GitHub Comparison)
How this project compares to other popular implementations:

| Feature | Basic U-Net Repos | SOTA Repos (PraNet/HarDNet) | **This Project** |
| :--- | :--- | :--- | :--- |
| **Model** | Simple U-Net | Custom Backbones (Fast) | **Attention U-Net** (Interpretable) |
| **Loss** | BCE Only | Multi-scale Loss | **Hybrid BCEDice** (Balanced) |
| **Metrics** | Dice / IoU | Speed-focused | **Dice + IoU + Hausdorff** (Rigorous) |
| **Data** | Single Dataset | Hardcoded Paths | **Auto-Merging Multi-Dataset** |
| **Reliability** | No tracking | Best-model check | **Config-driven Best-Model Tracking** |

## 🛠 Tech Stack

- **PyTorch**: Deep learning framework.
- **OpenCV**: Image preprocessing (CLAHE).
- **Tqdm**: Progress monitoring.

## 📌 Motivation
This project is designed for researchers looking to understand the interplay between classical image processing (CLAHE) and modern deep learning architectures in the context of medical diagnostics.