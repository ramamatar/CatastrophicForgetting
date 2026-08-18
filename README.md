# Mitigating Catastrophic Forgetting in Continual Learning
### A Hybrid Framework combining Elastic Weight Consolidation (EWC), Generative Replay (GR), and Contrastive Representation Alignment (CRA)

[![Python 3.8+](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

##  Overview

**Catastrophic Forgetting** is a critical challenge in artificial neural networks where learning a new task causes the model to abruptly forget knowledge acquired from previous tasks. 

This repository implements a novel, hybrid continual learning architecture designed to tackle catastrophic forgetting by uniting three state-of-the-art strategies:

1. **Elastic Weight Consolidation (EWC)** *(Regularization-based)*: Protects parameters critical to previous tasks using the Fisher Information Matrix (FIM).
2. **Generative Replay (GR)** *(Replay-based)*: Trains a generative model (VAE/GAN) alongside the main classifier to synthesize pseudo-samples of past tasks during new task training.
3. **Contrastive Representation Alignment (CRA)** *(Representation-based)*: Employs supervised contrastive loss in a projection latent space to prevent representation overlap between task domains.

---

##  Architecture & Strategy Integration

```
[ Task 1 Data (MNIST) ] ──────► [ Train Classifier + Train VAE ] ──► [ Compute Fisher Info (FIM) ]
                                                                                │
                                                                                ▼
[ Task 2 Data (CIFAR-10) ] ─┐                                         [ Hybrid Loss Engine ]
                            ├─► [ Mixed Batch ] ──► [ Backbone ] ──►  ├─ CrossEntropy(CIFAR-10)
[ Synthesized Task 1 ]  ────┘                        │                ├─ Lambda_EWC * L_EWC
  (Generated via VAE)                                └─ Projection ─► └─ Lambda_CRA * L_CRA
                                                         Head
```

### 1. Data Harmonization (Input Mismatch Resolution)
To enable a unified backbone model to process structurally disparate datasets (e.g., Task 1: MNIST `28x28x1` vs. Task 2: CIFAR-10 `32x32x3`):
- **Spatial Resizing / Padding**: MNIST images are padded to $32 \times 32$.
- **Channel Replication**: Grayscale single-channel images are duplicated across 3 channels to match $RGB$ tensor formats.

### 2. Loss Formulation
When learning Task 2, the total objective function minimized by the model is:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}}(\mathbf{X}_{\text{real}}, \mathbf{X}_{\text{fake}}) + \frac{\lambda_{\text{EWC}}}{2} \sum_{i} F_{i} (\theta_i - \theta_{i, \text{old}})^2 + \lambda_{\text{CRA}} \mathcal{L}_{\text{Contrastive}}$$

Where:
- $\mathcal{L}_{\text{CE}}$ is Cross-Entropy loss over the combined real (CIFAR-10) and generated (MNIST) batches.
- $F_i$ is the Fisher Information diagonal parameter for weight $\theta_i$.
- $\mathcal{L}_{\text{Contrastive}}$ is Supervised Contrastive Loss computed on latent projections.

---

## 📁 Repository Structure

```
CatastrophicForgetting/
├── data/                    # Dataset loaders and transforms
│   ├── dataloader.py        # Preprocessing, padding, & channel matching
├── models/                  # Neural Network Architectures
│   ├── backbone.py          # Feature extractor (CNN / ResNet-18)
│   ├── generator.py         # Variational Autoencoder (VAE) for Generative Replay
│   ├── ewc.py               # Fisher Information Matrix calculation & penalty
│   └── cra.py               # Projection head & Supervised Contrastive Loss
├── utils/                   # Evaluation & visualization utilities
│   ├── metrics.py           # Implementation of AR and AF metrics
│   └── visualization.py     # Latent space & accuracy plotting scripts
├── train.py                 # Main training pipeline
├── evaluate.py              # Evaluation script
├── requirements.txt         # Dependencies
└── README.md
```

---

##  Getting Started

### Prerequisites
Make sure you have Python 3.8+ and a CUDA-enabled GPU installed.

```bash
# Clone the repository
git clone https://github.com/ramamatar/CatastrophicForgetting.git
cd CatastrophicForgetting

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

##  Usage

### 1. Run Baseline (Naive Fine-Tuning)
To establish the **Lower Bound** by demonstrating catastrophic forgetting without any mitigation strategy:

```bash
python train.py --strategy naive --epochs 10
```

### 2. Run Hybrid Continual Learning (EWC + GR + CRA)
Train Task 1 (MNIST), train the VAE, compute the FIM, and sequentially train Task 2 (CIFAR-10) with all protective strategies active:

```bash
python train.py --strategy hybrid --lambda_ewc 5000 --lambda_cra 0.1 --epochs 15
```

### Options & Arguments
| Parameter | Default | Description |
| :--- | :--- | :--- |
| `--strategy` | `hybrid` | Strategy choice: `naive`, `ewc`, `replay`, `cra`, or `hybrid` |
| `--lambda_ewc` | `5000.0` | Regularization coefficient for EWC weight protection |
| `--lambda_cra` | `0.1` | Loss weight multiplier for Contrastive Alignment |
| `--batch_size` | `64` | Batch size for training data loaders |
| `--lr` | `1e-3` | Learning rate for the Adam optimizer |

---

##  Evaluation & Metrics

The repository measures model performance using standard Continual Learning metrics:

1. **Accuracy Retention ($AR$):**
   Measuring accuracy retention on Task $k$ after sequential learning.
   $$AR = A_{k, \text{after}} - A_{k, \text{before}}$$

2. **Average Forgetting ($AF$):**
   Quantifying average performance degradation across all previous tasks.
   $$AF_k = \frac{1}{k-1} \sum_{j=1}^{k-1} (A_{j, \text{initial}} - A_{j, \text{current}})$$

---

##  Expected Results Comparison

| Strategy | Task 1 (MNIST) Acc | Task 2 (CIFAR-10) Acc | Average Forgetting ($AF$) ↓ |
| :--- | :---: | :---: | :---: |
| **Naive Fine-Tuning** | ~22.5% | ~68.4% | ~75.5% (High) |
| **EWC Only** | ~72.0% | ~63.1% | ~26.0% |
| **EWC + Generative Replay** | ~88.4% | ~65.2% | ~9.6% |
| **Hybrid (EWC + GR + CRA)** | **~94.1%** | **~67.8%** | **~3.9% (Lowest)** |

---

##  License

Distributed under the MIT License. See `LICENSE` for more information
