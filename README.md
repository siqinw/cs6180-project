# VAE Anomaly Detection on MNIST  
CS6180 — Generative AI — Final Project  
Author: **Siqin Wang**

---

## 📘 Overview

This project implements a **Variational Autoencoder (VAE)** for unsupervised **anomaly detection** on MNIST.  
The model is trained exclusively on digits **0–8** (normal data) and evaluated on digit **9** (treated as anomalies).

The goals of this project are to:

- Understand how VAEs behave under anomaly detection settings  
- Evaluate the impact of **latent dimensionality**  
- Study the effect of **KL regularization via β-VAE**  
- Compare against classical baselines (**Autoencoder**, **PCA**)  
- Analyze reconstruction, ELBO, and latent prior likelihood as anomaly scores  

The repository contains the full training code, experiments, results, and final report.

---

## 🚀 Features

- PyTorch implementation of **VAE** and **β-VAE**  
- Autoencoder and PCA **baselines**  
- GPU-compatible training (when available)  
- Reproducible experiments (fixed seeds)  
- ROC-AUC evaluation for multiple anomaly scores  
- Latent dimension sweep: `{2, 4, 16, 32}`  
- β-VAE sweep: `{0.5, 1, 2, 4}`  

---

## 🗂 Repository Structure

```text
cs6180-project/
│
├── code/
│   ├── train.py               # Main experiment runner (baseline + sweeps)
│   ├── vae.py                 # VAE model definition
│   ├── ae.py                  # Autoencoder baseline
│   ├── utils.py               # Data loading, scoring, metrics
│   ├── requirements.txt
│   └── README.md              # This file
│
├── results/                   # Saved plots, tables, AUC outputs
│
├── report/
│   ├── final_report.tex       # Full LaTeX report
│   ├── final_report.pdf
│
└── .gitignore

---

## 📥 Dataset Setup (IMPORTANT)
MNIST may fail to download automatically on macOS

Due to SSL certificate issues, torchvision.datasets.MNIST(download=True) may raise:

SSL: CERTIFICATE_VERIFY_FAILED
Error downloading train-images-idx3-ubyte.gz


If that happens, you must download MNIST manually.

1. Create the expected folder structure

From the project root:

mkdir -p code/data/MNIST/raw


So you have:

cs6180-project/
  code/
    data/
      MNIST/
        raw/

2. Manually download these four files

Download all of the following from the PyTorch mirror (in a browser):

https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz

https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz

https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz

https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz

3. Move them into:
code/data/MNIST/raw/


When train.py runs, torchvision will detect these files locally and extract them without needing to download anything.


🔧 Installation
1. Create and activate a virtual environment
cd cs6180-project/code
python3 -m venv venv
source venv/bin/activate

2. Install dependencies
pip install -r requirements.txt


On macOS, ensure NumPy is compatible with your PyTorch build:

pip install "numpy<2.0"


If you are on a Linux GPU machine and want CUDA:

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

▶️ Running Experiments

From cs6180-project/code with your virtualenv activated:

python train.py


This script will:

Train the baseline VAE

Perform a latent dimension sweep

Perform a β-VAE sweep

Train Autoencoder and PCA baselines

Compute ROC-AUC for each configuration

Save metrics and any generated plots into results/

📊 Key Results Summary

Best performing configuration

Latent dimension: 4

AUC (reconstruction-based): 0.713

β-VAE sweep

Best β: 2.0 (AUC ≈ 0.644)

Baselines

Autoencoder AUC: 0.540

PCA AUC: 0.484

Prior-based anomaly scores were found to be less reliable than reconstruction-based metrics.

All details, tables, and interpretations are provided in the final report.