# VAE Anomaly Detection on MNIST  
CS6180 — Generative AI — Final Project  
Author: **Siqin Wang**

---

## 📘 Overview

This project implements a **Variational Autoencoder (VAE)** for unsupervised **anomaly detection**.  
The model is trained on MNIST digits **0–8** (normal data) and evaluated on digit **9** (anomalies).

The project includes:

- Baseline VAE  
- Latent dimension sweep (`z = {2, 4, 16, 32}`)  
- β-VAE sweep (`β = {0.5, 1, 2, 4}`)  
- Autoencoder baseline  
- PCA baseline  
- ROC-AUC evaluation for reconstruction, ELBO, and prior-likelihood scores  

This repository contains the full training pipeline, experiments, results, and final report.

---

## 🚀 Features

- ✔ PyTorch implementation of VAE / AE  
- ✔ GPU-accelerated training (optional)  
- ✔ Automatic MNIST downloading  
- ✔ Clean experiment framework (one script runs all experiments)  
- ✔ Evaluation metrics with ROC-AUC  
- ✔ Reproducible results with fixed seeds  
- ✔ Final report (LaTeX)

---

## 🗂 Repository Structure

cs6180-project/
│
├── code/
│ ├── train.py # Main experiment runner
│ ├── vae.py # VAE model
│ ├── ae.py # Autoencoder baseline
│ ├── utils.py # Data loading + scoring utilities
│ ├── requirements.txt
│ └── README.md (this file)
│
├── results/
│ ├── auc_tables.txt
│ ├── plots/
│ └── ...
│
├── report/
│ ├── final_report.tex
│ ├── final_report.pdf
│
└── .gitignore


---

## 🔧 Installation

### 1. Create and activate a virtual environment
```bash
python -m venv venv
source venv/bin/activate

2. Install dependencies
pip install -r requirements.txt


If using GPU:

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121


(Mac users should use CPU PyTorch only.)

▶️ Running Experiments
Run all experiments (baseline + sweeps + baselines)
python train.py

Expected outputs:

AUC metrics printed to terminal

Saved models in checkpoints/

Plots and tables in results/

📊 Results Summary

Best performance achieved:

Latent dim = 4 → AUC = 0.713

β = 2 → Best KL-regularized performance

Prior likelihood is not effective as anomaly score

VAE outperforms Autoencoder and PCA

All results are discussed in detail in the final report.