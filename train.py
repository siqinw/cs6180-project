import os
import random
import numpy as np
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset

from torchvision import datasets, transforms

from sklearn.metrics import roc_auc_score
from sklearn.decomposition import PCA


# ------------------------------
# 0. Utils: device, seeds, etc.
# ------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ------------------------------
# 1. Data: MNIST 0–8 as normal, 9 as anomaly
# ------------------------------
def load_mnist_anomaly(batch_size: int = 128):
    """
    Returns:
      train_loader_normal: MNIST digits 0–8 (train)
      test_loader_full: (X_test, y_is_anomaly) where label=1 => anomaly (digit 9), 0 => normal (0–8)
    """
    transform = transforms.Compose([
        transforms.ToTensor()
    ])

    train_dataset = datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )
    test_dataset = datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=transform
    )

    # Train: only digits 0–8
    train_indices = [i for i, (x, y) in enumerate(train_dataset) if y != 9]
    train_normal = Subset(train_dataset, train_indices)
    train_loader_normal = DataLoader(train_normal, batch_size=batch_size, shuffle=True, num_workers=2)

    # Test: all digits, with binary anomaly label
    xs = []
    ys = []
    for x, y in test_dataset:
        xs.append(x)
        ys.append(1 if y == 9 else 0)  # 1 = anomaly, 0 = normal
    xs = torch.stack(xs, dim=0)
    ys = torch.tensor(ys, dtype=torch.float32)

    test_ds = TensorDataset(xs, ys)
    test_loader_full = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    return train_loader_normal, test_loader_full


# ------------------------------
# 2. Models: VAE, AE
# ------------------------------
class VAE(nn.Module):
    def __init__(self, latent_dim: int = 16, beta: float = 1.0):
        super().__init__()
        self.latent_dim = latent_dim
        self.beta = beta

        # Encoder: simple MLP for 28x28 images
        self.enc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)

        # Decoder
        self.dec = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 28 * 28),
            nn.Sigmoid()
        )

    def encode(self, x):
        h = self.enc(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.dec(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar

    def loss_function(self, x, x_recon, mu, logvar):
        # reconstruction (binary cross-entropy for [0,1] pixels)
        recon_loss = F.binary_cross_entropy(
            x_recon, x.view(x.size(0), -1),
            reduction="sum"
        ) / x.size(0)
        # KL term
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
        loss = recon_loss + self.beta * kl
        return loss, recon_loss, kl


class AE(nn.Module):
    """Simple autoencoder baseline (no KL)."""

    def __init__(self, latent_dim: int = 16):
        super().__init__()
        self.latent_dim = latent_dim

        self.enc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 512),
            nn.ReLU(),
            nn.Linear(512, latent_dim)
        )

        self.dec = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 28 * 28),
            nn.Sigmoid()
        )

    def encode(self, x):
        return self.enc(x)

    def decode(self, z):
        return self.dec(z)

    def forward(self, x):
        z = self.encode(x)
        x_recon = self.decode(z)
        return x_recon, z


# ------------------------------
# 3. Training loops
# ------------------------------
def train_vae(model: VAE,
              train_loader: DataLoader,
              epochs: int = 20,
              lr: float = 1e-3):
    model.to(DEVICE)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        total_recon = 0.0
        total_kl = 0.0
        num_batches = 0

        for x, _ in train_loader:  # second element is dummy index
            x = x.to(DEVICE)
            opt.zero_grad()
            x_recon, mu, logvar = model(x)
            loss, recon, kl = model.loss_function(x, x_recon, mu, logvar)
            loss.backward()
            opt.step()

            total_loss += loss.item()
            total_recon += recon.item()
            total_kl += kl.item()
            num_batches += 1

        print(f"[VAE] Epoch {epoch:02d} | Loss: {total_loss/num_batches:.4f} "
              f"| Recon: {total_recon/num_batches:.4f} | KL: {total_kl/num_batches:.4f}")


def train_ae(model: AE,
             train_loader: DataLoader,
             epochs: int = 20,
             lr: float = 1e-3):
    model.to(DEVICE)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        num_batches = 0
        for x, _ in train_loader:
            x = x.to(DEVICE)
            opt.zero_grad()
            x_recon, _ = model(x)
            loss = F.binary_cross_entropy(
                x_recon, x.view(x.size(0), -1), reduction="sum"
            ) / x.size(0)
            loss.backward()
            opt.step()

            total_loss += loss.item()
            num_batches += 1

        print(f"[AE ] Epoch {epoch:02d} | Recon Loss: {total_loss/num_batches:.4f}")


# ------------------------------
# 4. Evaluation: anomaly scores + AUC
# ------------------------------
def evaluate_vae(model: VAE, test_loader: DataLoader) -> Dict[str, float]:
    model.to(DEVICE)
    model.eval()

    all_scores_recon = []
    all_scores_elbo = []
    all_scores_prior = []
    all_labels = []

    with torch.no_grad():
        for x, y_anom in test_loader:
            x = x.to(DEVICE)
            y_anom = y_anom.cpu().numpy()

            x_recon, mu, logvar = model(x)
            x_flat = x.view(x.size(0), -1)
            recon = F.binary_cross_entropy(
                x_recon, x_flat, reduction="none"
            ).sum(dim=1)  # per sample

            # KL term per sample
            kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)

            # ELBO ≈ - (recon + beta * KL)
            elbo = -(recon + model.beta * kl)

            # prior log-likelihood of z ~ N(0,I)
            # log p(z) = -0.5 * (||z||^2 + d log(2π))
            z = model.reparameterize(mu, logvar)
            d = z.size(1)
            log_pz = -0.5 * (z.pow(2).sum(dim=1) + d * np.log(2 * np.pi))

            # Scores: higher score => more anomalous
            scores_recon = recon.cpu().numpy()
            scores_elbo = (-elbo).cpu().numpy()     # negative ELBO as anomaly score
            scores_prior = (-log_pz).cpu().numpy()  # low log_p(z) => high anomaly

            all_scores_recon.append(scores_recon)
            all_scores_elbo.append(scores_elbo)
            all_scores_prior.append(scores_prior)
            all_labels.append(y_anom)

    all_scores_recon = np.concatenate(all_scores_recon)
    all_scores_elbo = np.concatenate(all_scores_elbo)
    all_scores_prior = np.concatenate(all_scores_prior)
    all_labels = np.concatenate(all_labels).astype(int)

    # ROC-AUC (label 1 = anomaly)
    auc_recon = roc_auc_score(all_labels, all_scores_recon)
    auc_elbo = roc_auc_score(all_labels, all_scores_elbo)
    auc_prior = roc_auc_score(all_labels, all_scores_prior)

    print(f"[VAE Eval] AUC Recon: {auc_recon:.4f} | AUC ELBO: {auc_elbo:.4f} | AUC Prior: {auc_prior:.4f}")

    return {
        "auc_recon": auc_recon,
        "auc_elbo": auc_elbo,
        "auc_prior": auc_prior,
    }


def evaluate_ae(model: AE, test_loader: DataLoader) -> float:
    model.to(DEVICE)
    model.eval()

    all_scores = []
    all_labels = []
    with torch.no_grad():
        for x, y_anom in test_loader:
            x = x.to(DEVICE)
            x_recon, _ = model(x)
            x_flat = x.view(x.size(0), -1)
            recon = F.binary_cross_entropy(
                x_recon, x_flat, reduction="none"
            ).sum(dim=1)  # per sample

            all_scores.append(recon.cpu().numpy())
            all_labels.append(y_anom.numpy())

    all_scores = np.concatenate(all_scores)
    all_labels = np.concatenate(all_labels).astype(int)

    auc = roc_auc_score(all_labels, all_scores)
    print(f"[AE  Eval] AUC Recon: {auc:.4f}")
    return auc


def evaluate_pca(train_loader: DataLoader, test_loader: DataLoader, n_components: int = 64) -> float:
    # Fit PCA on train (normal)
    xs_train = []
    for x, _ in train_loader:
        xs_train.append(x.view(x.size(0), -1).numpy())
    xs_train = np.concatenate(xs_train, axis=0)

    pca = PCA(n_components=n_components, whiten=True, random_state=42)
    pca.fit(xs_train)

    # Reconstruction error as anomaly score
    all_scores = []
    all_labels = []
    for x, y_anom in test_loader:
        x_flat = x.view(x.size(0), -1).numpy()
        x_proj = pca.transform(x_flat)
        x_rec = pca.inverse_transform(x_proj)
        recon_error = np.sum((x_flat - x_rec) ** 2, axis=1)
        all_scores.append(recon_error)
        all_labels.append(y_anom.numpy())

    all_scores = np.concatenate(all_scores)
    all_labels = np.concatenate(all_labels).astype(int)

    auc = roc_auc_score(all_labels, all_scores)
    print(f"[PCA Eval] AUC Recon: {auc:.4f}")
    return auc


# ------------------------------
# 5. Experiment runners
# ------------------------------
def experiment_1_baseline(train_loader, test_loader):
    print("\n=== Experiment 1: Baseline VAE (latent_dim=16, beta=1.0) ===")
    model = VAE(latent_dim=16, beta=1.0)
    train_vae(model, train_loader, epochs=20, lr=1e-3)
    results = evaluate_vae(model, test_loader)
    return results


def experiment_2_latent_dim(train_loader, test_loader, latent_dims: List[int]):
    print("\n=== Experiment 2: Latent Dimension Sweep ===")
    all_results = {}
    for ld in latent_dims:
        print(f"\n--- latent_dim={ld} ---")
        model = VAE(latent_dim=ld, beta=1.0)
        train_vae(model, train_loader, epochs=20, lr=1e-3)
        results = evaluate_vae(model, test_loader)
        all_results[ld] = results
    return all_results


def experiment_3_beta(train_loader, test_loader, betas: List[float], latent_dim: int = 16):
    print("\n=== Experiment 3: Beta-VAE Sweep ===")
    all_results = {}
    for beta in betas:
        print(f"\n--- beta={beta} ---")
        model = VAE(latent_dim=latent_dim, beta=beta)
        train_vae(model, train_loader, epochs=20, lr=1e-3)
        results = evaluate_vae(model, test_loader)
        all_results[beta] = results
    return all_results


def experiment_4_baselines(train_loader, test_loader):
    print("\n=== Experiment 4: AE and PCA Baselines ===")

    # Autoencoder
    print("\n--- Autoencoder Baseline ---")
    ae = AE(latent_dim=16)
    train_ae(ae, train_loader, epochs=20, lr=1e-3)
    auc_ae = evaluate_ae(ae, test_loader)

    # PCA
    print("\n--- PCA Baseline ---")
    auc_pca = evaluate_pca(train_loader, test_loader, n_components=64)

    return {
        "ae_auc": auc_ae,
        "pca_auc": auc_pca,
    }


# ------------------------------
# 6. Main
# ------------------------------
if __name__ == "__main__":
    set_seed(42)

    train_loader, test_loader = load_mnist_anomaly(batch_size=128)

    # Experiment 1: Baseline
    exp1_results = experiment_1_baseline(train_loader, test_loader)

    # Experiment 2: latent dimension sweep
    latent_dims = [2, 4, 16, 32]
    exp2_results = experiment_2_latent_dim(train_loader, test_loader, latent_dims)

    # Experiment 3: beta sweep
    betas = [0.5, 1.0, 2.0, 4.0]
    exp3_results = experiment_3_beta(train_loader, test_loader, betas, latent_dim=16)

    # Experiment 4: AE / PCA baselines
    exp4_results = experiment_4_baselines(train_loader, test_loader)

    print("\n=== Summary ===")
    print("Experiment 1 (baseline):", exp1_results)
    print("Experiment 2 (latent dims):", exp2_results)
    print("Experiment 3 (betas):", exp3_results)
    print("Experiment 4 (baselines):", exp4_results)
