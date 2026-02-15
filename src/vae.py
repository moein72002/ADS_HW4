"""Minimal VAE implementation for HW4 Part 3."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvVAE(nn.Module):
    def __init__(self, latent_dim: int = 16):
        super().__init__()
        self.latent_dim = latent_dim

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),  # 14x14
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 7x7
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        self.enc_out = 64 * 7 * 7
        self.fc_mu = nn.Linear(self.enc_out, latent_dim)
        self.fc_logvar = nn.Linear(self.enc_out, latent_dim)

        self.decoder_input = nn.Linear(latent_dim, self.enc_out)
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # 14x14
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),  # 28x28
            nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = self.decoder_input(z)
        return self.decoder(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar


def vae_loss(recon_x, x, mu, logvar, beta: float = 1.0):
    recon = F.binary_cross_entropy(recon_x, x, reduction="sum")
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon + beta * kl, recon.detach(), kl.detach()


@dataclass
class TrainHistory:
    total_loss: list[float]
    recon_loss: list[float]
    kl_loss: list[float]


def train_vae(
    model: nn.Module,
    dataloader,
    device: torch.device,
    epochs: int = 5,
    lr: float = 1e-3,
    beta: float = 1.0,
) -> TrainHistory:
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    hist = TrainHistory(total_loss=[], recon_loss=[], kl_loss=[])

    for _ in range(epochs):
        model.train()
        run_total = 0.0
        run_recon = 0.0
        run_kl = 0.0
        n = 0
        for batch, _ in dataloader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            recon, mu, logvar = model(batch)
            loss, recon_l, kl_l = vae_loss(recon, batch, mu, logvar, beta=beta)
            loss.backward()
            optimizer.step()

            bs = batch.size(0)
            n += bs
            run_total += float(loss.item())
            run_recon += float(recon_l.item())
            run_kl += float(kl_l.item())

        hist.total_loss.append(run_total / max(n, 1))
        hist.recon_loss.append(run_recon / max(n, 1))
        hist.kl_loss.append(run_kl / max(n, 1))
    return hist


@torch.no_grad()
def reconstruct(model: nn.Module, x: torch.Tensor, device: torch.device):
    model.eval()
    x = x.to(device)
    recon, _, _ = model(x)
    return recon.cpu()


@torch.no_grad()
def sample_from_latent(model: nn.Module, n: int, device: torch.device):
    model.eval()
    z = torch.randn(n, model.latent_dim, device=device)
    return model.decode(z).cpu()


@torch.no_grad()
def interpolate(model: nn.Module, x_a: torch.Tensor, x_b: torch.Tensor, steps: int, device: torch.device):
    model.eval()
    x_a = x_a.to(device)
    x_b = x_b.to(device)
    mu_a, _ = model.encode(x_a)
    mu_b, _ = model.encode(x_b)
    alphas = torch.linspace(0, 1, steps, device=device).unsqueeze(1)
    z = (1 - alphas) * mu_a + alphas * mu_b
    imgs = model.decode(z)
    return imgs.cpu()

