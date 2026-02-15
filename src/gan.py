"""Simple GAN for MNIST (HW4 Part 4)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


class Generator(nn.Module):
    def __init__(self, z_dim: int = 100):
        super().__init__()
        self.z_dim = z_dim
        self.net = nn.Sequential(
            nn.Linear(z_dim, 256),
            nn.ReLU(True),
            nn.Linear(256, 512),
            nn.ReLU(True),
            nn.Linear(512, 1024),
            nn.ReLU(True),
            nn.Linear(1024, 28 * 28),
            nn.Tanh(),
        )

    def forward(self, z):
        x = self.net(z)
        return x.view(-1, 1, 28, 28)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


@dataclass
class GANHistory:
    d_loss: list[float]
    g_loss: list[float]


def train_gan(
    generator: Generator,
    discriminator: Discriminator,
    dataloader,
    device: torch.device,
    epochs: int = 5,
    z_dim: int = 100,
    lr: float = 2e-4,
    betas: tuple[float, float] = (0.5, 0.999),
) -> GANHistory:
    generator.to(device)
    discriminator.to(device)
    criterion = nn.BCELoss()
    opt_g = torch.optim.Adam(generator.parameters(), lr=lr, betas=betas)
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=lr, betas=betas)

    hist = GANHistory(d_loss=[], g_loss=[])

    for _ in range(epochs):
        run_d = 0.0
        run_g = 0.0
        n = 0
        for real, _ in dataloader:
            real = real.to(device)
            bs = real.size(0)
            n += bs

            # Normalize to [-1, 1] to match Tanh generator output.
            real_scaled = real * 2 - 1

            valid = torch.ones(bs, 1, device=device)
            fake_lbl = torch.zeros(bs, 1, device=device)

            # Train discriminator.
            opt_d.zero_grad(set_to_none=True)
            d_real = discriminator(real_scaled)
            loss_real = criterion(d_real, valid)

            z = torch.randn(bs, z_dim, device=device)
            fake = generator(z).detach()
            d_fake = discriminator(fake)
            loss_fake = criterion(d_fake, fake_lbl)
            d_loss = loss_real + loss_fake
            d_loss.backward()
            opt_d.step()

            # Train generator.
            opt_g.zero_grad(set_to_none=True)
            z = torch.randn(bs, z_dim, device=device)
            gen = generator(z)
            preds = discriminator(gen)
            g_loss = criterion(preds, valid)
            g_loss.backward()
            opt_g.step()

            run_d += float(d_loss.item())
            run_g += float(g_loss.item())

        hist.d_loss.append(run_d / max(len(dataloader), 1))
        hist.g_loss.append(run_g / max(len(dataloader), 1))

    return hist


@torch.no_grad()
def sample_generator(generator: Generator, n_samples: int, device: torch.device, z_dim: int = 100):
    generator.eval()
    z = torch.randn(n_samples, z_dim, device=device)
    imgs = generator(z)
    return (imgs + 1) / 2

