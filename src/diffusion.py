"""Simple DDPM utilities for HW4 Part 5."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02):
    return torch.linspace(beta_start, beta_end, timesteps)


def cosine_beta_schedule(timesteps: int, s: float = 0.008):
    # Nichol & Dhariwal cosine schedule.
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 1e-4, 0.999)


def prepare_schedule(betas: torch.Tensor):
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
    sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
    posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
    return {
        "betas": betas,
        "alphas": alphas,
        "alphas_cumprod": alphas_cumprod,
        "alphas_cumprod_prev": alphas_cumprod_prev,
        "sqrt_recip_alphas": sqrt_recip_alphas,
        "sqrt_alphas_cumprod": sqrt_alphas_cumprod,
        "sqrt_one_minus_alphas_cumprod": sqrt_one_minus_alphas_cumprod,
        "posterior_variance": posterior_variance,
    }


def _extract(a: torch.Tensor, t: torch.Tensor, x_shape):
    bs = t.shape[0]
    a = a.to(t.device)
    out = a.gather(0, t).reshape(bs, *((1,) * (len(x_shape) - 1)))
    return out


def q_sample(x_start, t, schedule, noise=None):
    if noise is None:
        noise = torch.randn_like(x_start)
    sqrt_alphas_cumprod_t = _extract(schedule["sqrt_alphas_cumprod"], t, x_start.shape)
    sqrt_one_minus_alphas_cumprod_t = _extract(
        schedule["sqrt_one_minus_alphas_cumprod"], t, x_start.shape
    )
    return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise


def timestep_embedding(t: torch.Tensor, dim: int = 64):
    half = dim // 2
    freqs = torch.exp(-torch.arange(half, device=t.device) * np.log(10000) / (half - 1))
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class TinyDenoiser(nn.Module):
    """Small conv denoiser for 28x28 grayscale images."""

    def __init__(self, t_emb_dim: int = 64):
        super().__init__()
        self.t_emb_dim = t_emb_dim
        self.t_proj = nn.Sequential(
            nn.Linear(t_emb_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 128),
        )

        self.conv1 = nn.Conv2d(1, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, 3, padding=1)
        self.out = nn.Conv2d(64, 1, 1)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x, t):
        emb = timestep_embedding(t, self.t_emb_dim)
        emb = self.t_proj(emb).unsqueeze(-1).unsqueeze(-1)
        h = self.act(self.conv1(x))
        h = h + emb[:, : h.shape[1]]
        h = self.act(self.conv2(h))
        h = self.act(self.conv3(h))
        return self.out(h)


@dataclass
class DDPMHistory:
    loss: list[float]


def train_ddpm(
    model: nn.Module,
    dataloader,
    schedule: dict[str, torch.Tensor],
    device: torch.device,
    epochs: int = 3,
    lr: float = 2e-4,
) -> DDPMHistory:
    model.to(device)
    schedule = {k: v.to(device) for k, v in schedule.items()}
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    timesteps = len(schedule["betas"])
    hist = DDPMHistory(loss=[])

    for _ in range(epochs):
        model.train()
        running = 0.0
        for x0, _ in dataloader:
            x0 = x0.to(device)
            t = torch.randint(0, timesteps, (x0.size(0),), device=device).long()
            noise = torch.randn_like(x0)
            x_t = q_sample(x0, t, schedule, noise=noise)
            pred_noise = model(x_t, t)
            loss = F.mse_loss(pred_noise, noise)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += float(loss.item())

        hist.loss.append(running / max(len(dataloader), 1))
    return hist


@torch.no_grad()
def p_sample(model, x, t, t_index, schedule):
    betas_t = _extract(schedule["betas"], t, x.shape)
    sqrt_one_minus_alphas_cumprod_t = _extract(schedule["sqrt_one_minus_alphas_cumprod"], t, x.shape)
    sqrt_recip_alphas_t = _extract(schedule["sqrt_recip_alphas"], t, x.shape)

    model_mean = sqrt_recip_alphas_t * (x - betas_t * model(x, t) / sqrt_one_minus_alphas_cumprod_t)
    if t_index == 0:
        return model_mean
    posterior_variance_t = _extract(schedule["posterior_variance"], t, x.shape)
    noise = torch.randn_like(x)
    return model_mean + torch.sqrt(posterior_variance_t) * noise


@torch.no_grad()
def sample_ddpm(model, schedule, image_size: int, batch_size: int, channels: int, device: torch.device):
    model.eval()
    schedule = {k: v.to(device) for k, v in schedule.items()}
    timesteps = len(schedule["betas"])
    img = torch.randn((batch_size, channels, image_size, image_size), device=device)
    for i in reversed(range(timesteps)):
        t = torch.full((batch_size,), i, device=device, dtype=torch.long)
        img = p_sample(model, img, t, i, schedule)
    return img.cpu().clamp(0, 1)
