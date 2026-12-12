"""Small conditional VAE and conditional GAN for mixed tabular data."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from creditlab.data import NUM, blocks, project


def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


class CVAE(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(dim + 1, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
        self.mu = nn.Linear(32, 2)
        self.logvar = nn.Linear(32, 2)
        self.dec = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, dim))

    def encode(self, x, y):
        h = self.enc(torch.cat([x, y], 1))
        return self.mu(h), self.logvar(h).clamp(-10, 10)

    def decode(self, z, y):
        return self.dec(torch.cat([z, y], 1))


def materialize(logits, pre, differentiable=False):
    chunks = [torch.sigmoid(logits[:, : len(NUM)])]
    for a, b in blocks(pre):
        if differentiable:
            chunks.append(F.gumbel_softmax(logits[:, a:b], tau=0.7, hard=True))
        else:
            idx = torch.multinomial(torch.softmax(logits[:, a:b], 1), 1).squeeze(1)
            chunks.append(F.one_hot(idx, b - a).float())
    return torch.cat(chunks, 1)


def train_vae(x, y, pre, seed, beta, epochs=160):
    seed_all(seed)
    x, y = torch.tensor(x, dtype=torch.float32), torch.tensor(y[:, None], dtype=torch.float32)
    model = CVAE(x.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    trace = []
    for epoch in range(epochs):
        order = torch.randperm(len(x))
        rec_total, kl_total = 0.0, 0.0
        for idx in order.split(128):
            xb, yb = x[idx], y[idx]
            mu, lv = model.encode(xb, yb)
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
            out = model.decode(z, yb)
            rec = ((out[:, : len(NUM)].sigmoid() - xb[:, : len(NUM)]) ** 2).sum(1).mean()
            for a, b in blocks(pre):
                rec = rec + F.cross_entropy(out[:, a:b], xb[:, a:b].argmax(1))
            kl = -0.5 * (1 + lv - mu.square() - lv.exp()).sum(1).mean()
            loss = rec + beta * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
            rec_total += rec.item() * len(idx)
            kl_total += kl.item() * len(idx)
        trace.append({"epoch": epoch + 1, "reconstruction": rec_total / len(x), "kl": kl_total / len(x)})
    return model.eval(), trace


class Generator(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(9, 64), nn.LeakyReLU(0.2), nn.Linear(64, 128), nn.LeakyReLU(0.2), nn.Linear(128, dim)
        )

    def forward(self, z, y):
        return self.net(torch.cat([z, y], 1))


def train_gan(x, y, pre, seed, epochs=240):
    seed_all(seed)
    x, y = torch.tensor(x, dtype=torch.float32), torch.tensor(y[:, None], dtype=torch.float32)
    gen = Generator(x.shape[1])
    disc = nn.Sequential(
        nn.Linear(x.shape[1] + 1, 64), nn.LeakyReLU(0.2), nn.Linear(64, 32), nn.LeakyReLU(0.2), nn.Linear(32, 1)
    )
    go = torch.optim.Adam(gen.parameters(), lr=0.0005, betas=(0.5, 0.9))
    do = torch.optim.Adam(disc.parameters(), lr=0.0005, betas=(0.5, 0.9))
    trace = []
    for epoch in range(epochs):
        gl, dl = 0.0, 0.0
        for idx in torch.randperm(len(x)).split(128):
            xb, yb = x[idx], y[idx]
            fake = materialize(gen(torch.randn(len(idx), 8), yb), pre, True)
            real_logit = disc(torch.cat([xb, yb], 1))
            fake_logit = disc(torch.cat([fake.detach(), yb], 1))
            loss_d = F.binary_cross_entropy_with_logits(real_logit, torch.full_like(real_logit, 0.9))
            loss_d += F.binary_cross_entropy_with_logits(fake_logit, torch.zeros_like(fake_logit))
            do.zero_grad()
            loss_d.backward()
            do.step()
            loss_g = F.binary_cross_entropy_with_logits(disc(torch.cat([fake, yb], 1)), torch.ones_like(real_logit))
            go.zero_grad()
            loss_g.backward()
            go.step()
            gl += loss_g.item()
            dl += loss_d.item()
        trace.append({"epoch": epoch + 1, "generator": gl / 5, "discriminator": dl / 5})
    return gen.eval(), trace


@torch.no_grad()
def sample(model, labels, pre, seed):
    torch.manual_seed(seed)
    y = torch.tensor(np.asarray(labels)[:, None], dtype=torch.float32)
    if isinstance(model, CVAE):
        out = model.decode(torch.randn(len(y), 2), y)
    else:
        out = model(torch.randn(len(y), 8), y)
    return project(materialize(out, pre).numpy(), pre)
