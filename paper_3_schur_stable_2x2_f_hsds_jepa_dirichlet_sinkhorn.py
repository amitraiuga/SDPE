from __future__ import annotations
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiTimescaleDwellBuffer:
    def __init__(self, fps: float = 30.0, taus: tuple[float, ...] = (0.5, 5.0, 30.0)) -> None:
        self.betas = [math.exp(-1.0 / (fps * t)) for t in taus]

    def init_state(self, n_tracks: int, feat_dim: int, device: torch.device) -> torch.Tensor:
        return torch.zeros((n_tracks, len(self.betas), feat_dim), device=device)

    @torch.no_grad()
    def update(self, state: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        betas = torch.tensor(self.betas, device=state.device, dtype=state.dtype).view(1, -1, 1)
        return betas * state + (1.0 - betas) * obs.unsqueeze(1)


def dirichlet_weighted_sinkhorn(
    logits: torch.Tensor, ema_pi: torch.Tensor, power: float = 0.7, eps: float = 1e-2, temp: float = 0.1, n_iters: int = 5
) -> torch.Tensor:
    N = logits.shape[0]
    target_col = (ema_pi.detach().clamp(min=0.0) + eps).pow(power)
    target_col = target_col / target_col.sum()

    Q = torch.exp((logits - logits.max(dim=-1, keepdim=True).values) / temp)
    Q = Q / Q.sum()
    for _ in range(n_iters):
        Q = Q * (target_col / Q.sum(dim=0).clamp(min=1e-8)).unsqueeze(0)
        Q = Q * ((1.0 / N) / Q.sum(dim=1).clamp(min=1e-8)).unsqueeze(1)
    return Q * N


class SchurStable2x2Block(nn.Module):
    def __init__(self, state_dim: int = 48, num_modes: int = 8) -> None:
        super().__init__()
        assert state_dim % 2 == 0
        self.D = state_dim
        self.P = state_dim // 2
        self.K = num_modes
        self.log_alpha = nn.Parameter(torch.full((num_modes, self.P), -3.5))
        self.omega = nn.Parameter(torch.linspace(0.0, 0.35, self.P).unsqueeze(0).repeat(num_modes, 1))
        self.h_star = nn.Parameter(torch.zeros(num_modes, state_dim))

    def max_eigen_modulus(self, delta: float) -> float:
        return float(torch.exp(-delta * F.softplus(self.log_alpha)).max().item())

    def forward(self, h_t: torch.Tensor, delta: float) -> torch.Tensor:
        N = h_t.shape[0]
        decay = torch.exp(-float(delta) * F.softplus(self.log_alpha))
        angle = float(delta) * self.omega
        c, s = decay * torch.cos(angle), decay * torch.sin(angle)
        dh = (h_t.unsqueeze(1) - self.h_star.unsqueeze(0)).view(N, self.K, self.P, 2)
        u, v = dh[..., 0], dh[..., 1]
        return torch.stack([c.unsqueeze(0) * u - s.unsqueeze(0) * v, s.unsqueeze(0) * u + c.unsqueeze(0) * v], dim=-1).view(N, self.K, self.D) + self.h_star.unsqueeze(0)


class FactorizedFHSDSJEPA(nn.Module):
    def __init__(self, macro_dim: int = 14, micro_dim: int = 63, state_dim: int = 48, k_macro: int = 8, k_micro: int = 12) -> None:
        super().__init__()
        self.enc_mac = nn.Sequential(nn.Linear(macro_dim, 64), nn.SiLU(), nn.Linear(64, state_dim))
        self.enc_mic = nn.Sequential(nn.Linear(micro_dim, 96), nn.SiLU(), nn.Linear(96, state_dim))
        self.target_enc_mac = copy.deepcopy(self.enc_mac)
        self.target_enc_mic = copy.deepcopy(self.enc_mic)
        for p in list(self.target_enc_mac.parameters()) + list(self.target_enc_mic.parameters()):
            p.requires_grad_(False)

        self.router_mac = nn.Linear(state_dim, k_macro)
        self.router_mic = nn.Linear(state_dim, k_micro)
        self.dyn_mac = SchurStable2x2Block(state_dim=state_dim, num_modes=k_macro)
        self.dyn_mic = SchurStable2x2Block(state_dim=state_dim, num_modes=k_micro)
        self.register_buffer("ema_pi_mac", torch.full((k_macro,), 1.0 / k_macro))
        self.register_buffer("ema_pi_mic", torch.full((k_micro,), 1.0 / k_micro))

    @torch.no_grad()
    def update_ema_targets(self, m: float = 0.995) -> None:
        for ps, pt in zip(self.enc_mac.parameters(), self.target_enc_mac.parameters()):
            pt.mul_(m).add_((1.0 - m) * ps)
        for ps, pt in zip(self.enc_mic.parameters(), self.target_enc_mic.parameters()):
            pt.mul_(m).add_((1.0 - m) * ps)

    def forward(self, q_mac: torch.Tensor, q_mic: torch.Tensor, delta_mac: float = 450.0, delta_mic: float = 15.0) -> dict[str, torch.Tensor]:
        h_mac, h_mic = self.enc_mac(q_mac), self.enc_mic(q_mic)
        logits_mac, logits_mic = self.router_mac(h_mac), self.router_mic(h_mic)
        pi_mac, pi_mic = F.softmax(logits_mac, dim=-1), F.softmax(logits_mic, dim=-1)
        h_hat_mac = torch.einsum("nk,nkd->nd", pi_mac, self.dyn_mac(h_mac, delta_mac))
        h_hat_mic = torch.einsum("nk,nkd->nd", pi_mic, self.dyn_mic(h_mic, delta_mic))
        return {
            "h_mac": h_mac, "h_mic": h_mic,
            "logits_mac": logits_mac, "logits_mic": logits_mic,
            "pi_mac": pi_mac, "pi_mic": pi_mic,
            "h_hat_mac": h_hat_mac, "h_hat_mic": h_hat_mic,
        }