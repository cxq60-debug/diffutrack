import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class DiffusionSchedule:
    def __init__(self, num_steps: int = 100, beta_start: float = 1e-4, beta_end: float = 0.02):
        self.num_steps = num_steps
        betas = torch.linspace(beta_start, beta_end, num_steps)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        self.register = {
            "betas": betas,
            "alphas": alphas,
            "alpha_bar": alpha_bar,
            "sqrt_alpha_bar": torch.sqrt(alpha_bar),
            "sqrt_one_minus_alpha_bar": torch.sqrt(1.0 - alpha_bar),
        }

    def to(self, device):
        for k in self.register:
            self.register[k] = self.register[k].to(device)
        return self

    def __getitem__(self, key):
        return self.register[key]


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * -emb)
        emb = t.float().unsqueeze(-1) * emb.unsqueeze(0)
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class ConditioningEncoder(nn.Module):
    def __init__(self, state_dim: int = 4, hidden_dim: int = 128,
                 num_layers: int = 2, num_heads: int = 4, max_len: int = 64):
        super().__init__()
        self.input_proj = nn.Linear(state_dim, hidden_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, hidden_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads,
            dim_feedforward=hidden_dim * 4, dropout=0.1,
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, history: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, L, _ = history.shape
        x = self.input_proj(history) + self.pos_embed[:, :L, :]
        x = self.encoder(x, src_key_padding_mask=mask)
        return self.norm(x)


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, cond_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.cond_proj = nn.Linear(cond_dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h = F.silu(self.fc1(h))
        h = h + self.cond_proj(cond)
        h = self.norm2(h)
        h = F.silu(self.fc2(h))
        return x + h


class CrossAttentionBlock(nn.Module):
    def __init__(self, query_dim: int, kv_dim: int, num_heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=query_dim, num_heads=num_heads,
            kdim=kv_dim, vdim=kv_dim, batch_first=True,
        )
        self.norm = nn.LayerNorm(query_dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor,
                context_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        need_squeeze = (x.dim() == 2)
        if need_squeeze:
            x = x.unsqueeze(1)
        h = self.norm(x)
        h, self._attn_weights = self.attn(h, context, context, key_padding_mask=context_mask)
        out = x + h
        if need_squeeze:
            out = out.squeeze(1)
        return out


class ResidualMLPDenoiser(nn.Module):
    def __init__(self, state_dim: int = 4, hidden_dim: int = 256,
                 cond_dim: int = 128, depth: int = 4, num_heads: int = 4,
                 max_diffusion_steps: int = 100):
        super().__init__()
        self.time_embed = nn.Sequential(
            SinusoidalPosEmb(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.input_proj = nn.Linear(state_dim, hidden_dim)
        self.blocks = nn.ModuleList()
        self.cross_attns = nn.ModuleList()
        for _ in range(depth):
            self.blocks.append(ResidualBlock(hidden_dim, hidden_dim))
            self.cross_attns.append(CrossAttentionBlock(hidden_dim, cond_dim, num_heads))
        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, state_dim),
        )

    def forward(self, x_k, k, context, context_mask=None):
        t_emb = self.time_embed(k)
        h = self.input_proj(x_k)
        for block, cross_attn in zip(self.blocks, self.cross_attns):
            h = block(h, t_emb)
            h = cross_attn(h, context, context_mask)
        return self.output_proj(h)


class MotionDiffusionModule(nn.Module):
    def __init__(self, state_dim: int = 4, hidden_dim: int = 256,
                 cond_dim: int = 128, depth: int = 4,
                 enc_layers: int = 2, enc_heads: int = 4,
                 num_diffusion_steps: int = 100, history_len: int = 8):
        super().__init__()
        self.state_dim = state_dim
        self.history_len = history_len
        self.num_diffusion_steps = num_diffusion_steps
        self.encoder = ConditioningEncoder(state_dim, cond_dim, enc_layers, enc_heads)
        self.denoiser = ResidualMLPDenoiser(state_dim, hidden_dim, cond_dim, depth)
        self.schedule = DiffusionSchedule(num_steps=num_diffusion_steps)

    def _ensure_device(self, device):
        self.schedule.to(device)

    def compute_loss(self, x0, history, history_mask=None):
        B = x0.shape[0]
        device = x0.device
        self._ensure_device(device)
        k = torch.randint(0, self.num_diffusion_steps, (B,), device=device)
        eps = torch.randn_like(x0)
        sqrt_ab = self.schedule["sqrt_alpha_bar"][k].unsqueeze(-1)
        sqrt_one_minus_ab = self.schedule["sqrt_one_minus_alpha_bar"][k].unsqueeze(-1)
        x_k = sqrt_ab * x0 + sqrt_one_minus_ab * eps
        context = self.encoder(history, mask=history_mask)
        eps_pred = self.denoiser(x_k, k, context, context_mask=history_mask)
        return F.mse_loss(eps_pred, eps)

    @torch.no_grad()
    def sample_ddim(self, history, history_mask=None, num_samples=1, num_inference_steps=10):
        B = history.shape[0]
        device = history.device
        self._ensure_device(device)
        context = self.encoder(history, mask=history_mask)
        S = num_samples
        context_exp = context.repeat_interleave(S, dim=0)
        mask_exp = history_mask.repeat_interleave(S, dim=0) if history_mask is not None else None
        x = torch.randn(B * S, self.state_dim, device=device)
        step_indices = torch.linspace(self.num_diffusion_steps - 1, 0,
                                      num_inference_steps + 1, device=device).long()
        for i in range(num_inference_steps):
            k_cur = step_indices[i]
            k_next = step_indices[i + 1]
            k_batch = k_cur.expand(B * S)
            eps_pred = self.denoiser(x, k_batch, context_exp, context_mask=mask_exp)
            alpha_bar_cur = self.schedule["alpha_bar"][k_cur]
            alpha_bar_next = self.schedule["alpha_bar"][k_next] if k_next >= 0 else torch.tensor(1.0, device=device)
            x0_pred = (x - torch.sqrt(1 - alpha_bar_cur) * eps_pred) / torch.sqrt(alpha_bar_cur)
            if k_next > 0:
                x = torch.sqrt(alpha_bar_next) * x0_pred + torch.sqrt(1 - alpha_bar_next) * eps_pred
            else:
                x = x0_pred
        return x.view(B, S, self.state_dim)
