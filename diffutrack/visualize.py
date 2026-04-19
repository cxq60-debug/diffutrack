import os
import numpy as np
import torch
from typing import Dict, List

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

COLORS = ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0",
           "#00BCD4", "#795548", "#607D8B", "#E91E63", "#3F51B5"]


def _dir(p):
    os.makedirs(p, exist_ok=True)


def plot_concept_comparison(save_dir):
    if not HAS_MPL:
        return
    _dir(save_dir)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    t = np.linspace(0, 3, 30)
    cx, cy = 50 * t, 30 * np.sin(0.8 * t)
    sp = 20
    ax = axes[0]
    ax.plot(cx, cy, "b-", lw=2)
    vx, vy = cx[sp - 1] - cx[sp - 2], cy[sp - 1] - cy[sp - 2]
    ax.plot(cx[sp - 1] + vx * np.arange(1, 11), cy[sp - 1] + vy * np.arange(1, 11), "r--", lw=2, label="Point pred")
    ax.scatter([cx[sp - 1]], [cy[sp - 1]], c="k", s=60, zorder=5)
    ax.set_title("(a) Point Propagation")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax = axes[1]
    ax.plot(cx, cy, "b-", lw=2)
    ax.scatter([cx[sp - 1]], [cy[sp - 1]], c="k", s=60, zorder=5)
    rng = np.random.RandomState(42)
    for _ in range(15):
        ax.plot(cx[sp:sp + 10] + rng.randn(10) * 3, cy[sp:sp + 10] + rng.randn(10) * 5, color="green", alpha=0.2, lw=1)
    ax.set_title("(b) Diffusion Hypotheses")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "fig1_concept.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_diffusion_process(mdm, save_dir):
    if not HAS_MPL:
        return
    _dir(save_dir)
    mdm.eval()
    mdm._ensure_device(torch.device("cpu"))
    B, L = 1, 8
    history = torch.randn(B, L, 4) * 0.5
    mask = torch.zeros(B, L, dtype=torch.bool)
    K = mdm.num_diffusion_steps
    ctx = mdm.encoder(history, mask=mask)
    NS = 50
    ctx_e = ctx.repeat_interleave(NS, dim=0)
    x = torch.randn(NS, 4)
    intermediates = {K - 1: x[:, :2].numpy().copy()}
    si = torch.linspace(K - 1, 0, 11).long()
    for i in range(10):
        kc, kn = si[i], si[i + 1]
        ep = mdm.denoiser(x, kc.expand(NS), ctx_e)
        abc = mdm.schedule["alpha_bar"][kc]
        abn = mdm.schedule["alpha_bar"][kn] if kn >= 0 else torch.tensor(1.0)
        x0p = (x - torch.sqrt(1 - abc) * ep) / torch.sqrt(abc)
        x = torch.sqrt(abn) * x0p + torch.sqrt(1 - abn) * ep if kn > 0 else x0p
        intermediates[kn.item()] = x[:, :2].detach().numpy().copy()
    show = [K - 1, int(K * 0.75), int(K * 0.5), int(K * 0.25), 0]
    fig, axes = plt.subplots(1, len(show), figsize=(3.5 * len(show), 3.5))
    for i, s in enumerate(show):
        c = min(intermediates, key=lambda k: abs(k - s))
        axes[i].scatter(intermediates[c][:, 0], intermediates[c][:, 1], alpha=0.4, s=15, c="blue")
        axes[i].set_title(f"k={c}")
        axes[i].set_xlim(-4, 4)
        axes[i].set_ylim(-4, 4)
        axes[i].set_aspect("equal")
        axes[i].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "fig3_diffusion_process.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_tpcl_decay(save_dir, gamma=0.10):
    if not HAS_MPL:
        return
    _dir(save_dir)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    tc = 50
    tp = np.arange(tc + 1)
    axes[0].bar(tp, np.exp(-gamma * (tc - tp)), color="#2196F3", alpha=0.7, width=0.8)
    axes[0].set_xlabel("Frame")
    axes[0].set_ylabel("Weight")
    axes[0].set_title("(a) Decay Weights")
    axes[0].grid(True, alpha=0.3, axis="y")
    for g in [0.02, 0.05, 0.10, 0.20]:
        w = np.exp(-g * (tc - tp))
        axes[1].plot(tp, w / w.sum(), lw=2, label=f"γ={g}")
    axes[1].set_xlabel("Frame")
    axes[1].set_ylabel("Normalized Weight")
    axes[1].set_title("(b) Normalized Weights")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "fig4_tpcl.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_nli_bucketing(nli_results, save_dir):
    if not HAS_MPL:
        return
    _dir(save_dir)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    metrics = ["HOTA", "AssA", "IDF1"]
    bks = ["Low", "Medium", "High"]
    methods = ["ByteTrack", "OC-SORT", "DiffuTrack"]
    mc = ["#607D8B", "#FF9800", "#2196F3"]
    x = np.arange(len(bks))
    w = 0.25
    for mi, met in enumerate(metrics):
        ax = axes[mi]
        for j, m in enumerate(methods):
            vals = [nli_results[b][m][met] for b in bks]
            ax.bar(x + j * w, vals, w, label=m, color=mc[j], alpha=0.85)
        ax.set_xticks(x + w)
        ax.set_xticklabels(bks)
        ax.set_title(met, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "fig5_nli_bucketing.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_coverage_curve(cov_data, save_dir):
    if not HAS_MPL:
        return
    _dir(save_dir)
    fig, ax = plt.subplots(figsize=(6, 6))
    levels = cov_data["target_levels"]
    dc = cov_data["diffusion_cov"]
    kc = cov_data["kalman_cov"]
    ideal = [p * 100 for p in levels]
    dcv = [dc.get(round(p, 1), 0) * 100 for p in levels]
    kcv = [kc.get(round(p, 1), 0) * 100 for p in levels]
    ax.plot(ideal, ideal, "k--", lw=1, alpha=0.5, label="Ideal")
    ax.plot(ideal, kcv, "s-", color="#F44336", lw=2, ms=6, label="Kalman")
    ax.plot(ideal, dcv, "o-", color="#2196F3", lw=2, ms=6, label="DiffuTrack")
    ax.set_xlabel("Target Confidence (%)")
    ax.set_ylabel("Empirical Coverage (%)")
    ax.set_title("Coverage Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "fig7_coverage_curve.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_ddim_sensitivity(step_results, save_dir):
    if not HAS_MPL:
        return
    _dir(save_dir)
    fig, ax = plt.subplots(figsize=(8, 5))
    steps = sorted(step_results.keys())
    for met, c, mk in [("HOTA", "#2196F3", "o"), ("AssA", "#4CAF50", "s"), ("IDF1", "#F44336", "^")]:
        ax.plot(steps, [step_results[k][met] for k in steps], f"{mk}-", color=c, lw=2, ms=8, label=met)
    ax.set_xlabel("DDIM Steps")
    ax.set_ylabel("Score")
    ax.set_title("DDIM Step Sensitivity")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(steps)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "fig8_ddim_sensitivity.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_attention_heatmap(mdm, save_dir):
    if not HAS_MPL:
        return
    _dir(save_dir)
    mdm.eval()
    mdm._ensure_device(torch.device("cpu"))
    B, L = 1, 8
    history = torch.randn(B, L, 4) * 0.5
    mask = torch.zeros(B, L, dtype=torch.bool)
    ctx = mdm.encoder(history, mask=mask)
    x = torch.randn(B, 4)
    k = torch.tensor([25])
    te = mdm.denoiser.time_embed(k)
    h = mdm.denoiser.input_proj(x)
    attns = []
    for blk, ca in zip(mdm.denoiser.blocks, mdm.denoiser.cross_attns):
        h = blk(h, te)
        h = ca(h, ctx, context_mask=mask)
        if hasattr(ca, "_attn_weights") and ca._attn_weights is not None:
            attns.append(ca._attn_weights.detach().squeeze().numpy())
    if not attns:
        return
    fig, axes = plt.subplots(1, len(attns), figsize=(4 * len(attns), 3.5))
    if len(attns) == 1:
        axes = [axes]
    for i, a in enumerate(attns):
        if a.ndim == 1:
            a = a.reshape(1, -1)
        im = axes[i].imshow(a, cmap="YlOrRd", aspect="auto")
        axes[i].set_title(f"Layer {i + 1}")
        axes[i].set_xlabel("History Pos")
        axes[i].set_xticks(range(a.shape[-1]))
        axes[i].set_xticklabels([f"t-{L - j}" for j in range(a.shape[-1])], fontsize=7)
        plt.colorbar(im, ax=axes[i], fraction=0.046)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "fig6_attention_heatmap.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_trajectories(gt_frames, pred_frames, save_dir, name="trajectories"):
    if not HAS_MPL:
        return
    _dir(save_dir)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    def collect(frames):
        t = {}
        for f, fr in enumerate(frames):
            for i in range(len(fr["ids"])):
                tid = fr["ids"][i]
                b = fr["boxes"][i]
                t.setdefault(tid, []).append(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
        return t

    for ax, frames, title in [(axes[0], gt_frames, "GT"), (axes[1], pred_frames, "Predicted")]:
        for i, (tid, pts) in enumerate(collect(frames).items()):
            c = COLORS[i % len(COLORS)]
            xs, ys = zip(*pts)
            ax.plot(xs, ys, "-", color=c, lw=1.5, alpha=0.7)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{name}.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_training_curves(mdm_losses, tpcl_losses, save_dir):
    if not HAS_MPL:
        return
    _dir(save_dir)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(mdm_losses, color="#2196F3", lw=2)
    axes[0].set_title("MDM Loss")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(tpcl_losses, color="#4CAF50", lw=2)
    axes[1].set_title("TPCL Loss")
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()
