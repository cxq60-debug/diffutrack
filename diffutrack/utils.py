import torch
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class BoxState:
    mu: torch.Tensor
    sigma: torch.Tensor

    @staticmethod
    def from_xywh(boxes: torch.Tensor) -> torch.Tensor:
        cx = boxes[..., 0] + boxes[..., 2] / 2
        cy = boxes[..., 1] + boxes[..., 3] / 2
        log_w = torch.log(boxes[..., 2].clamp(min=1e-6))
        log_h = torch.log(boxes[..., 3].clamp(min=1e-6))
        return torch.stack([cx, cy, log_w, log_h], dim=-1)

    @staticmethod
    def from_xyxy(boxes: torch.Tensor) -> torch.Tensor:
        w = (boxes[..., 2] - boxes[..., 0]).clamp(min=1e-6)
        h = (boxes[..., 3] - boxes[..., 1]).clamp(min=1e-6)
        cx = boxes[..., 0] + w / 2
        cy = boxes[..., 1] + h / 2
        return torch.stack([cx, cy, torch.log(w), torch.log(h)], dim=-1)

    @staticmethod
    def to_xyxy(state: torch.Tensor) -> torch.Tensor:
        cx, cy = state[..., 0], state[..., 1]
        w = torch.exp(state[..., 2])
        h = torch.exp(state[..., 3])
        return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mu.to(x.device)) / self.sigma.to(x.device).clamp(min=1e-8)

    def denormalize(self, x_hat: torch.Tensor) -> torch.Tensor:
        return x_hat * self.sigma.to(x_hat.device) + self.mu.to(x_hat.device)


def compute_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    x1 = torch.max(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = torch.max(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = torch.min(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = torch.min(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    union = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp(min=1e-8)


def compute_nli(trajectory: torch.Tensor) -> float:
    if trajectory.shape[0] < 3:
        return 0.0
    v = trajectory[1:] - trajectory[:-1]
    dv = v[1:] - v[:-1]
    return torch.norm(dv, dim=-1).mean().item()
