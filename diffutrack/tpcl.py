import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class MemoryEntry:
    embedding: torch.Tensor
    timestamp: int


class IdentityMemoryBank:
    def __init__(self, max_size: int = 32):
        self.max_size = max_size
        self.entries: List[MemoryEntry] = []

    def push(self, embedding: torch.Tensor, timestamp: int):
        self.entries.append(MemoryEntry(embedding.detach().clone(), timestamp))
        if len(self.entries) > self.max_size:
            self.entries.pop(0)

    def get_prototype(self, current_time: int, gamma: float = 0.10) -> Optional[torch.Tensor]:
        if not self.entries:
            return None
        device = self.entries[0].embedding.device
        weighted_sum = torch.zeros_like(self.entries[0].embedding)
        for entry in self.entries:
            w = torch.exp(torch.tensor(-gamma * (current_time - entry.timestamp),
                                       device=device, dtype=torch.float32))
            weighted_sum = weighted_sum + w * entry.embedding.to(device)
        return F.normalize(weighted_sum, dim=0)

    def get_embeddings_and_deltas(self, current_time: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.entries:
            return torch.empty(0), torch.empty(0)
        embeddings = torch.stack([e.embedding for e in self.entries])
        deltas = torch.tensor([current_time - e.timestamp for e in self.entries],
                              dtype=torch.float32, device=embeddings.device)
        return embeddings, deltas

    def clear(self):
        self.entries.clear()

    def __len__(self):
        return len(self.entries)


class TPCL(nn.Module):
    def __init__(self, gamma: float = 0.10, memory_size: int = 32):
        super().__init__()
        self.gamma = gamma
        self.memory_size = memory_size
        self.banks: dict = {}

    def get_or_create_bank(self, track_id: int) -> IdentityMemoryBank:
        if track_id not in self.banks:
            self.banks[track_id] = IdentityMemoryBank(self.memory_size)
        return self.banks[track_id]

    def update(self, track_id: int, embedding: torch.Tensor, timestamp: int):
        self.get_or_create_bank(track_id).push(embedding, timestamp)

    def get_prototype(self, track_id: int, current_time: int) -> Optional[torch.Tensor]:
        if track_id not in self.banks:
            return None
        return self.banks[track_id].get_prototype(current_time, self.gamma)

    def remove_track(self, track_id: int):
        self.banks.pop(track_id, None)


class TPCLLoss(nn.Module):
    def __init__(self, gamma: float = 0.10, tau: float = 0.07):
        super().__init__()
        self.gamma = gamma
        self.tau = tau

    def forward(self, anchor, positives, pos_deltas, negatives):
        anchor = F.normalize(anchor, dim=-1)
        positives = F.normalize(positives, dim=-1)
        negatives = F.normalize(negatives, dim=-1)
        weights = torch.exp(-self.gamma * pos_deltas)
        pos_sim = torch.sum(anchor.unsqueeze(0) * positives, dim=-1) / self.tau
        neg_sim = torch.sum(anchor.unsqueeze(0) * negatives, dim=-1) / self.tau
        weighted_pos = weights * torch.exp(pos_sim)
        sum_weighted_pos = weighted_pos.sum()
        sum_neg = torch.exp(neg_sim).sum()
        return -torch.log(sum_weighted_pos / (sum_weighted_pos + sum_neg + 1e-8))


class TPCLBatchLoss(nn.Module):
    def __init__(self, gamma: float = 0.10, tau: float = 0.07):
        super().__init__()
        self.gamma = gamma
        self.tau = tau
        self.loss_fn = TPCLLoss(gamma, tau)

    def forward(self, embeddings, identity_ids, timestamps):
        B = embeddings.shape[0]
        embeddings = F.normalize(embeddings, dim=-1)
        total_loss = torch.tensor(0.0, device=embeddings.device)
        count = 0
        for i in range(B):
            pos_mask = (identity_ids == identity_ids[i])
            pos_mask[i] = False
            neg_mask = (identity_ids != identity_ids[i])
            if pos_mask.sum() == 0 or neg_mask.sum() == 0:
                continue
            total_loss = total_loss + self.loss_fn(
                embeddings[i], embeddings[pos_mask],
                (timestamps[i] - timestamps[pos_mask]).float().abs(),
                embeddings[neg_mask],
            )
            count += 1
        if count == 0:
            return torch.tensor(0.0, device=embeddings.device, requires_grad=True)
        return total_loss / count
