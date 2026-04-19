import torch
import torch.nn.functional as F
import numpy as np
from scipy.optimize import linear_sum_assignment
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

from .utils import BoxState, compute_iou
from .mdm import MotionDiffusionModule
from .tpcl import TPCL


@dataclass
class Track:
    track_id: int
    state_history: List[torch.Tensor] = field(default_factory=list)
    raw_history: List[torch.Tensor] = field(default_factory=list)
    age: int = 0
    hits: int = 0
    time_since_update: int = 0
    is_active: bool = True
    last_detection_box: Optional[torch.Tensor] = None


class DiffuTracker:
    def __init__(self, mdm: MotionDiffusionModule, tpcl: TPCL,
                 box_state: BoxState,
                 motion_weight: float = 0.55, appearance_weight: float = 0.45,
                 motion_gate: float = 0.15, appearance_gate: float = 0.35,
                 patience: int = 8, num_diffusion_samples: int = 1,
                 num_inference_steps: int = 10, history_len: int = 8,
                 conf_threshold: float = 0.5):
        self.mdm = mdm
        self.tpcl = tpcl
        self.box_state = box_state
        self.motion_weight = motion_weight
        self.appearance_weight = appearance_weight
        self.motion_gate = motion_gate
        self.appearance_gate = appearance_gate
        self.patience = patience
        self.num_diffusion_samples = num_diffusion_samples
        self.num_inference_steps = num_inference_steps
        self.history_len = history_len
        self.conf_threshold = conf_threshold
        self.tracks: List[Track] = []
        self.next_id = 1
        self.frame_count = 0

    def reset(self):
        self.tracks = []
        self.next_id = 1
        self.frame_count = 0
        self.tpcl.banks.clear()

    def _build_history_tensor(self, tracks, device):
        B = len(tracks)
        L = self.history_len
        history = torch.zeros(B, L, 4, device=device)
        mask = torch.ones(B, L, dtype=torch.bool, device=device)
        for i, track in enumerate(tracks):
            states = track.state_history[-L:]
            n = len(states)
            if n > 0:
                history[i, L - n:] = torch.stack(states).to(device)
                mask[i, L - n:] = False
        return history, mask

    def _predict_boxes(self, active_tracks, device):
        if not active_tracks:
            return []
        history, mask = self._build_history_tensor(active_tracks, device)
        samples = self.mdm.sample_ddim(
            history, history_mask=mask,
            num_samples=self.num_diffusion_samples,
            num_inference_steps=self.num_inference_steps,
        )
        predicted = []
        for i in range(len(active_tracks)):
            denorm = self.box_state.denormalize(samples[i])
            predicted.append(BoxState.to_xyxy(denorm))
        return predicted

    def _compute_motion_cost(self, predicted_boxes, det_boxes):
        N, M = len(predicted_boxes), det_boxes.shape[0]
        cost = torch.ones(N, M, device=det_boxes.device)
        for j in range(N):
            iou = compute_iou(predicted_boxes[j], det_boxes)
            cost[j] = 1.0 - iou.mean(dim=0)
        return cost

    def _compute_appearance_cost(self, active_tracks, det_embeddings):
        N, M = len(active_tracks), det_embeddings.shape[0]
        cost = torch.ones(N, M, device=det_embeddings.device)
        for j, track in enumerate(active_tracks):
            proto = self.tpcl.get_prototype(track.track_id, self.frame_count)
            if proto is not None:
                cost[j] = 1.0 - F.cosine_similarity(
                    proto.unsqueeze(0).to(det_embeddings.device), det_embeddings, dim=-1)
        return cost

    def step(self, det_boxes_xyxy, det_embeddings, det_scores=None):
        self.frame_count += 1
        device = det_boxes_xyxy.device if det_boxes_xyxy.numel() > 0 else torch.device("cpu")
        M = det_boxes_xyxy.shape[0]

        if det_scores is not None and M > 0:
            keep = det_scores >= self.conf_threshold
            det_boxes_xyxy = det_boxes_xyxy[keep]
            det_embeddings = det_embeddings[keep]
            det_scores = det_scores[keep]
            M = det_boxes_xyxy.shape[0]

        active_tracks = [t for t in self.tracks if t.is_active]
        N = len(active_tracks)
        outputs = []

        if N == 0 and M == 0:
            return outputs

        if N > 0:
            self.mdm.eval()
            predicted_boxes = self._predict_boxes(active_tracks, device)

            if M > 0:
                motion_cost = self._compute_motion_cost(predicted_boxes, det_boxes_xyxy)
                appearance_cost = self._compute_appearance_cost(active_tracks, det_embeddings)
                fused = self.motion_weight * motion_cost + self.appearance_weight * appearance_cost

                LARGE = 1e5
                mot_bad = motion_cost > (1.0 - self.motion_gate)
                app_bad = appearance_cost > (1.0 - self.appearance_gate)
                fused[mot_bad & app_bad] = LARGE

                row_ind, col_ind = linear_sum_assignment(fused.cpu().numpy())
                matched_t, matched_d = set(), set()
                for r, c in zip(row_ind, col_ind):
                    if fused[r, c].item() < 1e4:
                        matched_t.add(r)
                        matched_d.add(c)
                        track = active_tracks[r]
                        det_state = BoxState.from_xyxy(det_boxes_xyxy[c:c+1]).squeeze(0)
                        track.state_history.append(self.box_state.normalize(det_state))
                        track.raw_history.append(det_state)
                        track.last_detection_box = det_boxes_xyxy[c]
                        track.time_since_update = 0
                        track.hits += 1
                        track.age += 1
                        self.tpcl.update(track.track_id, det_embeddings[c], self.frame_count)
                        outputs.append({"track_id": track.track_id,
                                        "box_xyxy": det_boxes_xyxy[c].cpu(),
                                        "score": det_scores[c].item() if det_scores is not None else 1.0})

                for j in range(N):
                    if j not in matched_t:
                        self._handle_unmatched_track(active_tracks[j], predicted_boxes[j], outputs)

                for c in range(M):
                    if c not in matched_d:
                        self._init_track(det_boxes_xyxy[c], det_embeddings[c],
                                         det_scores[c] if det_scores is not None else None, outputs)
            else:
                for j, track in enumerate(active_tracks):
                    self._handle_unmatched_track(track, predicted_boxes[j], outputs)
        else:
            for c in range(M):
                self._init_track(det_boxes_xyxy[c], det_embeddings[c],
                                 det_scores[c] if det_scores is not None else None, outputs)

        for track in self.tracks:
            if len(track.state_history) > self.history_len:
                track.state_history = track.state_history[-self.history_len:]
                track.raw_history = track.raw_history[-self.history_len:]
        return outputs

    def _handle_unmatched_track(self, track, pred_boxes_xyxy, outputs):
        track.time_since_update += 1
        track.age += 1
        if track.time_since_update <= self.patience:
            mean_xyxy = pred_boxes_xyxy.mean(dim=0)
            state = BoxState.from_xyxy(mean_xyxy.unsqueeze(0)).squeeze(0)
            track.state_history.append(self.box_state.normalize(state))
            track.raw_history.append(state)
            outputs.append({"track_id": track.track_id, "box_xyxy": mean_xyxy.cpu(), "score": 0.0})
        else:
            track.is_active = False
            self.tpcl.remove_track(track.track_id)

    def _init_track(self, box_xyxy, embedding, score, outputs):
        tid = self.next_id
        self.next_id += 1
        state = BoxState.from_xyxy(box_xyxy.unsqueeze(0)).squeeze(0)
        track = Track(track_id=tid, state_history=[self.box_state.normalize(state)],
                      raw_history=[state], hits=1, age=1, last_detection_box=box_xyxy)
        self.tracks.append(track)
        self.tpcl.update(tid, embedding, self.frame_count)
        outputs.append({"track_id": tid, "box_xyxy": box_xyxy.cpu(),
                        "score": score.item() if score is not None else 1.0})

    def get_active_track_ids(self):
        return [t.track_id for t in self.tracks if t.is_active]
