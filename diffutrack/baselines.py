import numpy as np
from scipy.optimize import linear_sum_assignment
from typing import List, Dict, Optional


def _iou_matrix(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-8)


class KalmanBoxTracker:
    _count = 0

    def __init__(self, box):
        KalmanBoxTracker._count += 1
        self.id = KalmanBoxTracker._count
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.history = []
        w, h = box[2] - box[0], box[3] - box[1]
        cx, cy = box[0] + w / 2, box[1] + h / 2
        self.x = np.array([cx, cy, w * h, w / max(h, 1e-6), 0, 0, 0], dtype=np.float64)
        self.F = np.eye(7)
        self.F[0, 4] = self.F[1, 5] = self.F[2, 6] = 1
        self.H = np.eye(4, 7)
        self.P = np.eye(7) * 10
        self.P[4:, 4:] *= 100
        self.Q = np.eye(7) * 0.01
        self.Q[4:, 4:] *= 0.01
        self.R = np.eye(4)

    def predict(self):
        if self.x[2] + self.x[6] <= 0:
            self.x[6] = 0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        self.time_since_update += 1
        return self._to_box()

    def update(self, box):
        w, h = box[2] - box[0], box[3] - box[1]
        z = np.array([box[0] + w / 2, box[1] + h / 2, w * h, w / max(h, 1e-6)])
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(7) - K @ self.H) @ self.P
        self.hits += 1
        self.time_since_update = 0
        self.history.append(box.copy())

    def _to_box(self):
        cx, cy, s, r = self.x[:4]
        s = max(s, 1)
        w = np.sqrt(s * r)
        h = s / max(w, 1e-6)
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])

    def get_state(self):
        return self._to_box()

    def get_covariance_2d(self):
        return self.P[:2, :2].copy()


class KalmanTracker:
    def __init__(self, iou_threshold=0.3, max_age=8, min_hits=1):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.trackers: List[KalmanBoxTracker] = []
        self.frame_count = 0
        KalmanBoxTracker._count = 0

    def reset(self):
        self.trackers = []
        self.frame_count = 0
        KalmanBoxTracker._count = 0

    def step(self, detections, scores=None):
        self.frame_count += 1
        predicted, rm = [], []
        for i, t in enumerate(self.trackers):
            p = t.predict()
            if np.any(np.isnan(p)):
                rm.append(i)
            else:
                predicted.append(p)
        for i in reversed(rm):
            self.trackers.pop(i)
        N, M = len(self.trackers), len(detections)
        if N > 0 and M > 0:
            iou = _iou_matrix(np.array(predicted), detections)
            ri, ci = linear_sum_assignment(1 - iou)
            matched = set()
            for r, c in zip(ri, ci):
                if iou[r, c] >= self.iou_threshold:
                    matched.add(c)
                    self.trackers[r].update(detections[c])
            for d in range(M):
                if d not in matched:
                    self.trackers.append(KalmanBoxTracker(detections[d]))
        elif M > 0:
            for d in range(M):
                self.trackers.append(KalmanBoxTracker(detections[d]))
        self.trackers = [t for t in self.trackers if t.time_since_update <= self.max_age]
        return [{"track_id": t.id, "box_xyxy": t.get_state()}
                for t in self.trackers if t.hits >= self.min_hits or self.frame_count <= self.min_hits]


class ByteTrackTracker:
    def __init__(self, high_thresh=0.6, low_thresh=0.1, iou_threshold=0.3, max_age=8):
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.trackers: List[KalmanBoxTracker] = []
        self.frame_count = 0
        KalmanBoxTracker._count = 0

    def reset(self):
        self.trackers = []
        self.frame_count = 0
        KalmanBoxTracker._count = 0

    def step(self, detections, scores):
        self.frame_count += 1
        high_mask = scores >= self.high_thresh
        low_mask = (scores >= self.low_thresh) & (~high_mask)
        high_dets, low_dets = detections[high_mask], detections[low_mask]
        predicted, rm = [], []
        for i, t in enumerate(self.trackers):
            p = t.predict()
            if np.any(np.isnan(p)):
                rm.append(i)
            else:
                predicted.append(p)
        for i in reversed(rm):
            self.trackers.pop(i)
        N = len(self.trackers)
        unmatched_trk = set(range(N))
        if N > 0 and len(high_dets) > 0:
            iou = _iou_matrix(np.array(predicted), high_dets)
            ri, ci = linear_sum_assignment(1 - iou)
            matched_d = set()
            for r, c in zip(ri, ci):
                if iou[r, c] >= self.iou_threshold:
                    unmatched_trk.discard(r)
                    matched_d.add(c)
                    self.trackers[r].update(high_dets[c])
            for d in range(len(high_dets)):
                if d not in matched_d:
                    self.trackers.append(KalmanBoxTracker(high_dets[d]))
        elif len(high_dets) > 0:
            for d in range(len(high_dets)):
                self.trackers.append(KalmanBoxTracker(high_dets[d]))
        remaining = sorted(unmatched_trk)
        if remaining and len(low_dets) > 0:
            rem_pred = np.array([predicted[i] for i in remaining])
            iou2 = _iou_matrix(rem_pred, low_dets)
            r2, c2 = linear_sum_assignment(1 - iou2)
            for ri2, ci2 in zip(r2, c2):
                if iou2[ri2, ci2] >= self.iou_threshold:
                    self.trackers[remaining[ri2]].update(low_dets[ci2])
        self.trackers = [t for t in self.trackers if t.time_since_update <= self.max_age]
        return [{"track_id": t.id, "box_xyxy": t.get_state()} for t in self.trackers if t.hits >= 1]


class OCSORTTracker:
    def __init__(self, iou_threshold=0.3, max_age=8, delta_t=3):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.delta_t = delta_t
        self.trackers: List[KalmanBoxTracker] = []
        self.frame_count = 0
        self.last_obs = {}
        KalmanBoxTracker._count = 0

    def reset(self):
        self.trackers = []
        self.frame_count = 0
        self.last_obs = {}
        KalmanBoxTracker._count = 0

    def step(self, detections, scores=None):
        self.frame_count += 1
        predicted, rm = [], []
        for i, t in enumerate(self.trackers):
            p = t.predict()
            if np.any(np.isnan(p)):
                rm.append(i)
            else:
                predicted.append(p)
        for i in reversed(rm):
            self.trackers.pop(i)
        N, M = len(self.trackers), len(detections)
        if N > 0 and M > 0:
            iou = _iou_matrix(np.array(predicted), detections)
            ri, ci = linear_sum_assignment(1 - iou)
            matched_d = set()
            for r, c in zip(ri, ci):
                if iou[r, c] >= self.iou_threshold:
                    matched_d.add(c)
                    trk = self.trackers[r]
                    if trk.time_since_update > 1 and trk.id in self.last_obs and self.last_obs[trk.id]:
                        trk.update(self.last_obs[trk.id][-1])
                    trk.update(detections[c])
                    self.last_obs.setdefault(trk.id, []).append(detections[c].copy())
                    if len(self.last_obs[trk.id]) > self.delta_t:
                        self.last_obs[trk.id] = self.last_obs[trk.id][-self.delta_t:]
            for d in range(M):
                if d not in matched_d:
                    nt = KalmanBoxTracker(detections[d])
                    self.trackers.append(nt)
                    self.last_obs[nt.id] = [detections[d].copy()]
        elif M > 0:
            for d in range(M):
                nt = KalmanBoxTracker(detections[d])
                self.trackers.append(nt)
                self.last_obs[nt.id] = [detections[d].copy()]
        self.trackers = [t for t in self.trackers if t.time_since_update <= self.max_age]
        return [{"track_id": t.id, "box_xyxy": t.get_state()} for t in self.trackers if t.hits >= 1]
