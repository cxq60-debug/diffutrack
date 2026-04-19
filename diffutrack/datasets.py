import os
import csv
import numpy as np
import torch
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
from torch.utils.data import Dataset

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


def parse_mot_file(filepath, is_gt=True):
    data = defaultdict(list)
    if not os.path.exists(filepath):
        return data
    with open(filepath, "r") as f:
        for row in csv.reader(f):
            if len(row) < 7:
                continue
            frame, obj_id = int(row[0]), int(row[1])
            x, y, w, h = float(row[2]), float(row[3]), float(row[4]), float(row[5])
            conf = float(row[6])
            cls = int(row[7]) if len(row) > 7 else 1
            vis = float(row[8]) if len(row) > 8 else 1.0
            if is_gt and cls != 1:
                continue
            if is_gt and vis < 0.0:
                continue
            data[frame].append({
                "id": obj_id,
                "box": np.array([x, y, x + w, y + h], dtype=np.float32),
                "conf": conf, "vis": vis,
            })
    return dict(data)


def load_mot_sequence(seq_dir):
    gt = parse_mot_file(os.path.join(seq_dir, "gt", "gt.txt"), is_gt=True)
    det = parse_mot_file(os.path.join(seq_dir, "det", "det.txt"), is_gt=False)
    info = {}
    info_path = os.path.join(seq_dir, "seqinfo.ini")
    if os.path.exists(info_path):
        with open(info_path) as f:
            for line in f:
                if "=" in line:
                    k, v = line.strip().split("=", 1)
                    info[k.strip()] = v.strip()
    num_frames = int(info.get("seqLength", 0))
    if num_frames == 0 and gt:
        num_frames = max(gt.keys())
    return gt, det, info, num_frames


def load_dancetrack_sequence(seq_dir):
    gt = parse_mot_file(os.path.join(seq_dir, "gt", "gt.txt"), is_gt=True)
    det = parse_mot_file(os.path.join(seq_dir, "det", "det.txt"), is_gt=False)
    num_frames = max(gt.keys()) if gt else 0
    info = {"seqLength": str(num_frames)}
    return gt, det, info, num_frames


def load_dataset_sequences(dataset_root, dataset_name="MOT17", split="train"):
    split_dir = os.path.join(dataset_root, split)
    if not os.path.exists(split_dir):
        raise FileNotFoundError(f"Split directory not found: {split_dir}")
    seqs = []
    for name in sorted(os.listdir(split_dir)):
        d = os.path.join(split_dir, name)
        if not os.path.isdir(d):
            continue
        if dataset_name in ("MOT17", "MOT20"):
            gt, det, info, nf = load_mot_sequence(d)
        else:
            gt, det, info, nf = load_dancetrack_sequence(d)
        if not gt:
            continue
        seqs.append({"name": name, "dir": d, "gt": gt, "det": det,
                      "info": info, "num_frames": nf})
    if not seqs:
        raise ValueError(f"No valid sequences found in {split_dir}")
    return seqs


def mot_data_to_frames(data, num_frames=None):
    if num_frames is None:
        num_frames = max(data.keys()) if data else 0
    frames = []
    for t in range(1, num_frames + 1):
        if t in data:
            entries = data[t]
            boxes = np.array([e["box"] for e in entries], dtype=np.float32)
            ids = np.array([e["id"] for e in entries], dtype=np.int64)
        else:
            boxes = np.empty((0, 4), dtype=np.float32)
            ids = np.empty(0, dtype=np.int64)
        frames.append({"boxes": boxes, "ids": ids})
    return frames


class MOTTrajectoryDataset:
    def __init__(self, gt_data, min_length=10):
        self.trajectories = {}
        all_entries = defaultdict(list)
        for frame_id, entries in gt_data.items():
            for e in entries:
                all_entries[e["id"]].append((frame_id, e["box"]))
        for obj_id, fb in all_entries.items():
            fb.sort(key=lambda x: x[0])
            if len(fb) >= min_length:
                self.trajectories[obj_id] = fb

    def get_box_states(self, obj_id):
        entries = self.trajectories[obj_id]
        states = []
        for _, box in entries:
            w, h = max(box[2] - box[0], 1), max(box[3] - box[1], 1)
            states.append([box[0] + w / 2, box[1] + h / 2, np.log(w), np.log(h)])
        return np.array(states, dtype=np.float32)

    def get_all_trajectories(self):
        return [self.get_box_states(oid) for oid in self.trajectories]

    def get_identity_ids(self):
        return list(self.trajectories.keys())


def compute_dataset_stats(gt_data):
    ds = MOTTrajectoryDataset(gt_data, min_length=2)
    trajs = ds.get_all_trajectories()
    if not trajs:
        raise ValueError("No trajectories found for computing stats")
    all_s = np.concatenate(trajs, axis=0)
    mu = torch.tensor(all_s.mean(axis=0), dtype=torch.float32)
    sigma = torch.tensor(np.maximum(all_s.std(axis=0), 1e-6), dtype=torch.float32)
    return mu, sigma


def trajectories_to_torch(gt_data, min_length=5):
    ds = MOTTrajectoryDataset(gt_data, min_length=min_length)
    np_trajs = ds.get_all_trajectories()
    if not np_trajs:
        raise ValueError("No trajectories with sufficient length found")
    all_s = np.concatenate(np_trajs, axis=0)
    mu = torch.tensor(all_s.mean(axis=0), dtype=torch.float32)
    sigma = torch.tensor(np.maximum(all_s.std(axis=0), 1e-6), dtype=torch.float32)
    return [torch.tensor(t, dtype=torch.float32) for t in np_trajs], mu, sigma


class MDMTrainingDataset(Dataset):
    def __init__(self, trajectories, history_len=8, mu=None, sigma=None):
        self.history_len = history_len
        self.samples = []
        all_states = torch.cat(trajectories, dim=0)
        self.mu = mu if mu is not None else all_states.mean(dim=0)
        self.sigma = sigma if sigma is not None else all_states.std(dim=0).clamp(min=1e-6)
        for traj in trajectories:
            norm = (traj - self.mu) / self.sigma
            T = norm.shape[0]
            for t in range(history_len, T):
                h = norm[max(0, t - history_len):t]
                L = h.shape[0]
                if L < history_len:
                    h = torch.cat([torch.zeros(history_len - L, 4), h], dim=0)
                    mask = torch.cat([torch.ones(history_len - L, dtype=torch.bool),
                                      torch.zeros(L, dtype=torch.bool)])
                else:
                    mask = torch.zeros(history_len, dtype=torch.bool)
                self.samples.append({"history": h, "target": norm[t], "mask": mask})

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class TPCLImageDataset(Dataset):
    def __init__(self, sequences, crop_size=128, min_track_length=5):
        self.crop_size = crop_size
        self.samples = []
        self._transform = None

        global_id_map = {}
        next_global_id = 0

        for seq in sequences:
            seq_dir = seq["dir"]
            gt_data = seq["gt"]
            track_frames = defaultdict(list)
            for frame_id, entries in gt_data.items():
                for e in entries:
                    track_frames[e["id"]].append((frame_id, e["box"]))

            for local_id, frame_boxes in track_frames.items():
                if len(frame_boxes) < min_track_length:
                    continue
                key = (seq["name"], local_id)
                if key not in global_id_map:
                    global_id_map[key] = next_global_id
                    next_global_id += 1
                gid = global_id_map[key]
                for frame_id, box in frame_boxes:
                    self.samples.append({
                        "seq_dir": seq_dir,
                        "frame_id": frame_id,
                        "box": box,
                        "identity_id": gid,
                        "timestamp": frame_id,
                    })

        self.num_identities = next_global_id

    @property
    def transform(self):
        if self._transform is None:
            try:
                from torchvision import transforms
                self._transform = transforms.Compose([
                    transforms.Resize((self.crop_size, self.crop_size)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225]),
                ])
            except ImportError:
                self._transform = "none"
        return self._transform

    def _load_crop(self, seq_dir, frame_id, box):
        img_dir = os.path.join(seq_dir, "img1")
        img = None
        for ext in [".jpg", ".png"]:
            path = os.path.join(img_dir, f"{frame_id:06d}{ext}")
            if os.path.exists(path) and HAS_PIL:
                img = Image.open(path).convert("RGB")
                break
        if img is None:
            return torch.zeros(3, self.crop_size, self.crop_size)
        W, H = img.size
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        pad = 0.1
        cx1 = max(0, int(x1 - bw * pad))
        cy1 = max(0, int(y1 - bh * pad))
        cx2 = min(W, int(x2 + bw * pad))
        cy2 = min(H, int(y2 + bh * pad))
        crop = img.crop((cx1, cy1, cx2, cy2))
        if self.transform and self.transform != "none":
            return self.transform(crop)
        arr = np.array(crop)
        t = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
        return torch.nn.functional.interpolate(
            t.unsqueeze(0), size=(self.crop_size, self.crop_size),
            mode="bilinear", align_corners=False).squeeze(0)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        crop = self._load_crop(s["seq_dir"], s["frame_id"], s["box"])
        return {
            "image": crop,
            "identity_id": torch.tensor(s["identity_id"], dtype=torch.long),
            "timestamp": torch.tensor(s["timestamp"], dtype=torch.float32),
        }


class TPCLBoxDataset(Dataset):
    """Fallback TPCL dataset using box state features instead of images."""

    def __init__(self, trajectories, num_identities):
        self.samples = []
        for oid in range(num_identities):
            traj = trajectories[oid]
            for t in range(traj.shape[0]):
                self.samples.append({
                    "features": traj[t],
                    "identity_id": torch.tensor(oid, dtype=torch.long),
                    "timestamp": torch.tensor(t, dtype=torch.float32),
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]
