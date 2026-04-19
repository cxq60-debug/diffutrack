import time
import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Optional, Tuple
from collections import defaultdict
from dataclasses import dataclass

from .utils import BoxState, compute_iou, compute_nli
from .mdm import MotionDiffusionModule
from .tpcl import TPCL
from .appearance import AppearanceEncoder, extract_crops, load_frame_image
from .tracker import DiffuTracker
from .baselines import KalmanTracker, ByteTrackTracker, OCSORTTracker
from .metrics import evaluate_mot, print_metrics
from .train import train_mdm, train_tpcl_with_images, train_tpcl_with_boxes
from .datasets import (
    load_dataset_sequences, mot_data_to_frames, trajectories_to_torch,
    MDMTrainingDataset, TPCLImageDataset, TPCLBoxDataset, MOTTrajectoryDataset,
    compute_dataset_stats,
)


@dataclass
class ExperimentConfig:
    state_dim: int = 4
    hidden_dim: int = 256
    cond_dim: int = 128
    denoiser_depth: int = 4
    enc_layers: int = 2
    enc_heads: int = 4
    num_diffusion_steps: int = 100
    num_inference_steps: int = 10
    history_len: int = 8
    num_diffusion_samples: int = 3
    embed_dim: int = 256
    memory_size: int = 32
    gamma: float = 0.10
    tau: float = 0.07
    motion_weight: float = 0.55
    appearance_weight: float = 0.45
    motion_gate: float = 0.15
    appearance_gate: float = 0.35
    patience: int = 8
    lr: float = 1e-4
    batch_size: int = 128
    mdm_epochs: int = 50
    tpcl_epochs: int = 50
    seed: int = 42
    fast_mode: bool = False

    dataset_root: str = ""
    dataset_name: str = "MOT17"
    train_split: str = "train"
    eval_split: str = "train"
    device: str = "cpu"

    def get_mdm_config(self):
        if self.fast_mode:
            return dict(state_dim=4, hidden_dim=64, cond_dim=32,
                        depth=2, enc_layers=1, enc_heads=2,
                        num_diffusion_steps=50, history_len=self.history_len)
        return dict(state_dim=self.state_dim, hidden_dim=self.hidden_dim,
                    cond_dim=self.cond_dim, depth=self.denoiser_depth,
                    enc_layers=self.enc_layers, enc_heads=self.enc_heads,
                    num_diffusion_steps=self.num_diffusion_steps,
                    history_len=self.history_len)


def _load_sequences(config: ExperimentConfig, split=None):
    split = split or config.train_split
    return load_dataset_sequences(config.dataset_root, config.dataset_name, split)


def _merge_gt_det(sequences):
    gt_all, det_all = {}, {}
    offset = 0
    for seq in sequences:
        nf = seq["num_frames"]
        for f, entries in seq["gt"].items():
            gt_all[f + offset] = entries
        for f, entries in seq["det"].items():
            det_all[f + offset] = entries
        offset += nf + 1
    return gt_all, det_all, offset


def _has_images(sequences):
    import os
    for seq in sequences:
        img_dir = os.path.join(seq["dir"], "img1")
        if os.path.isdir(img_dir) and os.listdir(img_dir):
            return True
    return False


def _train_mdm_from_gt(gt_data, config):
    torch_trajs, mu, sigma = trajectories_to_torch(gt_data)
    box_state = BoxState(mu=mu, sigma=sigma)
    ds = MDMTrainingDataset(torch_trajs, history_len=config.history_len, mu=mu, sigma=sigma)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=min(config.batch_size, len(ds)), shuffle=True, drop_last=True)
    mdm = MotionDiffusionModule(**config.get_mdm_config())
    epochs = config.mdm_epochs
    res = train_mdm(mdm, loader, num_epochs=epochs, lr=config.lr,
                    device=config.device, verbose=True)
    return mdm, box_state, torch_trajs, res["losses"]


def _train_appearance_encoder(sequences, config, use_images=True):
    if use_images:
        ds = TPCLImageDataset(sequences, crop_size=128, min_track_length=5)
        loader = torch.utils.data.DataLoader(
            ds, batch_size=min(config.batch_size, len(ds)),
            shuffle=True, drop_last=True, num_workers=4)
        encoder = AppearanceEncoder(embed_dim=config.embed_dim, input_size=128)
        res = train_tpcl_with_images(encoder, loader, gamma=config.gamma, tau=config.tau,
                                     num_epochs=config.tpcl_epochs, lr=config.lr,
                                     device=config.device, verbose=True)
    else:
        gt_merged, _, _ = _merge_gt_det(sequences)
        torch_trajs, mu, sigma = trajectories_to_torch(gt_merged)
        ds = TPCLBoxDataset(torch_trajs, num_identities=len(torch_trajs))
        loader = torch.utils.data.DataLoader(
            ds, batch_size=min(config.batch_size, len(ds)), shuffle=True, drop_last=True)
        from torch import nn
        encoder = nn.Sequential(
            nn.Linear(4, 128), nn.ReLU(), nn.Linear(128, config.embed_dim))
        res = train_tpcl_with_boxes(encoder, loader, gamma=config.gamma, tau=config.tau,
                                    num_epochs=config.tpcl_epochs, lr=config.lr,
                                    device=config.device, verbose=True)
    return encoder, res["losses"]


def _run_baseline(tracker, det_data, num_frames):
    preds = []
    for t in range(1, num_frames + 1):
        dets = det_data.get(t, [])
        boxes = np.array([d["box"] for d in dets]) if dets else np.empty((0, 4))
        scores = np.array([d["conf"] for d in dets]) if dets else np.empty(0)
        outs = tracker.step(boxes, scores)
        if outs:
            preds.append({"boxes": np.array([o["box_xyxy"] for o in outs]),
                          "ids": np.array([o["track_id"] for o in outs])})
        else:
            preds.append({"boxes": np.empty((0, 4)), "ids": np.empty(0, dtype=np.int64)})
    return preds


def _run_diffutrack_on_sequence(tracker, encoder, seq, box_state, config, use_images=True):
    preds = []
    fb_frames = fb_episodes = reassoc = failed = total_out = 0
    fb_lengths = []
    in_fb = {}
    encoder.eval()
    tracker.mdm.eval()
    det_data = seq["det"]
    nf = seq["num_frames"]
    device = torch.device(config.device)
    embed_dim = config.embed_dim

    for t in range(1, nf + 1):
        dets = det_data.get(t, [])
        if dets:
            db = torch.tensor(np.array([d["box"] for d in dets]), dtype=torch.float32)
            ds = torch.tensor(np.array([d["conf"] for d in dets]), dtype=torch.float32)
            if use_images:
                frame_img = load_frame_image(seq["dir"], t)
                if frame_img is not None:
                    crops = extract_crops(frame_img, db.numpy())
                    with torch.no_grad():
                        de = encoder.encode_crops(crops).to(device)
                else:
                    de = torch.zeros(len(dets), embed_dim, device=device)
            else:
                with torch.no_grad():
                    de = F.normalize(encoder(BoxState.from_xyxy(db).to(device)), dim=-1)
        else:
            db = torch.empty(0, 4)
            de = torch.empty(0, embed_dim)
            ds = torch.empty(0)
        outs = tracker.step(db.to(device), de, ds.to(device))
        for o in outs:
            tid = o["track_id"]
            if o["score"] == 0.0:
                fb_frames += 1
                if tid not in in_fb:
                    in_fb[tid] = 0
                    fb_episodes += 1
                in_fb[tid] += 1
            else:
                if tid in in_fb:
                    fb_lengths.append(in_fb.pop(tid))
                    reassoc += 1
            total_out += 1
        if outs:
            preds.append({
                "boxes": np.array([o["box_xyxy"].numpy() if hasattr(o["box_xyxy"], "numpy")
                                   else np.array(o["box_xyxy"]) for o in outs]),
                "ids": np.array([o["track_id"] for o in outs])})
        else:
            preds.append({"boxes": np.empty((0, 4)), "ids": np.empty(0, dtype=np.int64)})

    for tid, l in in_fb.items():
        fb_lengths.append(l)
        failed += 1
    fb_stats = {
        "fallback_frame_pct": fb_frames / max(total_out, 1) * 100,
        "fallback_track_pct": fb_episodes / max(len(tracker.tracks), 1) * 100,
        "mean_fb_len": np.mean(fb_lengths) if fb_lengths else 0,
        "median_fb_len": np.median(fb_lengths) if fb_lengths else 0,
        "reassoc_pct": reassoc / max(fb_episodes, 1) * 100,
        "failed_pct": failed / max(fb_episodes, 1) * 100,
    }
    return preds, fb_stats


def _run_diffutrack_merged(tracker, encoder, det_data, num_frames, box_state, config,
                           use_images=False, seq_dir=None):
    preds = []
    fb_frames = fb_episodes = reassoc = failed = total_out = 0
    fb_lengths = []
    in_fb = {}
    encoder.eval()
    tracker.mdm.eval()
    device = torch.device(config.device)
    embed_dim = config.embed_dim

    for t in range(1, num_frames + 1):
        dets = det_data.get(t, [])
        if dets:
            db = torch.tensor(np.array([d["box"] for d in dets]), dtype=torch.float32)
            ds = torch.tensor(np.array([d["conf"] for d in dets]), dtype=torch.float32)
            if use_images and seq_dir:
                frame_img = load_frame_image(seq_dir, t)
                if frame_img is not None:
                    crops = extract_crops(frame_img, db.numpy())
                    with torch.no_grad():
                        de = encoder.encode_crops(crops).to(device)
                else:
                    de = torch.zeros(len(dets), embed_dim, device=device)
            else:
                with torch.no_grad():
                    box_feats = BoxState.from_xyxy(db).to(device)
                    de = F.normalize(encoder(box_feats), dim=-1)
        else:
            db = torch.empty(0, 4)
            de = torch.empty(0, embed_dim)
            ds = torch.empty(0)
        outs = tracker.step(db.to(device), de, ds.to(device))
        for o in outs:
            tid = o["track_id"]
            if o["score"] == 0.0:
                fb_frames += 1
                if tid not in in_fb:
                    in_fb[tid] = 0
                    fb_episodes += 1
                in_fb[tid] += 1
            else:
                if tid in in_fb:
                    fb_lengths.append(in_fb.pop(tid))
                    reassoc += 1
            total_out += 1
        if outs:
            preds.append({
                "boxes": np.array([o["box_xyxy"].numpy() if hasattr(o["box_xyxy"], "numpy")
                                   else np.array(o["box_xyxy"]) for o in outs]),
                "ids": np.array([o["track_id"] for o in outs])})
        else:
            preds.append({"boxes": np.empty((0, 4)), "ids": np.empty(0, dtype=np.int64)})

    for tid, l in in_fb.items():
        fb_lengths.append(l)
        failed += 1
    fb_stats = {
        "fallback_frame_pct": fb_frames / max(total_out, 1) * 100,
        "fallback_track_pct": fb_episodes / max(len(tracker.tracks), 1) * 100,
        "mean_fb_len": np.mean(fb_lengths) if fb_lengths else 0,
        "median_fb_len": np.median(fb_lengths) if fb_lengths else 0,
        "reassoc_pct": reassoc / max(fb_episodes, 1) * 100,
        "failed_pct": failed / max(fb_episodes, 1) * 100,
    }
    return preds, fb_stats


def _make_tracker(mdm, box_state, config, gamma=None, appearance_weight=None,
                  num_inference_steps=None):
    tpcl = TPCL(gamma=gamma or config.gamma, memory_size=config.memory_size)
    return DiffuTracker(
        mdm=mdm, tpcl=tpcl, box_state=box_state,
        motion_weight=config.motion_weight,
        appearance_weight=appearance_weight if appearance_weight is not None else config.appearance_weight,
        motion_gate=config.motion_gate, appearance_gate=config.appearance_gate,
        patience=config.patience, num_diffusion_samples=config.num_diffusion_samples,
        num_inference_steps=num_inference_steps or config.num_inference_steps,
        history_len=config.history_len, conf_threshold=0.3)


# ========== Experiment 1: Main Comparison ==========

def experiment_main_comparison(config):
    print("\n" + "=" * 60)
    print("  EXP 1: Main Benchmark Comparison")
    print("=" * 60)

    sequences = _load_sequences(config, config.eval_split)
    use_images = _has_images(sequences)
    gt_merged, det_merged, total_frames = _merge_gt_det(sequences)
    gt_frames = mot_data_to_frames(gt_merged, total_frames)

    print(f"  Loaded {len(sequences)} sequences, {total_frames} total frames")
    print(f"  Image crops: {'yes' if use_images else 'no (box features)'}")

    train_seqs = _load_sequences(config, config.train_split)
    train_gt, _, _ = _merge_gt_det(train_seqs)

    print("\n  Training MDM...")
    mdm, box_state, torch_trajs, _ = _train_mdm_from_gt(train_gt, config)
    print("  Training appearance encoder...")
    encoder, _ = _train_appearance_encoder(train_seqs, config, use_images=use_images)

    results = {}
    for name, tracker in [
        ("Kalman", KalmanTracker(max_age=config.patience)),
        ("ByteTrack", ByteTrackTracker(max_age=config.patience)),
        ("OC-SORT", OCSORTTracker(max_age=config.patience)),
    ]:
        print(f"  Running {name}...")
        preds = _run_baseline(tracker, det_merged, total_frames)
        results[name] = evaluate_mot(gt_frames, preds)
        print_metrics(results[name], name)

    print("  Running DiffuTrack...")
    all_dt_preds = []
    all_fb = defaultdict(float)
    for seq in sequences:
        dt = _make_tracker(mdm, box_state, config)
        preds, fb = _run_diffutrack_on_sequence(dt, encoder, seq, box_state, config, use_images)
        all_dt_preds.extend(preds)
        for k, v in fb.items():
            all_fb[k] += v
    for k in all_fb:
        all_fb[k] /= len(sequences)
    results["DiffuTrack"] = evaluate_mot(gt_frames, all_dt_preds)
    results["DiffuTrack"]["_fb"] = dict(all_fb)
    print_metrics(results["DiffuTrack"], "DiffuTrack")

    print(f"\n  {'Method':<14} {'HOTA':>6} {'DetA':>6} {'AssA':>6} {'MOTA':>6} {'IDF1':>6} {'IDSW':>5} {'Frag':>5}")
    for n in ["Kalman", "ByteTrack", "OC-SORT", "DiffuTrack"]:
        r = results[n]
        print(f"  {n:<14} {r['HOTA']:6.1f} {r['DetA']:6.1f} {r['AssA']:6.1f} "
              f"{r['MOTA']:6.1f} {r['IDF1']:6.1f} {r['IDSW']:5} {r['Frag']:5}")
    return results


# ========== Experiment 2: Component Ablation ==========

def experiment_component_ablation(config, num_seeds=3):
    print("\n" + "=" * 60)
    print("  EXP 2: Component Ablation (MDM x TPCL)")
    print("=" * 60)

    sequences = _load_sequences(config, config.eval_split)
    use_images = _has_images(sequences)
    gt_merged, det_merged, total_frames = _merge_gt_det(sequences)
    gt_frames = mot_data_to_frames(gt_merged, total_frames)
    train_seqs = _load_sequences(config, config.train_split)
    train_gt, _, _ = _merge_gt_det(train_seqs)

    variants = [
        ("Kalman+CE", False, False),
        ("MDM+CE", True, False),
        ("Kalman+TPCL", False, True),
        ("MDM+TPCL", True, True),
    ]
    all_res = {}
    for vname, use_mdm, use_tpcl in variants:
        seed_res = {"HOTA": [], "AssA": [], "IDF1": []}
        for s in range(num_seeds):
            torch.manual_seed(config.seed + s * 100)
            np.random.seed(config.seed + s * 100)
            if use_mdm:
                mdm, bs, tt, _ = _train_mdm_from_gt(train_gt, config)
                if use_tpcl:
                    enc, _ = _train_appearance_encoder(train_seqs, config, use_images=use_images)
                else:
                    enc = AppearanceEncoder(embed_dim=config.embed_dim)
                aw = config.appearance_weight if use_tpcl else 0.0
                dt = _make_tracker(mdm, bs, config, appearance_weight=aw)
                preds, _ = _run_diffutrack_merged(dt, enc, det_merged, total_frames, bs, config,
                                                  use_images=use_images)
            else:
                kf = KalmanTracker(max_age=config.patience)
                preds = _run_baseline(kf, det_merged, total_frames)
            m = evaluate_mot(gt_frames, preds)
            for k in seed_res:
                seed_res[k].append(m[k])
        ms = {k: (np.mean(v), np.std(v)) for k, v in seed_res.items()}
        all_res[vname] = ms
        print(f"  {vname:<14} HOTA:{ms['HOTA'][0]:5.1f}±{ms['HOTA'][1]:.1f} "
              f"AssA:{ms['AssA'][0]:5.1f}±{ms['AssA'][1]:.1f} IDF1:{ms['IDF1'][0]:5.1f}±{ms['IDF1'][1]:.1f}")
    return all_res


# ========== Experiment 3: Output Strategy ==========

def experiment_output_strategy(config, num_seeds=3):
    print("\n" + "=" * 60)
    print("  EXP 3: Output Strategy Ablation")
    print("=" * 60)

    sequences = _load_sequences(config, config.eval_split)
    use_images = _has_images(sequences)
    gt_merged, det_merged, total_frames = _merge_gt_det(sequences)
    gt_frames = mot_data_to_frames(gt_merged, total_frames)
    train_seqs = _load_sequences(config, config.train_split)
    train_gt, _, _ = _merge_gt_det(train_seqs)

    all_res = {}
    for strategy in ["pure_diffusion", "fused"]:
        seed_res = {"HOTA": [], "DetA": [], "AssA": []}
        for s in range(num_seeds):
            torch.manual_seed(config.seed + s * 100)
            np.random.seed(config.seed + s * 100)
            mdm, bs, tt, _ = _train_mdm_from_gt(train_gt, config)
            enc, _ = _train_appearance_encoder(train_seqs, config, use_images=use_images)
            dt = _make_tracker(mdm, bs, config)
            if strategy == "pure_diffusion":
                preds = _run_diffutrack_pure(dt, enc, det_merged, total_frames, bs, config,
                                             use_images=use_images)
            else:
                preds, _ = _run_diffutrack_merged(dt, enc, det_merged, total_frames, bs, config,
                                                  use_images=use_images)
            m = evaluate_mot(gt_frames, preds)
            for k in seed_res:
                seed_res[k].append(m[k])
        label = "Pure Diffusion" if strategy == "pure_diffusion" else "Fused (Det+Gen)"
        ms = {k: (np.mean(v), np.std(v)) for k, v in seed_res.items()}
        all_res[label] = ms
        print(f"  {label:<18} DetA:{ms['DetA'][0]:5.1f}±{ms['DetA'][1]:.1f} "
              f"AssA:{ms['AssA'][0]:5.1f}±{ms['AssA'][1]:.1f} HOTA:{ms['HOTA'][0]:5.1f}±{ms['HOTA'][1]:.1f}")
    return all_res


def _run_diffutrack_pure(tracker, encoder, det_data, nf, box_state, config, use_images=False):
    preds = []
    encoder.eval()
    tracker.mdm.eval()
    device = torch.device(config.device)
    embed_dim = config.embed_dim

    for t in range(1, nf + 1):
        dets = det_data.get(t, [])
        active = [tr for tr in tracker.tracks if tr.is_active]
        diff_boxes = {}
        if active:
            pb = tracker._predict_boxes(active, device)
            for i, tr in enumerate(active):
                if i < len(pb):
                    diff_boxes[tr.track_id] = pb[i].mean(dim=0)
        if dets:
            db = torch.tensor(np.array([d["box"] for d in dets]), dtype=torch.float32)
            ds = torch.tensor(np.array([d["conf"] for d in dets]), dtype=torch.float32)
            with torch.no_grad():
                box_feats = BoxState.from_xyxy(db).to(device)
                de = F.normalize(encoder(box_feats), dim=-1) if not use_images else \
                    torch.zeros(len(dets), embed_dim, device=device)
        else:
            db = torch.empty(0, 4)
            de = torch.empty(0, embed_dim)
            ds = torch.empty(0)
        outs = tracker.step(db.to(device), de, ds.to(device))
        for o in outs:
            if o["track_id"] in diff_boxes:
                o["box_xyxy"] = diff_boxes[o["track_id"]].cpu().numpy()
        if outs:
            preds.append({
                "boxes": np.array([o["box_xyxy"].numpy() if hasattr(o["box_xyxy"], "numpy")
                                   else np.array(o["box_xyxy"]) for o in outs]),
                "ids": np.array([o["track_id"] for o in outs])})
        else:
            preds.append({"boxes": np.empty((0, 4)), "ids": np.empty(0, dtype=np.int64)})
    return preds


# ========== Experiment 4: Gamma Sensitivity ==========

def experiment_gamma_sensitivity(config):
    print("\n" + "=" * 60)
    print("  EXP 4: Gamma Sensitivity")
    print("=" * 60)

    sequences = _load_sequences(config, config.eval_split)
    use_images = _has_images(sequences)
    gt_merged, det_merged, total_frames = _merge_gt_det(sequences)
    gt_frames = mot_data_to_frames(gt_merged, total_frames)
    train_seqs = _load_sequences(config, config.train_split)
    train_gt, _, _ = _merge_gt_det(train_seqs)

    mdm, bs, tt, _ = _train_mdm_from_gt(train_gt, config)
    enc, _ = _train_appearance_encoder(train_seqs, config, use_images=use_images)

    gammas = [0.02, 0.05, 0.10, 0.20]
    results = {}
    print(f"\n  {'gamma':<8} {'HOTA':>6} {'AssA':>6} {'IDF1':>6}")
    for g in gammas:
        dt = _make_tracker(mdm, bs, config, gamma=g)
        preds, _ = _run_diffutrack_merged(dt, enc, det_merged, total_frames, bs, config,
                                          use_images=use_images)
        m = evaluate_mot(gt_frames, preds)
        results[g] = m
        print(f"  {g:<8.2f} {m['HOTA']:6.1f} {m['AssA']:6.1f} {m['IDF1']:6.1f}")
    return results


# ========== Experiment 5: NLI Bucketing ==========

def experiment_nli_bucketing(config):
    print("\n" + "=" * 60)
    print("  EXP 5: NLI Bucketing")
    print("=" * 60)

    sequences = _load_sequences(config, config.eval_split)
    use_images = _has_images(sequences)
    gt_merged, det_merged, total_frames = _merge_gt_det(sequences)
    train_seqs = _load_sequences(config, config.train_split)
    train_gt, _, _ = _merge_gt_det(train_seqs)

    traj_ds = MOTTrajectoryDataset(gt_merged, min_length=10)
    nli_map = {}
    for oid in traj_ds.get_identity_ids():
        centers = traj_ds.get_box_states(oid)[:, :2]
        nli_map[oid] = compute_nli(torch.tensor(centers))
    sorted_ids = sorted(nli_map.keys(), key=lambda x: nli_map[x])
    n = len(sorted_ids)
    if n < 3:
        print("  Not enough trajectories for bucketing")
        return {}
    buckets = {
        "Low": sorted_ids[:n // 3],
        "Medium": sorted_ids[n // 3:2 * n // 3],
        "High": sorted_ids[2 * n // 3:],
    }

    mdm, bs, tt, _ = _train_mdm_from_gt(train_gt, config)
    enc, _ = _train_appearance_encoder(train_seqs, config, use_images=use_images)

    def filter_data(data, ids):
        s = set(ids)
        return {f: [e for e in entries if e["id"] in s] for f, entries in data.items()}

    results = {}
    print(f"\n  {'Bucket':<8} {'Method':<14} {'HOTA':>6} {'AssA':>6} {'IDF1':>6}")
    for bname, bids in buckets.items():
        gtf = filter_data(gt_merged, bids)
        dtf = filter_data(det_merged, bids)
        gt_frames = mot_data_to_frames(gtf, total_frames)
        br = {}
        for mname, trk in [("ByteTrack", ByteTrackTracker(max_age=config.patience)),
                            ("OC-SORT", OCSORTTracker(max_age=config.patience))]:
            preds = _run_baseline(trk, dtf, total_frames)
            br[mname] = evaluate_mot(gt_frames, preds)
        dt = _make_tracker(mdm, bs, config)
        dpreds, _ = _run_diffutrack_merged(dt, enc, dtf, total_frames, bs, config,
                                           use_images=use_images)
        br["DiffuTrack"] = evaluate_mot(gt_frames, dpreds)
        results[bname] = br
        for mn in ["ByteTrack", "OC-SORT", "DiffuTrack"]:
            r = br[mn]
            print(f"  {bname if mn == 'ByteTrack' else '':<8} {mn:<14} "
                  f"{r['HOTA']:6.1f} {r['AssA']:6.1f} {r['IDF1']:6.1f}")
    return results


# ========== Experiment 6: Uncertainty Coverage ==========

def experiment_uncertainty_coverage(config):
    print("\n" + "=" * 60)
    print("  EXP 6: Uncertainty Coverage")
    print("=" * 60)

    train_seqs = _load_sequences(config, config.train_split)
    train_gt, _, _ = _merge_gt_det(train_seqs)

    mdm, bs, tt, _ = _train_mdm_from_gt(train_gt, config)
    mdm.eval()
    levels = np.arange(0.1, 1.0, 0.1)
    S = 20

    diff_cov, diff_ade = _coverage_diffusion(mdm, bs, tt, config.history_len, S, levels)
    kf_cov, kf_ade = _coverage_kalman(tt, bs, levels)

    print(f"\n  {'Method':<28} {'ADE':>6} {'CR@50':>7} {'CR@80':>7} {'CR@90':>7}")
    print(f"  {'Kalman':<28} {kf_ade:6.1f} {kf_cov.get(0.5,0)*100:6.1f}% "
          f"{kf_cov.get(0.8,0)*100:6.1f}% {kf_cov.get(0.9,0)*100:6.1f}%")
    print(f"  {'DiffuTrack':<28} {diff_ade:6.1f} {diff_cov.get(0.5,0)*100:6.1f}% "
          f"{diff_cov.get(0.8,0)*100:6.1f}% {diff_cov.get(0.9,0)*100:6.1f}%")
    return {
        "target_levels": levels.tolist(),
        "diffusion_cov": diff_cov, "diffusion_ade": diff_ade,
        "kalman_cov": kf_cov, "kalman_ade": kf_ade,
    }


def _coverage_diffusion(mdm, bs, trajs, hl, S, levels):
    counts = defaultdict(int)
    total = ade = 0.0
    for traj in trajs:
        nt = bs.normalize(traj)
        T = nt.shape[0]
        for t in range(hl, T):
            h = nt[max(0, t - hl):t].unsqueeze(0)
            L = h.shape[1]
            if L < hl:
                h = torch.cat([torch.zeros(1, hl - L, 4), h], dim=1)
                m = torch.cat([torch.ones(1, hl - L, dtype=torch.bool),
                               torch.zeros(1, L, dtype=torch.bool)], dim=1)
            else:
                m = torch.zeros(1, hl, dtype=torch.bool)
            samp = mdm.sample_ddim(h, m, num_samples=S, num_inference_steps=5).squeeze(0)
            gt_c = nt[t, :2]
            sc = samp[:, :2]
            mean_p = sc.mean(dim=0)
            dgt = bs.denormalize(nt[t])[:2]
            dp = bs.denormalize(torch.cat([mean_p, torch.zeros(2)]))[:2]
            ade += (dgt - dp).norm().item()
            for p in levels:
                sq = p ** 0.5
                lo = torch.quantile(sc, (1 - sq) / 2, dim=0)
                hi = torch.quantile(sc, 1 - (1 - sq) / 2, dim=0)
                if (gt_c >= lo).all() and (gt_c <= hi).all():
                    counts[round(float(p), 1)] += 1
            total += 1
    cov = {round(float(p), 1): counts.get(round(float(p), 1), 0) / max(total, 1) for p in levels}
    return cov, ade / max(total, 1)


def _coverage_kalman(trajs, bs, levels):
    from scipy.stats import norm as snorm
    counts = defaultdict(int)
    total = ade = 0.0
    pn_std = 5.0
    for traj in trajs:
        T = traj.shape[0]
        for t in range(2, T):
            pred_c = traj[t - 1, :2] + (traj[t - 1, :2] - traj[t - 2, :2])
            gt_c = traj[t, :2]
            err = (gt_c - pred_c).numpy()
            dgt = bs.denormalize(traj[t])[:2]
            dp = bs.denormalize(torch.cat([pred_c, traj[t - 1, 2:]]))[:2]
            ade += np.linalg.norm((dgt - dp).numpy())
            for p in levels:
                z = snorm.ppf((1 + p ** 0.5) / 2)
                hw = z * pn_std
                if abs(err[0]) <= hw and abs(err[1]) <= hw:
                    counts[round(float(p), 1)] += 1
            total += 1
    cov = {round(float(p), 1): counts.get(round(float(p), 1), 0) / max(total, 1) for p in levels}
    return cov, ade / max(total, 1)


# ========== Experiment 7: DDIM Steps ==========

def experiment_ddim_steps(config):
    print("\n" + "=" * 60)
    print("  EXP 7: DDIM Step Sensitivity")
    print("=" * 60)

    sequences = _load_sequences(config, config.eval_split)
    use_images = _has_images(sequences)
    gt_merged, det_merged, total_frames = _merge_gt_det(sequences)
    gt_frames = mot_data_to_frames(gt_merged, total_frames)
    train_seqs = _load_sequences(config, config.train_split)
    train_gt, _, _ = _merge_gt_det(train_seqs)

    mdm, bs, tt, _ = _train_mdm_from_gt(train_gt, config)
    enc, _ = _train_appearance_encoder(train_seqs, config, use_images=use_images)

    steps = [1, 3, 5, 10, 20]
    results = {}
    print(f"\n  {'Steps':>5} {'HOTA':>6} {'AssA':>6} {'IDF1':>6}")
    for K in steps:
        dt = _make_tracker(mdm, bs, config, num_inference_steps=K)
        preds, _ = _run_diffutrack_merged(dt, enc, det_merged, total_frames, bs, config,
                                          use_images=use_images)
        m = evaluate_mot(gt_frames, preds)
        results[K] = m
        print(f"  {K:>5} {m['HOTA']:6.1f} {m['AssA']:6.1f} {m['IDF1']:6.1f}")
    return results


# ========== Experiment 8: Fallback Statistics ==========

def experiment_fallback_stats(config):
    print("\n" + "=" * 60)
    print("  EXP 8: Diffusion Fallback Statistics")
    print("=" * 60)

    sequences = _load_sequences(config, config.eval_split)
    use_images = _has_images(sequences)
    train_seqs = _load_sequences(config, config.train_split)
    train_gt, _, _ = _merge_gt_det(train_seqs)

    mdm, bs, tt, _ = _train_mdm_from_gt(train_gt, config)
    enc, _ = _train_appearance_encoder(train_seqs, config, use_images=use_images)

    all_fb = defaultdict(list)
    for seq in sequences:
        dt = _make_tracker(mdm, bs, config)
        _, fb = _run_diffutrack_on_sequence(dt, enc, seq, bs, config, use_images)
        for k, v in fb.items():
            all_fb[k].append(v)

    fb_avg = {k: np.mean(v) for k, v in all_fb.items()}
    print(f"\n  Frames using continuation:  {fb_avg.get('fallback_frame_pct', 0):.1f}%")
    print(f"  Tracks invoking fallback:   {fb_avg.get('fallback_track_pct', 0):.1f}%")
    print(f"  Mean fallback length:       {fb_avg.get('mean_fb_len', 0):.1f}")
    print(f"  Median fallback length:     {fb_avg.get('median_fb_len', 0):.1f}")
    print(f"  Re-associated after fb:     {fb_avg.get('reassoc_pct', 0):.1f}%")
    print(f"  Failed after prolonged fb:  {fb_avg.get('failed_pct', 0):.1f}%")
    return fb_avg


# ========== Experiment 9: Identity Failure Metrics ==========

def experiment_identity_failures(config):
    print("\n" + "=" * 60)
    print("  EXP 9: Identity Failure Metrics (IDSW / Frag)")
    print("=" * 60)

    sequences = _load_sequences(config, config.eval_split)
    use_images = _has_images(sequences)
    train_seqs = _load_sequences(config, config.train_split)
    train_gt, _, _ = _merge_gt_det(train_seqs)

    mdm, bs, tt, _ = _train_mdm_from_gt(train_gt, config)
    enc, _ = _train_appearance_encoder(train_seqs, config, use_images=use_images)

    methods = {
        "ByteTrack": lambda: ByteTrackTracker(max_age=config.patience),
        "OC-SORT": lambda: OCSORTTracker(max_age=config.patience),
    }

    results = {}
    print(f"\n  {'Method':<14} {'IDSW':>6} {'Frag':>6}")
    for seq in sequences:
        gt_frames = mot_data_to_frames(seq["gt"], seq["num_frames"])
        seq_results = {}
        for mname, make_trk in methods.items():
            trk = make_trk()
            preds = _run_baseline(trk, seq["det"], seq["num_frames"])
            m = evaluate_mot(gt_frames, preds)
            seq_results[mname] = m
        dt = _make_tracker(mdm, bs, config)
        dpreds, _ = _run_diffutrack_on_sequence(dt, enc, seq, bs, config, use_images)
        seq_results["DiffuTrack"] = evaluate_mot(gt_frames, dpreds)
        results[seq["name"]] = seq_results

    agg = defaultdict(lambda: {"IDSW": 0, "Frag": 0})
    for seq_name, sr in results.items():
        for mname, m in sr.items():
            agg[mname]["IDSW"] += m["IDSW"]
            agg[mname]["Frag"] += m["Frag"]
    for mname in ["ByteTrack", "OC-SORT", "DiffuTrack"]:
        a = agg[mname]
        print(f"  {mname:<14} {a['IDSW']:6} {a['Frag']:6}")
    return {"per_sequence": results, "aggregate": dict(agg)}


# ========== Experiment 10: Runtime Benchmark ==========

def experiment_runtime(config):
    print("\n" + "=" * 60)
    print("  EXP 10: Runtime Benchmark")
    print("=" * 60)

    sequences = _load_sequences(config, config.eval_split)
    use_images = _has_images(sequences)
    train_seqs = _load_sequences(config, config.train_split)
    train_gt, _, _ = _merge_gt_det(train_seqs)

    mdm, bs, tt, _ = _train_mdm_from_gt(train_gt, config)
    enc, _ = _train_appearance_encoder(train_seqs, config, use_images=use_images)

    total_frames_all = sum(s["num_frames"] for s in sequences)
    results = {}

    for mname, make_trk in [
        ("ByteTrack", lambda: ByteTrackTracker(max_age=config.patience)),
        ("OC-SORT", lambda: OCSORTTracker(max_age=config.patience)),
    ]:
        total_time = 0.0
        total_frames = 0
        for seq in sequences:
            trk = make_trk()
            nf = seq["num_frames"]
            t0 = time.perf_counter()
            _run_baseline(trk, seq["det"], nf)
            total_time += time.perf_counter() - t0
            total_frames += nf
        fps = total_frames / max(total_time, 1e-6)
        latency = total_time / max(total_frames, 1) * 1000
        results[mname] = {"fps": fps, "latency_ms": latency, "sampling_steps": 0}

    total_time = 0.0
    total_frames = 0
    for seq in sequences:
        dt = _make_tracker(mdm, bs, config)
        nf = seq["num_frames"]
        t0 = time.perf_counter()
        _run_diffutrack_on_sequence(dt, enc, seq, bs, config, use_images)
        total_time += time.perf_counter() - t0
        total_frames += nf
    fps = total_frames / max(total_time, 1e-6)
    latency = total_time / max(total_frames, 1) * 1000
    results["DiffuTrack"] = {
        "fps": fps, "latency_ms": latency,
        "sampling_steps": config.num_inference_steps,
    }

    print(f"\n  {'Method':<14} {'FPS':>8} {'Latency(ms)':>12} {'DDIM Steps':>11}")
    for mname in ["ByteTrack", "OC-SORT", "DiffuTrack"]:
        r = results[mname]
        print(f"  {mname:<14} {r['fps']:8.1f} {r['latency_ms']:12.1f} {r['sampling_steps']:11}")
    return results
