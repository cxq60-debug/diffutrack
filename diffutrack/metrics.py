import numpy as np
from scipy.optimize import linear_sum_assignment
from typing import List, Dict, Tuple, Optional
from collections import defaultdict


def _iou_matrix(boxes_a, boxes_b):
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-8)


def match_frame(gt_boxes, gt_ids, pred_boxes, pred_ids, iou_threshold=0.5):
    if len(gt_boxes) == 0 and len(pred_boxes) == 0:
        return [], [], []
    if len(gt_boxes) == 0:
        return [], [], list(range(len(pred_boxes)))
    if len(pred_boxes) == 0:
        return [], list(range(len(gt_boxes))), []
    iou = _iou_matrix(gt_boxes, pred_boxes)
    row_ind, col_ind = linear_sum_assignment(1 - iou)
    matches, um_gt, um_pred = [], set(range(len(gt_boxes))), set(range(len(pred_boxes)))
    for r, c in zip(row_ind, col_ind):
        if iou[r, c] >= iou_threshold:
            matches.append((r, c))
            um_gt.discard(r)
            um_pred.discard(c)
    return matches, sorted(um_gt), sorted(um_pred)


def compute_mota(gt_frames, pred_frames, iou_threshold=0.5):
    total_gt = total_fn = total_fp = total_idsw = total_frag = 0
    prev_match = {}
    gt_matched_prev = set()
    for t in range(len(gt_frames)):
        gt, pred = gt_frames[t], pred_frames[t]
        total_gt += len(gt["boxes"])
        matches, um_gt, um_pred = match_frame(gt["boxes"], gt["ids"], pred["boxes"], pred["ids"], iou_threshold)
        total_fn += len(um_gt)
        total_fp += len(um_pred)
        curr_match = {}
        gt_matched_curr = set()
        for gi, pi in matches:
            gid, pid = gt["ids"][gi], pred["ids"][pi]
            curr_match[gid] = pid
            gt_matched_curr.add(gid)
            if gid in prev_match and prev_match[gid] != pid:
                total_idsw += 1
        for gid in gt_matched_curr:
            if gid not in gt_matched_prev and gid in prev_match:
                total_frag += 1
        prev_match.update(curr_match)
        gt_matched_prev = gt_matched_curr
    mota = 1.0 - (total_fn + total_fp + total_idsw) / max(total_gt, 1)
    return {"MOTA": mota * 100, "FN": total_fn, "FP": total_fp, "IDSW": total_idsw, "Frag": total_frag}


def compute_idf1(gt_frames, pred_frames, iou_threshold=0.5):
    gt_id_set, pred_id_set = set(), set()
    frame_matches = []
    for t in range(len(gt_frames)):
        gt, pred = gt_frames[t], pred_frames[t]
        for gid in gt["ids"]:
            gt_id_set.add(gid)
        for pid in pred["ids"]:
            pred_id_set.add(pid)
        matches, _, _ = match_frame(gt["boxes"], gt["ids"], pred["boxes"], pred["ids"], iou_threshold)
        frame_matches.append(matches)
    gt_ids, pred_ids = sorted(gt_id_set), sorted(pred_id_set)
    gt_map = {g: i for i, g in enumerate(gt_ids)}
    pred_map = {p: i for i, p in enumerate(pred_ids)}
    co = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.int64)
    for t in range(len(gt_frames)):
        gt, pred = gt_frames[t], pred_frames[t]
        for gi, pi in frame_matches[t]:
            co[gt_map[gt["ids"][gi]], pred_map[pred["ids"][pi]]] += 1
    if len(gt_ids) > 0 and len(pred_ids) > 0:
        ri, ci = linear_sum_assignment(-co)
        idtp = sum(co[r, c] for r, c in zip(ri, ci))
    else:
        idtp = 0
    total_gt_d = sum(len(f["ids"]) for f in gt_frames)
    total_pred_d = sum(len(f["ids"]) for f in pred_frames)
    idf1 = 2 * idtp / max(2 * idtp + (total_pred_d - idtp) + (total_gt_d - idtp), 1) * 100
    return {"IDF1": idf1, "IDTP": idtp}


def compute_hota(gt_frames, pred_frames, iou_thresholds=None):
    if iou_thresholds is None:
        iou_thresholds = np.arange(0.05, 1.0, 0.05)
    hota_a, deta_a, assa_a = [], [], []
    for alpha in iou_thresholds:
        all_tp_gt, all_tp_pred = [], []
        tp = fn = fp = 0
        for t in range(len(gt_frames)):
            m, ug, up = match_frame(gt_frames[t]["boxes"], gt_frames[t]["ids"],
                                    pred_frames[t]["boxes"], pred_frames[t]["ids"], alpha)
            tp += len(m)
            fn += len(ug)
            fp += len(up)
            for gi, pi in m:
                all_tp_gt.append(gt_frames[t]["ids"][gi])
                all_tp_pred.append(pred_frames[t]["ids"][pi])
        deta = tp / max(tp + fn + fp, 1)
        if tp > 0:
            pair_c = defaultdict(int)
            gt_c = defaultdict(int)
            pred_c = defaultdict(int)
            for g, p in zip(all_tp_gt, all_tp_pred):
                pair_c[(g, p)] += 1
                gt_c[g] += 1
                pred_c[p] += 1
            scores = []
            for g, p in zip(all_tp_gt, all_tp_pred):
                tpa = pair_c[(g, p)]
                scores.append(tpa / max(tpa + gt_c[g] - tpa + pred_c[p] - tpa, 1))
            assa = np.mean(scores)
        else:
            assa = 0.0
        hota_a.append(np.sqrt(deta * assa))
        deta_a.append(deta)
        assa_a.append(assa)
    return {"HOTA": np.mean(hota_a) * 100, "DetA": np.mean(deta_a) * 100, "AssA": np.mean(assa_a) * 100}


def compute_identity_failures(gt_frames, pred_frames, iou_threshold=0.5):
    prev_match = {}
    gt_matched_prev = set()
    idsw = frag = 0
    for t in range(len(gt_frames)):
        m, _, _ = match_frame(gt_frames[t]["boxes"], gt_frames[t]["ids"],
                              pred_frames[t]["boxes"], pred_frames[t]["ids"], iou_threshold)
        curr_match = {}
        gt_matched_curr = set()
        for gi, pi in m:
            gid = gt_frames[t]["ids"][gi]
            pid = pred_frames[t]["ids"][pi]
            curr_match[gid] = pid
            gt_matched_curr.add(gid)
            if gid in prev_match and prev_match[gid] != pid:
                idsw += 1
        for gid in gt_matched_curr:
            if gid not in gt_matched_prev and gid in prev_match:
                frag += 1
        prev_match.update(curr_match)
        gt_matched_prev = gt_matched_curr
    return {"IDSW": idsw, "Frag": frag}


def evaluate_mot(gt_frames, pred_frames, iou_threshold=0.5):
    mota = compute_mota(gt_frames, pred_frames, iou_threshold)
    idf1 = compute_idf1(gt_frames, pred_frames, iou_threshold)
    hota = compute_hota(gt_frames, pred_frames)
    idfail = compute_identity_failures(gt_frames, pred_frames, iou_threshold)
    return {
        "HOTA": hota["HOTA"], "DetA": hota["DetA"], "AssA": hota["AssA"],
        "MOTA": mota["MOTA"], "IDF1": idf1["IDF1"],
        "IDSW": idfail["IDSW"], "Frag": idfail["Frag"],
        "FP": mota["FP"], "FN": mota["FN"],
    }


def print_metrics(metrics, name=""):
    print(f"\n  {name}")
    print(f"  HOTA:{metrics['HOTA']:5.1f} DetA:{metrics['DetA']:5.1f} AssA:{metrics['AssA']:5.1f} "
          f"MOTA:{metrics['MOTA']:5.1f} IDF1:{metrics['IDF1']:5.1f} "
          f"IDSW:{metrics['IDSW']} Frag:{metrics['Frag']}")
