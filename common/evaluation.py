"""Shared evaluation for all methods in this repository.

The project has four tasks that nest into each other:

    board      Task 1  find the board: the four corners of the 8x8 playing area
    occupancy  Task 2  which of the 64 squares hold a piece (no type, no color)
    count      Task 3  how many pieces are on the board
    twin       Task 4  the digital twin: type and color of the piece on every square

A method that solves Task 4 also answers Tasks 2 and 3: occupancy is "not empty" and the count is the number of
occupied squares. The helpers here compute the metrics of each task in one place, so that every notebook measures
the same way, and write one small JSON file per (method, task) that the comparison notebook reads.

Boards are 8x8 arrays of class names (row 0 = rank 8, column 0 = file a, "empty" for an empty square) or, for
methods that only know occupancy, 8x8 arrays of 0 and 1.
"""
import datetime
import json
import os
import re

import numpy as np

EMPTY = "empty"
TASKS = {
    "board": "Task 1: find the board (four corners)",
    "occupancy": "Task 2: which squares are occupied",
    "count": "Task 3: how many pieces",
    "twin": "Task 4: digital twin (type and color per square)",
}


# --- derived views of a board ------------------------------------------------------------------------
def occupancy_of(board):
    """8x8 array of 0 and 1 from a board of class names (or from a board that already is 0/1)."""
    board = np.asarray(board, dtype=object)
    if board.dtype == object and any(isinstance(v, str) for v in board.ravel()):
        return (board != EMPTY).astype(int)
    return (board.astype(float) != 0).astype(int)


def count_of(board):
    return int(occupancy_of(board).sum())


def rotations(board):
    """The four 90-degree rotations of a board."""
    return [np.rot90(np.asarray(board, dtype=object), k) for k in range(4)]


# --- Task 1: board corners -------------------------------------------------------------------------------
def corner_error_pct(pred, gt, diagonal, any_order=False):
    """Mean distance between predicted and annotated corners as a percentage of the image diagonal.

    `pred` and `gt` are (4, 2) arrays. With any_order=True the best cyclic relabeling of the predicted corners is
    used (for methods whose corner order follows the photo, not the chess board)."""
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    shifts = [np.mean(np.linalg.norm(np.roll(pred, k, axis=0) - gt, axis=1)) for k in range(4 if any_order else 1)]
    return float(min(shifts) / diagonal * 100)


def corner_metrics(errors_pct, n_total=None):
    """Summary of per-photo corner errors; None entries are photos where no board was found."""
    n_total = int(n_total if n_total is not None else len(errors_pct))
    e = np.array([x for x in errors_pct if x is not None and not np.isnan(x)], dtype=float)
    out = {"n": n_total, "found": int(len(e))}
    out.update({"mean_error_pct": None, "median_error_pct": None, "max_error_pct": None, "share_under_2pct": None})
    if len(e):
        out.update(mean_error_pct=float(e.mean()), median_error_pct=float(np.median(e)), max_error_pct=float(e.max()),
                   share_under_2pct=float((e < 2).sum() / n_total))        # of all photos, a missed board counts as a failure
    return out


# --- Task 2: occupancy ---------------------------------------------------------------------------------------
def occupancy_metrics(pred_boards, gt_boards, rotation_invariant=True):
    """Pooled precision, recall and F1 of the occupied squares, and the share of exactly right occupancy maps.

    With rotation_invariant=True each prediction is compared in the best of its four rotations (for methods that do
    not know the board orientation)."""
    tp = fp = fn = exact = 0
    for pred, gt in zip(pred_boards, gt_boards):
        gt_occ = occupancy_of(gt)
        candidates = [occupancy_of(b) for b in (rotations(pred) if rotation_invariant else [pred])]
        best = max(candidates, key=lambda o: int((o == gt_occ).sum()))
        tp += int(((best == 1) & (gt_occ == 1)).sum()); fp += int(((best == 1) & (gt_occ == 0)).sum()); fn += int(((best == 0) & (gt_occ == 1)).sum())
        exact += int((best == gt_occ).all())
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"n": len(gt_boards), "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-12), "exact_occupancy": exact / max(len(gt_boards), 1),
            "rotation_invariant": bool(rotation_invariant)}


def occupancy_metrics_both(pred_boards, gt_boards):
    """Occupancy metrics in both modes as one flat dict: keys end in _strict (orientation must match) or
    _rotation_invariant (best of four rotations). Use the second for methods that do not know the orientation."""
    out = {"n": len(gt_boards)}
    for mode, flag in (("strict", False), ("rotation_invariant", True)):
        m = occupancy_metrics(pred_boards, gt_boards, rotation_invariant=flag)
        out.update({f"{k}_{mode}": v for k, v in m.items() if k not in ("n", "rotation_invariant")})
    return out


# --- Task 3: counting -------------------------------------------------------------------------------------------
def count_metrics(y_true, y_pred):
    """MSE and MAE on the (possibly continuous) prediction; accuracy, macro recall and macro precision on the rounded
    count, averaged over the counts that occur (the same numbers as in the ResNet notebook)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    cls_true = y_true.astype(int)
    cls_pred = np.clip(np.round(y_pred), 1, 32).astype(int)
    labels = np.unique(np.concatenate([cls_true, cls_pred]))
    recalls, precisions = [], []
    for c in labels:
        tp = int(((cls_pred == c) & (cls_true == c)).sum())
        recalls.append(tp / max(int((cls_true == c).sum()), 1) if (cls_true == c).any() else 0.0)
        precisions.append(tp / int((cls_pred == c).sum()) if (cls_pred == c).any() else 0.0)
    return {"n": int(len(y_true)), "mse": float(np.mean((y_true - y_pred) ** 2)), "mae": float(np.mean(np.abs(y_true - y_pred))),
            "accuracy": float((cls_pred == cls_true).mean()), "macro_recall": float(np.mean(recalls)), "macro_precision": float(np.mean(precisions))}


# --- Task 4: digital twin --------------------------------------------------------------------------------------------
def twin_metrics(pred_boards, gt_boards):
    """Square accuracy (all squares, and occupied squares only) and the share of exactly right boards, strict
    (orientation must match) and rotation-invariant (best of the four rotations, a diagnostic)."""
    out = {"n": len(gt_boards)}
    for mode in ("strict", "rotation_invariant"):
        acc, acc_occ, exact = [], [], 0
        for pred, gt in zip(pred_boards, gt_boards):
            gt = np.asarray(gt, dtype=object)
            candidates = rotations(pred) if mode == "rotation_invariant" else [np.asarray(pred, dtype=object)]
            best = max(candidates, key=lambda b: float((b == gt).mean()))
            acc.append(float((best == gt).mean()))
            occupied = gt != EMPTY
            acc_occ.append(float((best == gt)[occupied].mean()) if occupied.any() else 1.0)
            exact += int((best == gt).all())
        out[f"square_accuracy_{mode}"] = float(np.mean(acc))
        out[f"occupied_square_accuracy_{mode}"] = float(np.mean(acc_occ))
        out[f"exact_boards_{mode}"] = exact / max(len(gt_boards), 1)
    return out


# --- results files -----------------------------------------------------------------------------------------------------
def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def write_result(out_dir, method, task, metrics, *, dataset, n_photos, supervision, status="measured", settings=None, notes=""):
    """Write results/<method>__<task>.json. `status` is "measured" (produced by the code in this repository) or
    "reported" (taken from an earlier report and not re-measured)."""
    assert task in TASKS, f"unknown task {task!r}"
    assert status in ("measured", "reported")
    os.makedirs(out_dir, exist_ok=True)
    record = {"method": method, "task": task, "status": status, "dataset": dataset, "n_photos": int(n_photos),
              "supervision": supervision, "settings": settings or {}, "notes": notes, "metrics": metrics,
              "created": datetime.date.today().isoformat()}
    path = os.path.join(out_dir, f"{slug(method)}__{task}.json")
    with open(path, "w") as f:
        json.dump(record, f, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    return path


def load_results(directory):
    """All result records in a folder (empty list if it does not exist)."""
    if not os.path.isdir(directory):
        return []
    records = []
    for name in sorted(os.listdir(directory)):
        if name.endswith(".json"):
            with open(os.path.join(directory, name)) as f:
                records.append(json.load(f))
    return records
