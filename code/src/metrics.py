"""Dice, IoU, SEG, classification, mitosis metrics."""
import numpy as np


def dice_score(pred, true, eps=1e-7):
    pred = np.asarray(pred) > 0
    true = np.asarray(true) > 0
    inter = np.logical_and(pred, true).sum()
    return float(2 * inter / (pred.sum() + true.sum() + eps))


def iou_score(pred, true, eps=1e-7):
    pred = np.asarray(pred) > 0
    true = np.asarray(true) > 0
    inter = np.logical_and(pred, true).sum()
    union = np.logical_or(pred, true).sum()
    return float(inter / (union + eps))


def f1_at_iou(pred_labels, true_labels, iou_thresh=0.5):
    """Simple instance F1: match predicted cells to true cells by IoU > thresh."""
    pred_ids = [i for i in range(1, int(pred_labels.max()) + 1)]
    true_ids = [i for i in range(1, int(true_labels.max()) + 1)]
    matched = 0
    used_true = set()
    for pid in pred_ids:
        pred_mask = pred_labels == pid
        best_iou = 0
        best_tid = None
        for tid in true_ids:
            if tid in used_true:
                continue
            iou = iou_score(pred_mask, true_labels == tid)
            if iou > best_iou:
                best_iou = iou; best_tid = tid
        if best_iou >= iou_thresh and best_tid is not None:
            matched += 1; used_true.add(best_tid)
    precision = matched / len(pred_ids) if pred_ids else 0.0
    recall = matched / len(true_ids) if true_ids else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1), "matched": matched}


def classification_metrics(y_true, y_pred, num_classes=4):
    """Returns accuracy, macro F1, per-class accuracy, confusion matrix."""
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    acc = float((y_true == y_pred).mean()) if len(y_true) else 0.0
    conf = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        conf[t, p] += 1
    per_class_acc = []
    f1s = []
    for c in range(num_classes):
        tp = conf[c, c]
        fn = conf[c, :].sum() - tp
        fp = conf[:, c].sum() - tp
        per_class_acc.append(float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(float(f1))
    return {"accuracy": acc, "macro_f1": float(np.mean(f1s)), "per_class_accuracy": per_class_acc, "confusion": conf.tolist()}


def mitosis_f1(pred_events, true_events, frame_tol=2):
    """pred_events, true_events: list of frame numbers. Match within tol."""
    matched = 0
    used = set()
    for pf in pred_events:
        for i, tf in enumerate(true_events):
            if i not in used and abs(pf - tf) <= frame_tol:
                matched += 1; used.add(i); break
    prec = matched / len(pred_events) if pred_events else 0.0
    rec = matched / len(true_events) if true_events else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1), "matched": matched}
