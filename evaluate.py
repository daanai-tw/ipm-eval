#!/usr/bin/env python3
"""IPM image-detection evaluation tool / IPM 影像偵測評測工具.

Compares model detections against human-verified Ground Truth (GT) and
always reports false positives AND false negatives together.

Input (JSON Lines, one object per image):
  {"image": "a.jpg", "boxes": [{"cls": "rodent", "xyxy": [x1, y1, x2, y2], "score": 0.9}]}
GT boxes use the same format (score is ignored).

Usage:
  python evaluate.py --gt gt.jsonl --pred pred.jsonl --iou 0.5 --score 0.25
"""
import argparse, json, sys
from collections import defaultdict


def load(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "image" not in rec:
                sys.exit(f"{path}:{n}: missing 'image'")
            out[rec["image"]] = rec.get("boxes", [])
    return out


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match(gt, pred, thr):
    """Greedy one-to-one matching by score, same class only."""
    used, tp, fp = set(), [], []
    for p in sorted(pred, key=lambda b: -b.get("score", 1.0)):
        best, bi = 0.0, None
        for i, g in enumerate(gt):
            if i in used or g["cls"] != p["cls"]:
                continue
            v = iou(g["xyxy"], p["xyxy"])
            if v > best:
                best, bi = v, i
        if bi is not None and best >= thr:
            used.add(bi)
            tp.append(p)
        else:
            fp.append(p)
    fn = [g for i, g in enumerate(gt) if i not in used]
    return tp, fp, fn


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--score", type=float, default=0.25)
    ap.add_argument("--errors", help="write per-image FP/FN list to this JSONL file")
    a = ap.parse_args()

    gt, pred = load(a.gt), load(a.pred)
    missing = sorted(set(pred) - set(gt))
    if missing:
        print(f"WARNING: {len(missing)} predicted images have no GT and are excluded "
              f"(no metric is claimed for images without GT).", file=sys.stderr)
    stats = defaultdict(lambda: [0, 0, 0])  # tp, fp, fn
    errs = []
    for img, gboxes in gt.items():
        pboxes = [b for b in pred.get(img, []) if b.get("score", 1.0) >= a.score]
        tp, fp, fn = match(gboxes, pboxes, a.iou)
        for b in tp: stats[b["cls"]][0] += 1
        for b in fp: stats[b["cls"]][1] += 1
        for b in fn: stats[b["cls"]][2] += 1
        if fp or fn:
            errs.append({"image": img, "false_positives": fp, "false_negatives": fn})

    print(f"GT images: {len(gt)}  IoU>={a.iou}  score>={a.score}")
    print(f"{'class':<14}{'TP':>6}{'FP':>6}{'FN':>6}{'precision':>11}{'recall':>9}")
    tot = [0, 0, 0]
    for c in sorted(stats):
        t, f, n = stats[c]
        tot = [tot[0] + t, tot[1] + f, tot[2] + n]
        pr = t / (t + f) if t + f else float("nan")
        rc = t / (t + n) if t + n else float("nan")
        print(f"{c:<14}{t:>6}{f:>6}{n:>6}{pr:>11.3f}{rc:>9.3f}")
    t, f, n = tot
    pr = t / (t + f) if t + f else float("nan")
    rc = t / (t + n) if t + n else float("nan")
    print(f"{'ALL':<14}{t:>6}{f:>6}{n:>6}{pr:>11.3f}{rc:>9.3f}")
    if a.errors:
        with open(a.errors, "w", encoding="utf-8") as f:
            for e in errs:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
