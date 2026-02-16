from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from tqdm import tqdm

from modeling import FasterRcnnCfg, build_fasterrcnn
from uav_dataset import UavVideoFrameDataset, collate_fn


def box_iou_xyxy(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # a: [N,4], b: [M,4] in xyxy
    if a.numel() == 0 or b.numel() == 0:
        return torch.zeros((a.shape[0], b.shape[0]), dtype=torch.float32)

    ax1, ay1, ax2, ay2 = a[:, 0:1], a[:, 1:2], a[:, 2:3], a[:, 3:4]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]

    inter_x1 = torch.maximum(ax1, bx1)
    inter_y1 = torch.maximum(ay1, by1)
    inter_x2 = torch.minimum(ax2, bx2)
    inter_y2 = torch.minimum(ay2, by2)
    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter = inter_w * inter_h

    area_a = (ax2 - ax1).clamp(min=0) * (ay2 - ay1).clamp(min=0)
    area_b = (bx2 - bx1).clamp(min=0) * (by2 - by1).clamp(min=0)
    union = area_a + area_b - inter
    return inter / union.clamp(min=1e-6)


@dataclass
class Counters:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tp_small: int = 0
    fn_small: int = 0
    tp_med: int = 0
    fn_med: int = 0
    tp_large: int = 0
    fn_large: int = 0

    def as_dict(self) -> dict[str, float]:
        prec = self.tp / max(1, (self.tp + self.fp))
        rec = self.tp / max(1, (self.tp + self.fn))
        out = {
            "tp": float(self.tp),
            "fp": float(self.fp),
            "fn": float(self.fn),
            "precision": float(prec),
            "recall": float(rec),
            "recall_small": float(self.tp_small / max(1, (self.tp_small + self.fn_small))),
            "recall_medium": float(self.tp_med / max(1, (self.tp_med + self.fn_med))),
            "recall_large": float(self.tp_large / max(1, (self.tp_large + self.fn_large))),
        }
        return out


def _size_bin(area: float) -> str:
    # COCO-ish bins in pixels^2
    if area < 32 * 32:
        return "small"
    if area < 96 * 96:
        return "medium"
    return "large"


def match_frame(
    *,
    pred_boxes: torch.Tensor,
    pred_scores: torch.Tensor,
    gt_boxes: torch.Tensor,
    score_thr: float,
    iou_thr: float,
) -> Counters:
    keep = pred_scores >= score_thr
    boxes = pred_boxes[keep]
    scores = pred_scores[keep]

    # Sort by score desc for greedy matching.
    if scores.numel() > 0:
        order = torch.argsort(scores, descending=True)
        boxes = boxes[order]

    n_pred = int(boxes.shape[0])
    n_gt = int(gt_boxes.shape[0])

    c = Counters()

    if n_gt == 0:
        c.fp += n_pred
        return c
    if n_pred == 0:
        c.fn += n_gt
        # all GT become FN in their bins
        areas = ((gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])).tolist()
        for a in areas:
            b = _size_bin(float(a))
            if b == "small":
                c.fn_small += 1
            elif b == "medium":
                c.fn_med += 1
            else:
                c.fn_large += 1
        return c

    ious = box_iou_xyxy(boxes.cpu(), gt_boxes.cpu())  # [N_pred, N_gt]
    matched_gt = torch.zeros((n_gt,), dtype=torch.bool)

    for i in range(n_pred):
        # best unmatched GT for this pred
        row = ious[i]
        row = row.masked_fill(matched_gt, -1.0)
        best_iou, best_j = torch.max(row, dim=0)
        if float(best_iou) >= iou_thr:
            matched_gt[best_j] = True
            c.tp += 1
            area = float((gt_boxes[best_j, 2] - gt_boxes[best_j, 0]) * (gt_boxes[best_j, 3] - gt_boxes[best_j, 1]))
            b = _size_bin(area)
            if b == "small":
                c.tp_small += 1
            elif b == "medium":
                c.tp_med += 1
            else:
                c.tp_large += 1
        else:
            c.fp += 1

    fn = int((~matched_gt).sum().item())
    c.fn += fn
    if fn:
        areas = ((gt_boxes[~matched_gt, 2] - gt_boxes[~matched_gt, 0]) * (gt_boxes[~matched_gt, 3] - gt_boxes[~matched_gt, 1])).tolist()
        for a in areas:
            b = _size_bin(float(a))
            if b == "small":
                c.fn_small += 1
            elif b == "medium":
                c.fn_med += 1
            else:
                c.fn_large += 1

    return c


def add(a: Counters, b: Counters) -> Counters:
    a.tp += b.tp
    a.fp += b.fp
    a.fn += b.fn
    a.tp_small += b.tp_small
    a.fn_small += b.fn_small
    a.tp_med += b.tp_med
    a.fn_med += b.fn_med
    a.tp_large += b.tp_large
    a.fn_large += b.fn_large
    return a


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path(".."))
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--videos", type=int, nargs="*", default=list(range(41, 51)))
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--frame-stride", type=int, default=1)
    ap.add_argument("--include-empty", action="store_true", default=True)
    ap.add_argument("--empty-stride", type=int, default=5)
    ap.add_argument("--cache-dir", type=Path, default=Path(".cache/frames"))
    ap.add_argument("--resize-short", type=int, default=0)
    ap.add_argument("--resize-long-max", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--min-size", type=int, default=1080)
    ap.add_argument("--max-size", type=int, default=1920)
    ap.add_argument("--anchor-preset", type=str, default="tiny", choices=["default", "small", "tiny"])
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--scores", type=float, nargs="*", default=[0.1, 0.2, 0.3, 0.4, 0.5])
    ap.add_argument("--out-json", type=Path, default=Path("runs/eval.json"))
    args = ap.parse_args()

    repo_root = args.repo_root.resolve()

    ds = UavVideoFrameDataset(
        repo_root=repo_root,
        video_ids=list(args.videos),
        max_frames_per_video=args.max_frames,
        frame_stride=args.frame_stride,
        include_empty=args.include_empty,
        empty_stride=args.empty_stride,
        cache_dir=args.cache_dir,
        resize_short=args.resize_short,
        resize_long_max=args.resize_long_max,
        augment=False,
    )
    if len(ds) == 0:
        raise RuntimeError("Dataset is empty. Check --repo-root and --videos.")

    dl = torch.utils.data.DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu")
    model = build_fasterrcnn(
        FasterRcnnCfg(
            weights=None,
            min_size=args.min_size,
            max_size=args.max_size,
            anchor_preset=args.anchor_preset,
        )
    )
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()

    totals: dict[float, Counters] = {float(s): Counters() for s in args.scores}
    n_frames = 0

    with torch.no_grad():
        for imgs, targets in tqdm(dl, desc="eval"):
            imgs = [im.to(device) for im in imgs]
            outs = model(imgs)
            for out, t in zip(outs, targets):
                n_frames += 1
                gt_boxes = t["boxes"]
                pred_boxes = out["boxes"].detach().cpu()
                pred_scores = out["scores"].detach().cpu()
                for s in args.scores:
                    c = match_frame(
                        pred_boxes=pred_boxes,
                        pred_scores=pred_scores,
                        gt_boxes=gt_boxes,
                        score_thr=float(s),
                        iou_thr=float(args.iou),
                    )
                    add(totals[float(s)], c)

    results = {
        "ckpt": str(args.ckpt),
        "videos": list(args.videos),
        "iou": float(args.iou),
        "frames": int(n_frames),
        "scores": {str(s): totals[float(s)].as_dict() for s in args.scores},
    }

    # Add fp/frame for quick tuning.
    for s in args.scores:
        d = results["scores"][str(s)]
        d["fp_per_frame"] = float(d["fp"] / max(1, n_frames))

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"Wrote: {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
