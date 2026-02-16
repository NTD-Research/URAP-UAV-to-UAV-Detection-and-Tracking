from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm
from torchvision.ops import nms
from torchvision.transforms.functional import to_tensor

from modeling import FasterRcnnCfg, build_fasterrcnn
from motion_guidance import make_square_crops, select_motion_centers
from tracking import GreedyIouTracker
from uav_annotations import load_video_annotations


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path(".."))
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--video", type=int, default=14)
    ap.add_argument("--score", type=float, default=0.5)
    ap.add_argument("--min-size", type=int, default=1080)
    ap.add_argument("--max-size", type=int, default=1920)
    ap.add_argument("--anchor-preset", type=str, default="tiny", choices=["default", "small", "tiny"])
    ap.add_argument("--track", action="store_true", help="Enable simple track-by-detection filtering to reduce FPs.")
    ap.add_argument("--track-iou", type=float, default=0.3)
    ap.add_argument("--track-max-age", type=int, default=15)
    ap.add_argument("--track-min-hits", type=int, default=3)
    ap.add_argument("--motion-crops", type=int, default=0, help="Add K motion-guided high-res crops per frame.")
    ap.add_argument("--crop-size", type=int, default=640)
    ap.add_argument("--crop-downscale", type=int, default=4)
    ap.add_argument("--crop-nms-radius", type=int, default=96)
    ap.add_argument("--nms", type=float, default=0.5, help="NMS IoU threshold across full-frame + crops.")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--out-txt", type=Path, default=Path("runs/dt.txt"))
    ap.add_argument("--out-video", type=Path, default=Path(""))
    args = ap.parse_args()

    repo_root = args.repo_root.resolve()
    video_path = repo_root / "Data" / "Videos" / f"Clip_{args.video}.mov"
    ann_path = repo_root / "Data" / "Annotation_update_180925" / f"Video_{args.video}_gt.txt"
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    anns = load_video_annotations(ann_path) if ann_path.exists() else []
    ann_by_frame = {a.frame_id: a.boxes_yxyx for a in anns}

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

    tracker = None
    if args.track:
        tracker = GreedyIouTracker(iou_thr=args.track_iou, max_age=args.track_max_age, min_hits=args.track_min_hits)

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if str(args.out_video):
        args.out_video.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(args.out_video), fourcc, fps, (w, h))

    lines: list[str] = []
    frame_id = 0
    prev_bgr: np.ndarray | None = None
    pbar = tqdm(desc=f"export video {args.video}")
    while True:
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            break
        frame_id += 1
        if args.max_frames and frame_id > args.max_frames:
            break

        # Prepare full-frame + optional motion-guided crops.
        imgs: list[torch.Tensor] = []
        offsets: list[tuple[int, int]] = []

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        imgs.append(to_tensor(frame_rgb).to(device))
        offsets.append((0, 0))

        if args.motion_crops:
            centers = select_motion_centers(
                prev_bgr,
                frame_bgr,
                k=int(args.motion_crops),
                downscale=int(args.crop_downscale),
                nms_radius=int(args.crop_nms_radius),
            )
            crops = make_square_crops(frame_bgr, centers, crop_size=int(args.crop_size))
            for c in crops:
                crop_rgb = cv2.cvtColor(c.img_bgr, cv2.COLOR_BGR2RGB)
                imgs.append(to_tensor(crop_rgb).to(device))
                offsets.append((c.x0, c.y0))

        with torch.no_grad():
            outs = model(imgs)

        # Merge detections across full-frame + crops.
        all_boxes: list[torch.Tensor] = []
        all_scores: list[torch.Tensor] = []
        for out, (x0, y0) in zip(outs, offsets):
            b = out["boxes"]
            s = out["scores"]
            if x0 or y0:
                off = torch.tensor([float(x0), float(y0), float(x0), float(y0)], device=b.device)
                b = b + off
            all_boxes.append(b)
            all_scores.append(s)

        boxes_t = torch.cat(all_boxes, dim=0)
        scores_t = torch.cat(all_scores, dim=0)
        keep = scores_t >= args.score
        boxes_t = boxes_t[keep]
        scores_t = scores_t[keep]
        if boxes_t.numel() > 0:
            keep2 = nms(boxes_t, scores_t, float(args.nms))
            boxes_t = boxes_t[keep2]
            scores_t = scores_t[keep2]

        boxes = boxes_t.detach().cpu().numpy()
        scores = scores_t.detach().cpu().numpy()

        dets: list[tuple[int, int, int, int]] = []
        if tracker is None:
            for (x1, y1, x2, y2), sc in zip(boxes, scores):
                x1i, y1i, x2i, y2i = int(x1), int(y1), int(x2), int(y2)
                dets.append((y1i, x1i, y2i, x2i))
                if writer is not None:
                    cv2.rectangle(frame_bgr, (x1i, y1i), (x2i, y2i), (0, 0, 255), 2)
                    cv2.putText(
                        frame_bgr,
                        f"{sc:.2f}",
                        (x1i, max(0, y1i - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 255),
                        1,
                        cv2.LINE_AA,
                    )
        else:
            tb = torch.tensor(boxes, dtype=torch.float32)
            ts = torch.tensor(scores, dtype=torch.float32)
            tracker.update(tb, ts)
            for tr in tracker.confirmed():
                x1, y1, x2, y2 = tr.box_xyxy.tolist()
                x1i, y1i, x2i, y2i = int(x1), int(y1), int(x2), int(y2)
                dets.append((y1i, x1i, y2i, x2i))
                if writer is not None:
                    cv2.rectangle(frame_bgr, (x1i, y1i), (x2i, y2i), (0, 0, 255), 2)
                    cv2.putText(
                        frame_bgr,
                        f"id{tr.track_id} {tr.score:.2f}",
                        (x1i, max(0, y1i - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 255),
                        1,
                        cv2.LINE_AA,
                    )

        # Optionally draw GT in green for quick eyeballing.
        if writer is not None and frame_id in ann_by_frame:
            for (y1, x1, y2, x2) in ann_by_frame[frame_id]:
                cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)

        if writer is not None:
            writer.write(frame_bgr)

        line = f"time_layer: {frame_id} detections: "
        for (y1, x1, y2, x2) in dets:
            line += f"({y1}, {x1}, {y2}, {x2}), "
        lines.append(line.rstrip())
        pbar.update(1)
        prev_bgr = frame_bgr

    pbar.close()
    cap.release()
    if writer is not None:
        writer.release()

    args.out_txt.parent.mkdir(parents=True, exist_ok=True)
    args.out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote: {args.out_txt}")
    if writer is not None:
        print(f"Wrote: {args.out_video}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
