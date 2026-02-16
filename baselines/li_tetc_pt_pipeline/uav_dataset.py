from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor
from torchvision.transforms import functional as F

from uav_annotations import load_video_annotations


@dataclass(frozen=True)
class SampleRef:
    video_id: int
    frame_id: int  # 1-based


def _cache_key(video_id: int, frame_id: int) -> str:
    h = hashlib.sha1(f"{video_id}:{frame_id}".encode("utf-8")).hexdigest()[:16]
    return f"v{video_id:02d}_f{frame_id:06d}_{h}.jpg"


def _read_frame(video_path: Path, frame_id: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    # OpenCV uses 0-based indices.
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_id - 1))
    ok, frame_bgr = cap.read()
    cap.release()
    if not ok or frame_bgr is None:
        raise RuntimeError(f"Failed to read frame {frame_id} from {video_path}")
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return frame_rgb


class UavVideoFrameDataset(Dataset):
    def __init__(
        self,
        *,
        repo_root: Path,
        video_ids: list[int],
        max_frames_per_video: int = 0,
        frame_stride: int = 1,
        include_empty: bool = False,
        empty_stride: int = 10,
        cache_dir: Path | None = None,
        resize_short: int = 0,
        resize_long_max: int = 0,
        augment: bool = False,
    ):
        self.repo_root = repo_root
        self.video_ids = video_ids
        self.max_frames_per_video = max_frames_per_video
        self.frame_stride = max(1, int(frame_stride))
        self.include_empty = include_empty
        self.empty_stride = empty_stride
        self.cache_dir = cache_dir
        self.resize_short = resize_short
        self.resize_long_max = resize_long_max
        self.augment = augment

        self.samples: list[SampleRef] = []
        self.anns: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}

        for vid in self.video_ids:
            ann_path = self.repo_root / "Data" / "Annotation_update_180925" / f"Video_{vid}_gt.txt"
            video_path = self.repo_root / "Data" / "Videos" / f"Clip_{vid}.mov"
            if not ann_path.exists() or not video_path.exists():
                continue

            anns = load_video_annotations(ann_path)
            for a in anns:
                if self.max_frames_per_video and a.frame_id > self.max_frames_per_video:
                    break
                if self.frame_stride > 1 and ((a.frame_id - 1) % self.frame_stride != 0):
                    continue
                self.anns[(vid, a.frame_id)] = a.boxes_yxyx
                if a.boxes_yxyx:
                    self.samples.append(SampleRef(video_id=vid, frame_id=a.frame_id))
                elif self.include_empty and (a.frame_id % self.empty_stride == 0):
                    self.samples.append(SampleRef(video_id=vid, frame_id=a.frame_id))

        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, Any]]:
        ref = self.samples[idx]
        video_path = self.repo_root / "Data" / "Videos" / f"Clip_{ref.video_id}.mov"
        boxes_yxyx = self.anns.get((ref.video_id, ref.frame_id), [])

        if self.cache_dir:
            p = self.cache_dir / _cache_key(ref.video_id, ref.frame_id)
            if p.exists():
                frame_bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            else:
                frame_rgb = _read_frame(video_path, ref.frame_id)
                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(p), frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        else:
            frame_rgb = _read_frame(video_path, ref.frame_id)

        h, w = frame_rgb.shape[:2]

        # Convert to torch image tensor [C,H,W] float in [0,1].
        img = to_tensor(frame_rgb)

        # Targets in torchvision detection format.
        boxes_xyxy: list[list[float]] = []
        for (y1, x1, y2, x2) in boxes_yxyx:
            x1 = max(0, min(w - 1, x1))
            x2 = max(0, min(w - 1, x2))
            y1 = max(0, min(h - 1, y1))
            y2 = max(0, min(h - 1, y2))
            if x2 > x1 and y2 > y1:
                boxes_xyxy.append([float(x1), float(y1), float(x2), float(y2)])

        boxes = torch.tensor(boxes_xyxy, dtype=torch.float32) if boxes_xyxy else torch.zeros((0, 4), dtype=torch.float32)

        # Resize while keeping aspect ratio (for speed/memory).
        if self.resize_short and min(h, w) > 0:
            scale = self.resize_short / float(min(h, w))
            new_h = int(round(h * scale))
            new_w = int(round(w * scale))
            if self.resize_long_max:
                long_side = max(new_h, new_w)
                if long_side > self.resize_long_max:
                    s2 = self.resize_long_max / float(long_side)
                    new_h = int(round(new_h * s2))
                    new_w = int(round(new_w * s2))
                    scale *= s2

            if new_h != h or new_w != w:
                img = F.resize(img, [new_h, new_w], antialias=True)
                if boxes.numel() > 0:
                    boxes = boxes * torch.tensor([scale, scale, scale, scale], dtype=torch.float32)
                h, w = new_h, new_w

        # Simple augmentation: horizontal flip.
        if self.augment and torch.rand(()) < 0.5:
            img = torch.flip(img, dims=[2])
            if boxes.numel() > 0:
                x1 = boxes[:, 0].clone()
                x2 = boxes[:, 2].clone()
                boxes[:, 0] = float(w) - x2
                boxes[:, 2] = float(w) - x1

        if boxes_xyxy:
            labels = torch.ones((boxes.shape[0],), dtype=torch.int64)  # class 1 = UAV
            area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        else:
            labels = torch.zeros((0,), dtype=torch.int64)
            area = torch.zeros((0,), dtype=torch.float32)

        target: dict[str, Any] = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([ref.video_id * 1_000_000 + ref.frame_id], dtype=torch.int64),
            "area": area,
            "iscrowd": torch.zeros((boxes.shape[0],), dtype=torch.int64),
            "video_id": ref.video_id,
            "frame_id": ref.frame_id,
        }
        return img, target


def collate_fn(batch):
    imgs, targets = zip(*batch)
    return list(imgs), list(targets)
