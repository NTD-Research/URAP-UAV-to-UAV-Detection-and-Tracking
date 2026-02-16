from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Crop:
    x0: int
    y0: int
    img_bgr: np.ndarray  # HxWx3


def _nms_points(points_yx: list[tuple[int, int]], *, min_dist: int) -> list[tuple[int, int]]:
    kept: list[tuple[int, int]] = []
    md2 = int(min_dist) * int(min_dist)
    for y, x in points_yx:
        ok = True
        for ky, kx in kept:
            dy = y - ky
            dx = x - kx
            if (dy * dy + dx * dx) < md2:
                ok = False
                break
        if ok:
            kept.append((y, x))
    return kept


def select_motion_centers(
    prev_bgr: np.ndarray | None,
    cur_bgr: np.ndarray,
    *,
    k: int,
    downscale: int = 4,
    nms_radius: int = 32,
) -> list[tuple[int, int]]:
    """
    Heuristic motion guidance via frame differencing (good enough for V1).
    Returns centers as (cy, cx) in full-resolution coordinates.
    """
    if prev_bgr is None or k <= 0:
        return []

    prev_g = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
    cur_g = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(cur_g, prev_g)
    diff = cv2.GaussianBlur(diff, (7, 7), 0)

    h, w = diff.shape
    ds = max(1, int(downscale))
    if ds > 1:
        diff_s = cv2.resize(diff, (w // ds, h // ds), interpolation=cv2.INTER_AREA)
    else:
        diff_s = diff

    flat = diff_s.reshape(-1)
    if flat.size == 0:
        return []

    # Take a little more than k then NMS down.
    top_n = min(int(k) * 8, int(flat.size))
    idx = np.argpartition(flat, -top_n)[-top_n:]
    idx = idx[np.argsort(flat[idx])[::-1]]  # desc by score

    ys, xs = np.unravel_index(idx, diff_s.shape)
    pts = list(zip(ys.tolist(), xs.tolist()))
    pts = _nms_points(pts, min_dist=max(1, int(nms_radius // ds)))
    pts = pts[: int(k)]

    out = [(int(y * ds), int(x * ds)) for (y, x) in pts]
    return out


def make_square_crops(frame_bgr: np.ndarray, centers_yx: list[tuple[int, int]], *, crop_size: int) -> list[Crop]:
    h, w = frame_bgr.shape[:2]
    cs = int(crop_size)
    if cs <= 0:
        return []

    half = cs // 2
    crops: list[Crop] = []
    for cy, cx in centers_yx:
        x1 = int(cx - half)
        y1 = int(cy - half)
        x1 = max(0, min(w - cs, x1))
        y1 = max(0, min(h - cs, y1))
        x2 = x1 + cs
        y2 = y1 + cs
        if x2 <= x1 or y2 <= y1:
            continue
        crops.append(Crop(x0=x1, y0=y1, img_bgr=frame_bgr[y1:y2, x1:x2].copy()))

    return crops

