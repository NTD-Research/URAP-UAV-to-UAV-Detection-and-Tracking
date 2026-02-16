from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FrameAnn:
    frame_id: int  # 1-based
    boxes_yxyx: list[tuple[int, int, int, int]]  # (y1,x1,y2,x2)


def parse_line(line: str) -> FrameAnn:
    line = line.strip()
    # Example:
    # time_layer: 6 detections: (207, 1192, 226, 1209), (504, 1145, 521, 1162),
    if not line.startswith("time_layer:"):
        return FrameAnn(frame_id=0, boxes_yxyx=[])

    parts = line.split()
    try:
        frame_id = int(parts[1])
    except Exception:
        frame_id = 0

    if "detections:" not in parts:
        return FrameAnn(frame_id=frame_id, boxes_yxyx=[])

    tail = line.split("detections:", 1)[1].strip()
    if not tail:
        return FrameAnn(frame_id=frame_id, boxes_yxyx=[])

    boxes: list[tuple[int, int, int, int]] = []
    for chunk in tail.split("),"):
        chunk = chunk.strip().lstrip(",").strip()
        if not chunk:
            continue
        chunk = chunk.strip().lstrip("(").rstrip(")").strip()
        items = [x.strip() for x in chunk.split(",")]
        if len(items) < 4:
            continue
        try:
            y1, x1, y2, x2 = (int(items[0]), int(items[1]), int(items[2]), int(items[3]))
        except Exception:
            continue
        boxes.append((y1, x1, y2, x2))

    return FrameAnn(frame_id=frame_id, boxes_yxyx=boxes)


def load_video_annotations(path: Path) -> list[FrameAnn]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    out: list[FrameAnn] = []
    for line in lines:
        ann = parse_line(line)
        if ann.frame_id:
            out.append(ann)
    return out

