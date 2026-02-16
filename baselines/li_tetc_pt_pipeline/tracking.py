from __future__ import annotations

from dataclasses import dataclass

import torch


def _iou_xyxy(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # a: [N,4], b: [M,4]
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
class Track:
    track_id: int
    box_xyxy: torch.Tensor  # [4] float
    score: float
    hits: int = 1
    age: int = 1
    time_since_update: int = 0

    def update(self, box_xyxy: torch.Tensor, score: float):
        self.box_xyxy = box_xyxy
        self.score = score
        self.hits += 1
        self.time_since_update = 0

    def step_no_update(self):
        self.age += 1
        self.time_since_update += 1


class GreedyIouTracker:
    def __init__(self, *, iou_thr: float = 0.3, max_age: int = 15, min_hits: int = 3):
        self.iou_thr = float(iou_thr)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self._next_id = 1
        self.tracks: list[Track] = []

    def update(self, det_boxes_xyxy: torch.Tensor, det_scores: torch.Tensor) -> list[Track]:
        """
        det_boxes_xyxy: [N,4] float (xyxy)
        det_scores: [N] float

        Returns the list of active tracks (after update). A "confirmed" track is:
          track.hits >= min_hits and track.time_since_update == 0
        """
        det_boxes_xyxy = det_boxes_xyxy.detach().cpu()
        det_scores = det_scores.detach().cpu()

        # Age existing tracks.
        for tr in self.tracks:
            tr.step_no_update()

        if len(self.tracks) == 0:
            for i in range(int(det_boxes_xyxy.shape[0])):
                self.tracks.append(
                    Track(
                        track_id=self._next_id,
                        box_xyxy=det_boxes_xyxy[i].clone(),
                        score=float(det_scores[i]),
                    )
                )
                self._next_id += 1
            self._prune()
            return self.tracks

        tr_boxes = torch.stack([t.box_xyxy for t in self.tracks], dim=0)
        ious = _iou_xyxy(tr_boxes, det_boxes_xyxy)  # [T, N]

        # Greedy matching by IoU.
        matched_tr = torch.zeros((ious.shape[0],), dtype=torch.bool)
        matched_det = torch.zeros((ious.shape[1],), dtype=torch.bool)

        while True:
            # Find best remaining pair.
            masked = ious.clone()
            masked[matched_tr] = -1.0
            masked[:, matched_det] = -1.0
            best = torch.max(masked)
            if float(best) < self.iou_thr:
                break
            flat_idx = int(torch.argmax(masked).item())
            t_idx = flat_idx // masked.shape[1]
            d_idx = flat_idx % masked.shape[1]

            matched_tr[t_idx] = True
            matched_det[d_idx] = True
            self.tracks[t_idx].update(det_boxes_xyxy[d_idx].clone(), float(det_scores[d_idx]))

        # Spawn new tracks for unmatched detections.
        for d_idx in range(int(det_boxes_xyxy.shape[0])):
            if matched_det[d_idx]:
                continue
            self.tracks.append(
                Track(
                    track_id=self._next_id,
                    box_xyxy=det_boxes_xyxy[d_idx].clone(),
                    score=float(det_scores[d_idx]),
                )
            )
            self._next_id += 1

        self._prune()
        return self.tracks

    def confirmed(self) -> list[Track]:
        return [t for t in self.tracks if t.time_since_update == 0 and t.hits >= self.min_hits]

    def _prune(self):
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

