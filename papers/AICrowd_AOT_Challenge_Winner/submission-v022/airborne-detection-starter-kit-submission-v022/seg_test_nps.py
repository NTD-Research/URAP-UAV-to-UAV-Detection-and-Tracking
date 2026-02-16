# NPS runner for the AICrowd AOT winner submission-v022 code.
#
# Purpose:
# - The original `seg_test.py` assumes AOT folder layout:
#     TEST_DATASET_PATH/<flight_id>/<frame>.png
#   and fixed AOT frame geometry (2048x2448).
# - NPS (TransVisDrone) uses a flat folder layout:
#     AllFrames/val/Clip_37_00010.png ...
#   with different image size (typically 960x1280).
#
# This script keeps the winner's core pipeline (motion alignment + ensemble
# segmentation + offset tracker) but adapts IO:
# - Treat each `Clip_<id>` as a "flight".
# - Group frames by filename prefix.
# - Resize frames to AOT expected size for inference, then scale predicted
#   bboxes back to the original NPS resolution for evaluation.

from __future__ import annotations

import os
import re
from os.path import isfile, join

import cv2
from tqdm import tqdm

from evaluator.airborne_detection import AirbornePredictor

import sys

current_path = os.getcwd()
sys.path.append(f"{current_path}/seg_tracker")

from seg_tracker.seg_tracker import SegDetector, SegTrackerFromOffset  # noqa: E402


# The submission-v022 models are trained/configured for AOT frame geometry.
_AOT_H = 2048
_AOT_W = 2448


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except Exception:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except Exception:
        return default


def _parse_clip_id(filename: str) -> str | None:
    # Examples:
    #   Clip_37_00010.png  -> Clip_37
    #   Clip_039_00000.png -> Clip_039
    m = re.match(r"^(Clip_\d+)_\d+\.(png|jpg|jpeg)$", filename, flags=re.IGNORECASE)
    if not m:
        return None
    return m.group(1)


def _parse_frame_index(filename: str) -> int:
    # Clip_37_00010.png -> 10
    stem = os.path.splitext(filename)[0]
    try:
        return int(stem.split("_")[-1])
    except Exception:
        return 0


class SegPredictorNPS(AirbornePredictor):
    def inference_setup(self):
        self.full_res_threshold = _env_float("WINNER_FULL_RES_THRESHOLD", 0.35)
        self.min_track_size = _env_int("WINNER_MIN_TRACK_SIZE", 8)
        self.threshold_to_find = _env_float("WINNER_THRESHOLD_TO_FIND", 0.6)
        self.threshold_to_continue = _env_float("WINNER_THRESHOLD_TO_CONTINUE", 0.6)
        self.threshold_distance = _env_float("WINNER_THRESHOLD_DISTANCE", 40.0)
        self.min_distance = _env_float("WINNER_MIN_DISTANCE", 1000.0)

        self.detector = SegDetector(full_res_threshold=self.full_res_threshold)
        self.tracker = SegTrackerFromOffset(
            detector=self.detector,
            min_track_size=self.min_track_size,
            threshold_to_find=self.threshold_to_find,
            threshold_to_continue=self.threshold_to_continue,
            threshold_distance=self.threshold_distance,
            min_distance=self.min_distance,
        )
        self.visualize_pred = False

    def get_all_flight_ids(self):
        # If the dataset path contains subfolders (AOT style), fallback to base behavior.
        any_dir = any(
            os.path.isdir(join(self.test_data_path, name))
            for name in os.listdir(self.test_data_path)
        )
        if any_dir:
            return super().get_all_flight_ids()

        valid_flight_ids = None
        if self.partial_run:
            valid_flight_ids = set(self.partial_run.split(","))

        clips: set[str] = set()
        for name in os.listdir(self.test_data_path):
            if not isfile(join(self.test_data_path, name)):
                continue
            clip = _parse_clip_id(name)
            if clip is None:
                continue
            if valid_flight_ids is None or clip in valid_flight_ids:
                clips.add(clip)

        return sorted(clips, key=lambda s: int(s.split("_")[1]))

    def get_all_frame_images(self, flight_id):
        # AOT layout: TEST_DATASET_PATH/<flight_id>/<frame>
        flight_folder = join(self.test_data_path, flight_id)
        if os.path.isdir(flight_folder):
            frames = []
            for frame in sorted(os.listdir(flight_folder)):
                if isfile(join(flight_folder, frame)):
                    frames.append(frame)
            return frames

        # NPS layout: flat folder, group by prefix `Clip_xx_*`.
        prefix = f"{flight_id}_"
        frames = [
            f
            for f in os.listdir(self.test_data_path)
            if isfile(join(self.test_data_path, f))
            and f.startswith(prefix)
            and f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
        frames.sort(key=_parse_frame_index)
        return frames

    def get_frame_image_location(self, flight_id, frame_id):
        # AOT layout: TEST_DATASET_PATH/<flight_id>/<frame>
        flight_folder = join(self.test_data_path, flight_id)
        if os.path.isdir(flight_folder):
            return join(flight_folder, frame_id)
        # NPS layout: flat folder
        return join(self.test_data_path, frame_id)

    def flight_started(self):
        # Reinitialize tracker for each clip/flight.
        self.tracker = SegTrackerFromOffset(
            detector=self.detector,
            min_track_size=self.min_track_size,
            threshold_to_find=self.threshold_to_find,
            threshold_to_continue=self.threshold_to_continue,
            threshold_distance=self.threshold_distance,
            min_distance=self.min_distance,
        )

    def inference(self, flight_id):
        self.flight_started()

        prev_frame_proc = None
        scale_x = None
        scale_y = None

        for frame_image in tqdm(self.get_all_frame_images(flight_id)):
            frame_image_path = self.get_frame_image_location(flight_id, frame_image)
            frame = cv2.imread(frame_image_path, cv2.IMREAD_GRAYSCALE)
            if frame is None:
                continue

            h0, w0 = frame.shape[:2]
            if scale_x is None:
                # Map AOT-space predictions back to the original image space.
                scale_x = w0 / float(_AOT_W)
                scale_y = h0 / float(_AOT_H)

            # Keep the model geometry stable by resizing to AOT input resolution.
            if (h0, w0) != (_AOT_H, _AOT_W):
                frame_proc = cv2.resize(frame, (_AOT_W, _AOT_H), interpolation=cv2.INTER_LINEAR)
            else:
                frame_proc = frame

            if prev_frame_proc is None:
                prev_frame_proc = frame_proc
                continue

            results = self.tracker.predict(image=frame_proc, prev_image=prev_frame_proc)
            prev_frame_proc = frame_proc

            class_name = "drone"
            for res in results:
                track_id = int(res["track_id"])
                confidence = float(res["conf"])

                cx = float(res["cx"] + res["offset"][0])
                cy = float(res["cy"] + res["offset"][1])
                w = float(res["w"])
                h = float(res["h"])

                # Scale back to NPS original resolution.
                cx *= float(scale_x)
                cy *= float(scale_y)
                w *= float(scale_x)
                h *= float(scale_y)

                bbox = [cx, cy, w, h]
                self.register_object_and_location(class_name, track_id, bbox, confidence, frame_image)


if __name__ == "__main__":
    submission = SegPredictorNPS()
    submission.run()
