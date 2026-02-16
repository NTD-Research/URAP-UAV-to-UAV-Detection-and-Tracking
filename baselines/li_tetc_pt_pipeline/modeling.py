from __future__ import annotations

from dataclasses import dataclass

from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.rpn import AnchorGenerator, RPNHead


@dataclass(frozen=True)
class FasterRcnnCfg:
    num_classes: int = 2  # bg + UAV/obstacle
    weights: str | None = "DEFAULT"  # "DEFAULT" (COCO) or None
    min_size: int = 1080
    max_size: int = 1920
    anchor_preset: str = "tiny"  # default|small|tiny


def _anchor_generator(preset: str) -> AnchorGenerator | None:
    # torchvision default is (32, 64, 128, 256, 512); that is often too coarse for
    # tiny targets in 1080p sky videos.
    preset = (preset or "default").lower().strip()
    if preset == "default":
        return None
    if preset == "small":
        sizes = ((16,), (32,), (64,), (128,), (256,))
    elif preset == "tiny":
        # Keep anchors-per-location constant across FPN levels (RPN head is shared).
        sizes = ((8,), (16,), (32,), (64,), (128,))
    else:
        raise ValueError(f"Unknown anchor preset: {preset!r} (expected default|small|tiny)")

    aspect_ratios = ((0.5, 1.0, 2.0),) * len(sizes)
    return AnchorGenerator(sizes=sizes, aspect_ratios=aspect_ratios)


def build_fasterrcnn(cfg: FasterRcnnCfg):
    rpn_anchor_generator = _anchor_generator(cfg.anchor_preset)

    # NOTE: fasterrcnn_resnet50_fpn_v2() hardcodes a default AnchorGenerator and
    # passes it into FasterRCNN(), so we override anchors (and the RPN head) after
    # construction when using non-default presets.
    m = fasterrcnn_resnet50_fpn_v2(
        weights=cfg.weights,  # type: ignore[arg-type]
        min_size=cfg.min_size,
        max_size=cfg.max_size,
    )
    if rpn_anchor_generator is not None:
        m.rpn.anchor_generator = rpn_anchor_generator
        # RPNHead takes a constant "anchors per location" (shared across FPN levels).
        m.rpn.head = RPNHead(
            m.backbone.out_channels,
            rpn_anchor_generator.num_anchors_per_location()[0],
            conv_depth=2,
        )

    in_features = m.roi_heads.box_predictor.cls_score.in_features
    m.roi_heads.box_predictor = FastRCNNPredictor(in_features, cfg.num_classes)
    return m
