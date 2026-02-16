from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from modeling import FasterRcnnCfg, build_fasterrcnn
from uav_dataset import UavVideoFrameDataset, collate_fn


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path(".."))
    ap.add_argument("--videos", type=int, nargs="*", default=list(range(1, 51)))
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--frame-stride", type=int, default=1, help="Only train on every Nth frame (1 = all).")
    ap.add_argument("--include-empty", action="store_true", default=True)
    ap.add_argument("--empty-stride", type=int, default=5)
    ap.add_argument("--cache-dir", type=Path, default=Path(".cache/frames"))
    ap.add_argument("--resize-short", type=int, default=0, help="Optional pre-resize before model transform (0 = keep original).")
    ap.add_argument("--resize-long-max", type=int, default=0)
    ap.add_argument("--augment", action="store_true", default=True)
    ap.add_argument("--min-size", type=int, default=1080, help="Model transform: short side after resize.")
    ap.add_argument("--max-size", type=int, default=1920, help="Model transform: max long side after resize.")
    ap.add_argument(
        "--anchor-preset",
        type=str,
        default="tiny",
        choices=["default", "small", "tiny"],
        help="RPN anchor sizes (tiny improves recall on small targets).",
    )
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("runs/fasterrcnn_uav.pt"))
    args = ap.parse_args()

    repo_root = args.repo_root.resolve()

    ds = UavVideoFrameDataset(
        repo_root=repo_root,
        video_ids=args.videos,
        max_frames_per_video=args.max_frames,
        frame_stride=args.frame_stride,
        include_empty=args.include_empty,
        empty_stride=args.empty_stride,
        cache_dir=args.cache_dir,
        resize_short=args.resize_short,
        resize_long_max=args.resize_long_max,
        augment=args.augment,
    )
    if len(ds) == 0:
        raise RuntimeError("Dataset is empty. Check --repo-root and --videos.")

    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_fasterrcnn(
        FasterRcnnCfg(
            weights="DEFAULT",
            min_size=args.min_size,
            max_size=args.max_size,
            anchor_preset=args.anchor_preset,
        )
    ).to(device)
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)

    args.out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        pbar = tqdm(dl, desc=f"epoch {epoch}/{args.epochs}")
        for imgs, targets in pbar:
            imgs = [img.to(device) for img in imgs]
            tg = []
            for t in targets:
                tg.append(
                    {
                        "boxes": t["boxes"].to(device),
                        "labels": t["labels"].to(device),
                    }
                )

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=args.amp):
                loss_dict = model(imgs, tg)
                loss = sum(loss_dict.values())
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            pbar.set_postfix(loss=float(loss.detach().cpu()))

        ckpt = {
            "model": model.state_dict(),
            "epoch": epoch,
            "videos": args.videos,
        }
        torch.save(ckpt, args.out)

    print(f"Saved checkpoint: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
