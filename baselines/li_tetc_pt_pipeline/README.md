# PyTorch Pipeline (RTX 5090 / CUDA 13)

This folder is a separate `uv` project so it can use modern PyTorch + CUDA without conflicting with the legacy Keras/TensorFlow code in the repo root.

## Setup

```powershell
cd .\baselines\li_tetc_pt_pipeline
# uv is installed user-locally on this machine:
#   C:\Users\aaron\.local\bin\uv.exe
& "$env:USERPROFILE\.local\bin\uv.exe" sync
```

Sanity check:
```powershell
& "$env:USERPROFILE\.local\bin\uv.exe" run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); x=torch.randn(1024,1024,device='cuda'); print((x@x).sum().item())"
```

## Train (Faster R-CNN finetune)

```powershell
& "$env:USERPROFILE\.local\bin\uv.exe" run python train_detector.py --repo-root .. --videos 14 --max-frames 500 --epochs 2 --batch-size 2 --amp --out runs\fasterrcnn_uav.pt
```

Recommended V1 training config (videos 1..40, stride-3 sampling):
```powershell
.\run_v1_train.ps1
```

Quick eval on held-out videos 41..50:
```powershell
.\run_v1_eval.ps1
```

## Export Detections to `*_dt.txt` (+ optional overlay video)

```powershell
& "$env:USERPROFILE\.local\bin\uv.exe" run python export_dt.py --repo-root .. --ckpt runs\fasterrcnn_uav.pt --video 14 --score 0.5 --out-txt runs\14_dt.txt --out-video runs\14_pred.mp4
```

Optional inference improvements:
- Motion-guided crops: add `--motion-crops 3 --crop-size 640`
- Simple track filtering: add `--track --track-min-hits 3`
