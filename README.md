# URAP UAV-to-UAV Detection and Tracking (Workspace)

This repository is the **working workspace** for URAP experiments:

- **TransVisDrone (TVD)** reproduction + evaluation on **NPS** and **AOT**.
- **AOT Challenge Winner (submission-v022)** baseline + cross-dataset generalization checks.
- A lightweight **PyTorch/uv** baseline for the **Li-TETC 2021** NPS protocol (`baselines/li_tetc_pt_pipeline`).

## Repo Layout

- `doc/`: professor-facing report and reproduction notes (Markdown only; PDFs are not tracked).
- `tools/`: PowerShell/Python helpers (detached runs, evaluation, monitoring, etc.).
- `patches/`: local patches applied on top of upstream code (Windows/CUDA/PyTorch compatibility, evaluation glue).
- `papers/*`: upstream code repositories as **git submodules** (pinned to specific commits).
- `papers/AICrowd_AOT_Challenge_Winner/`: winner code (trimmed; large data/weights are ignored by `.gitignore`).

## Quick Start

Clone with submodules:

```powershell
git clone --recurse-submodules https://github.com/NTD-Research/URAP-UAV-to-UAV-Detection-and-Tracking.git
```

Key entry points:

- Professor report: `doc/progress_report_for_professor.md`
- TVD repro notes: `doc/repro_transvisdrone.md`
- ESOD repro notes: `doc/repro_esod.md`

## Licensing Notes

This workspace aggregates multiple third-party repos under their original licenses.
See each submodule's `LICENSE` for details.
