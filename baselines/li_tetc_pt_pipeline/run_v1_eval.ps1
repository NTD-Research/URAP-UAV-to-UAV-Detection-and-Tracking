$ErrorActionPreference = "Stop"

$uv = Join-Path $env:USERPROFILE ".local\\bin\\uv.exe"
if (!(Test-Path $uv)) {
  throw "uv not found at: $uv"
}

Set-Location $PSScriptRoot

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$runDir = Join-Path $PSScriptRoot "runs"
New-Item -ItemType Directory -Force -Path $runDir | Out-Null

$ckpt = Join-Path $runDir "fasterrcnn_uav_v1.pt"
if (!(Test-Path $ckpt)) {
  throw "Checkpoint not found: $ckpt"
}

$videos = 41..50

& $uv run python eval_detector.py `
  --repo-root $repoRoot `
  --ckpt $ckpt `
  --videos $videos `
  --frame-stride 3 `
  --include-empty `
  --empty-stride 10 `
  --iou 0.5 `
  --scores 0.1 0.2 0.3 0.4 0.5 `
  --out-json (Join-Path $runDir "eval_v1.json")

