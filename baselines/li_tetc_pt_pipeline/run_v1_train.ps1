$ErrorActionPreference = "Stop"

$uv = Join-Path $env:USERPROFILE ".local\\bin\\uv.exe"
if (!(Test-Path $uv)) {
  throw "uv not found at: $uv"
}

Set-Location $PSScriptRoot

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$runDir = Join-Path $PSScriptRoot "runs"
New-Item -ItemType Directory -Force -Path $runDir | Out-Null

# Train on videos 1..40, validate separately on 41..50 using eval_detector.py.
$videos = 1..40

& $uv run python train_detector.py `
  --repo-root $repoRoot `
  --videos $videos `
  --frame-stride 3 `
  --include-empty `
  --empty-stride 10 `
  --epochs 5 `
  --batch-size 2 `
  --amp `
  --lr 0.002 `
  --min-size 1080 `
  --max-size 1920 `
  --anchor-preset tiny `
  --out (Join-Path $runDir "fasterrcnn_uav_v1.pt")

