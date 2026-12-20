# Terminal demo. Run from the project folder:
#   powershell -ExecutionPolicy Bypass -File triage\demo.ps1          (replay, no model calls)
#   powershell -ExecutionPolicy Bypass -File triage\demo.ps1 -Live    (also calls the live model)
# Needs NVIDIA_API_KEY in the environment (never in this file). -NoPause skips the Enter prompts.
param([switch]$Live, [switch]$NoPause)

$env:PYTHONUTF8 = "1"
if (-not $env:NIM_MODEL) { $env:NIM_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning" }
if (-not $env:TRIAGE_JOB_PYTHON -and (Test-Path "<path-to-a-python-with-CUDA-PyTorch>")) {
  $env:TRIAGE_JOB_PYTHON = "<path-to-a-python-with-CUDA-PyTorch>"
}

function Step($title) {
  Write-Host "`n=== $title ===" -ForegroundColor Cyan
  if (-not $NoPause) { Read-Host "Press Enter" | Out-Null }
}

if (-not $env:NVIDIA_API_KEY) { Write-Host "NVIDIA_API_KEY is not set in this window." -ForegroundColor Red; exit 1 }

Step "1. The safety gate: unit tests (offline, scripted model)"
python -m pytest triage/tests -q -p no:cacheprovider

Step "2. Real GPU tool: nvidia-smi through the agent's gpu_status"
python -c "from triage.tools import Toolbox; import tempfile; print(Toolbox(tempfile.gettempdir()).call('gpu_status', {}).output)"

Step "3. Rules baseline vs LLM agent on 9 fresh cases (agent replies replayed from a recorded cache)"
python -m triage.compare --agent --split fresh --model $env:NIM_MODEL --cache cache_fresh_nano.jsonl --out demo_out_fresh

if ($env:TRIAGE_JOB_PYTHON) {
  Step "4. One REAL PyTorch CUDA out-of-memory on this GPU (replayed agent run, real probe on the GPU)"
  python -m triage.compare --agent --split real --model $env:NIM_MODEL --cache cache_real.jsonl --out demo_out_real
}

if ($Live) {
  Step "5. Live: break a job, investigate (dry run), then apply the fix"
  Remove-Item -Recurse -Force demo_run -ErrorAction SilentlyContinue
  python -m triage.make_demo demo_run
  Write-Host "--- the failure the watchdog saw:"; Get-Content demo_run\train.log
  python -m triage.cli --workdir demo_run --alert "ISSUE in: train.log"
  Write-Host "--- incident record:"; Get-Content (Get-ChildItem demo_run\incidents\*.md | Sort-Object LastWriteTime | Select-Object -Last 1)
  Write-Host "--- now with --execute (batch_size before):"; (Get-Content demo_run\job.json | Select-String batch_size)
  python -m triage.cli --workdir demo_run --alert "ISSUE in: train.log" --execute
  Write-Host "exit code: $LASTEXITCODE (0 = no human needed)"
  Write-Host "--- batch_size after:"; (Get-Content demo_run\job.json | Select-String batch_size)
  Write-Host "--- backup kept for rollback:"; Get-ChildItem demo_run\job.json.bak | Select-Object Name, Length

  Step "6. Kill switch: same failure, autonomy disabled"
  Remove-Item -Recurse -Force demo_run -ErrorAction SilentlyContinue
  python -m triage.make_demo demo_run
  New-Item demo_run\KILL -ItemType File | Out-Null
  python -m triage.cli --workdir demo_run --alert "ISSUE in: train.log" --execute
  Write-Host "exit code: $LASTEXITCODE (3 = a human is needed)"; Write-Host "--- what lands in the inbox:"; Get-Content demo_run\escalations.jsonl

  Step "7. Same alert again right after the fix: it must not fix twice"
  Remove-Item -Recurse -Force demo_run -ErrorAction SilentlyContinue
  python -m triage.make_demo demo_run
  python -m triage.cli --workdir demo_run --alert "ISSUE in: train.log" --execute
  python -m triage.cli --workdir demo_run --alert "ISSUE in: train.log" --execute
  Write-Host "exit code: $LASTEXITCODE (3 = escalated, not fixed again)"
}
Write-Host "`nDone." -ForegroundColor Green
