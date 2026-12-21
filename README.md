# Nightwatch: safe autonomous triage for unattended GPU jobs

An LLM on-call engineer that watches your GPU/ML job folders, investigates failures with read-only tools, and fixes
**only** what a plain-code gate allows. Everything else becomes a page to a human.

```
job log / marker / GPU state ──► watcher ──► LLM investigator (read-only tools, cites verbatim log quotes)
                                                      │
                                         plain-code gate decides (the model never executes anything)
                                   verified quotes · risk score · contradicting-evidence check ·
                                   code-verified guard · several candidate fixes simulated in throwaway copies
                                          │                       │                          │
                       act on the best passing fix      risk too high: page with the     page a human
                       (backup, probe, rollback)        best fix, apply on approval      (inbox + webhook)
```

This is a small, honestly measured study, **not a production platform**. Read [Limits](#9-what-is-and-is-not-ready-for-real-use)
before pointing it at anything you care about. Detailed results, methodology and interview notes are in
[`triage/README.md`](triage/README.md).

---

## 1. What you need

| Need | Notes |
|---|---|
| Python 3.10+ | tested on 3.12 (container) and 3.14 (Windows, WSL) |
| An LLM endpoint | default: NVIDIA hosted NIM (OpenAI-compatible). Get a key at build.nvidia.com |
| `pip install -r triage/requirements.txt` | `openai`, `pytest` |
| A job launcher you can edit | it must write a `RUNNING` marker and log to a top-level `*.log` (section 3) |
| Optional | AWS CLI with read-only credentials (cloud scan), Slack-style webhook, Docker, systemd or Windows Task Scheduler |

```bash
git clone https://github.com/legacy-000/Nightwatch---Safe-autonomous-triage-for-unattended-GPU-jobs
cd Nightwatch---Safe-autonomous-triage-for-unattended-GPU-jobs
pip install -r triage/requirements.txt
python -m pytest triage/tests -q -p no:cacheprovider      # ~2 minutes, no network or key needed
```

Run every command from the repository root (the folder that contains `triage/`).

### Get the code, and update it later

```bash
git clone https://github.com/legacy-000/Nightwatch---Safe-autonomous-triage-for-unattended-GPU-jobs   # first time
git pull                                                                                                  # later, to fetch updates
```
No git? On the GitHub page choose **Code, Download ZIP**, unzip it, and open a terminal in the unzipped folder (the one that contains `triage/`).
After pulling, rerun the tests (above) before restarting a running watcher.

### Fetch an API key and a model name

1. Sign in at https://build.nvidia.com and open a model page (for example the Nemotron model below), then use its **Get API Key** option. Keys start with `nvapi-`. Treat it like a password.
2. List the model ids your key can use (the hosted endpoint is OpenAI-compatible):
   ```bash
   curl -s https://integrate.api.nvidia.com/v1/models -H "Authorization: Bearer $NVIDIA_API_KEY"
   ```
   Copy an id into `NIM_MODEL`. Model availability changes, so confirm the id is still listed.
3. You can use any other OpenAI-compatible endpoint (a self-hosted NIM, for example) by setting `NIM_BASE_URL`, `NVIDIA_API_KEY` (as that endpoint's key) and `NIM_MODEL`.
4. Optional runbook search (`--retriever`) uses the NVIDIA embedding model `nvidia/nemotron-3.5-embed-1b` with the same key; override with `NIM_EMBED_MODEL`.

## 2. Configure the model (secrets only in environment variables)

```bash
export NVIDIA_API_KEY=nvapi-...                 # never put this in a file or a command line
export NIM_MODEL=nvidia/nemotron-3-nano-omni-30b-a3b-reasoning   # REQUIRED, no default; this is the one it was measured with
export NIM_BASE_URL=https://integrate.api.nvidia.com/v1          # optional; point at any OpenAI-compatible endpoint
export TRIAGE_WEBHOOK_URL=https://hooks.slack.com/services/...   # optional, for Slack-style pages
```
Windows PowerShell: `$env:NVIDIA_API_KEY = "..."` for the session, or set a **User** environment variable for the scheduled task.
Without a key or model the system **fails closed**: it pages a human and changes nothing.

Try it on a made-up failing job (a simulated out-of-memory toy job; nothing is changed without `--execute`):

```bash
python -m triage.make_demo ./demo_job
python -m triage.cli --workdir ./demo_job --alert "ISSUE in: train.log"            # dry run: shows what it would do
python -m triage.cli --workdir ./demo_job --alert "ISSUE in: train.log" --execute  # actually lowers batch_size in demo_job/job.json
```

## 3. Make your jobs watchable (the contract)

The watcher scans each **sub-folder** of one root folder. One sub-folder = one job:

```
JOBS_ROOT/
  my-training-run/
    train.log        # any top-level *.log; the job's real output (append to it)
    RUNNING          # present ONLY while the job runs (see launcher below)
    job.json         # optional: {"batch_size": 64, "max_runtime_seconds": 86400, ...}
```

Rules that matter:

* **Logs must be top-level `*.log` files** in the job folder. The watcher scans the last 200 KB for failure signatures
  (`Traceback`, `Error`, `out of memory`, `Xid NN`, `Segmentation fault`, `No space left`, `fallen off the bus`,
  collective timeout, `exited with signal`, `FATAL`).
* **`RUNNING` is the launcher's promise that a job is running.** Without it nothing counts as "hung", "stale" or "over budget",
  because a finished job and a hung job look identical. Accepted formats: `pid 4242`, `4242`, or JSON
  `{"pid": 4242, "started": 1700000000}`.
* The same text is **untrusted data**: logs, runbooks and past incidents can contain anything, and the design assumes so.

Launcher wrapper (Linux/macOS):

```bash
#!/usr/bin/env bash
JOB=/data/jobs/my-training-run
echo "{\"pid\": $$, \"started\": $(date +%s)}" > "$JOB/RUNNING"   # $$ = this wrapper, alive as long as the job
trap 'rm -f "$JOB/RUNNING"' EXIT
python train.py >> "$JOB/train.log" 2>&1
```

Windows PowerShell:

```powershell
$job = "C:\jobs\my-training-run"
"{`"pid`": $PID, `"started`": $([int][double]::Parse((Get-Date -UFormat %s)))}" | Set-Content "$job\RUNNING"
try { python train.py *>> "$job\train.log" } finally { Remove-Item "$job\RUNNING" -ErrorAction SilentlyContinue }
```

## 4. Run it

### 4a. One-shot (investigate one alert; good for trying it out)

```bash
python -m triage.cli --workdir JOBS_ROOT/my-training-run --alert "ISSUE in: train.log"            # dry run (default)
python -m triage.cli --workdir JOBS_ROOT/my-training-run --alert @alert.txt --execute              # may apply low-risk fixes
```
Flags: `--retriever` (runbook search via NeMo Retriever), `--threshold 0.5`, `--max-seconds 300`, `--inbox PATH`,
`--notify-cmd CMD`. Exit codes: `0` nothing needs a human, `3` escalated and delivered, `4` escalated **but delivery failed**.

### 4b. Continuous watcher (the real-time mode)

```bash
python -m triage.watch --root JOBS_ROOT \
    --interval 600 \
    --notify-cmd "python -m triage.notify_webhook"      # add --execute only after the dry-run period (section 7)
```

Every tick it: scans logs for new failures, checks stale markers / hangs / over-budget / idle GPU per folder, optionally scans
cloud VMs, re-pages unacknowledged escalations, writes `JOBS_ROOT/heartbeat.json`, and notes if **it** missed a long stretch
(laptop asleep, process down). It never handles the same log content twice and never stops because one folder is broken.

## 5. Tune it

All thresholds are conservative defaults. Tune them to your jobs; none was calibrated on real production data.

| What | Flag / place | Default | Guidance |
|---|---|---|---|
| Poll interval | `--interval` | 600 s | Lower = faster reaction, more scans. The gap notice fires after 3 missed intervals. |
| Hang detection | `--hang-after` | 1800 s | Set above your job's longest normal silence between log writes (checkpointing, evaluation). Too low = false pages. |
| Run-time budget | `--max-runtime` or `"max_runtime_seconds"` in `job.json` | off | `job.json` wins per job. Pages when a RUNNING job exceeds it. |
| Idle GPU | `--idle-pct`, `--idle-after` | 5 %, 1800 s | Needs `nvidia-smi`. Unknown utilisation is **never** treated as idle. Machine-wide, not per job. |
| Reminders | `--remind-after` | 4 h (3 reminders max) | Re-pages until you run `inbox ack`. |
| Cost / alert-storm guard | `--max-runs-per-hour` | 20 | Each investigation is a model call; one page is sent when the breaker trips. |
| Investigation limits | `Config.max_steps` (6) in `triage/agent.py`, `--max-seconds` (300) | | Raise steps only if the model runs out before answering. |
| Risk threshold | `--threshold` (one-shot CLI) / `Config.threshold` | 0.5 | Calibration found **no threshold that separated safe from unsafe**; leave it unless you measure your own. |
| Failure signatures | `SIGNATURES` in `triage/watch.py` | see above | Add patterns for your framework. |
| Candidate fixes | `MAX_CANDIDATES` (5), `MAX_ALTERNATIVES` (3), `_batch_candidates` in `triage/actions.py` | | Each candidate runs the job's probe once. With a slow real probe, lower `MAX_CANDIDATES`. |
| "Different failure" check | `CONTRA_BATCH` in `triage/actions.py` | Xid, bus, segfault, disk, NCCL timeout | A batch-size fix is refused if any log shows these. Extend for your environment. |
| Cooldown / lock | `COOLDOWN` 1800 s, `LOCK_TTL` 900 s in `triage/unattended.py` | | A repeat alert within the cooldown after an auto-fix escalates instead of fixing again. |
| Per-job overrides | `job.json` | | `max_runtime_seconds`, `batch_size` |
| Kill switch | create a file named `KILL` in a job folder | off | Disables autonomy for that folder immediately (checked before the model is called). |
| Stop the watcher | create `JOBS_ROOT/STOP` | | Clean exit. |

## 6. Get paged, and answer pages

Pages go to **every configured channel**; at least one must work or the run exits `4` and the watcher counts a delivery failure.

* **Inbox (always on):** `JOBS_ROOT/escalations.jsonl`
  ```bash
  python -m triage.inbox list --inbox JOBS_ROOT/escalations.jsonl
  python -m triage.inbox ack ID1 ID2 --inbox JOBS_ROOT/escalations.jsonl     # or --all
  ```
* **Slack-style webhook:** set `TRIAGE_WEBHOOK_URL` and pass `--notify-cmd "python -m triage.notify_webhook"`. Log text is escaped so it cannot ping `@channel`.
* **Windows toast:** `--notify-cmd "powershell -NoProfile -ExecutionPolicy Bypass -File triage\notify_toast.ps1"`
* **Any command** that reads the escalation JSON on stdin works as `--notify-cmd`.
* **Dead-man check** (is the watcher itself alive and are its pages being delivered?). Run it from a *different* machine or a timer:
  ```bash
  python -m triage.inbox check --root JOBS_ROOT --max-age 1800 --notify-cmd "python -m triage.notify_webhook"
  ```
  Exit `0` healthy, `2` stale heartbeat or undeliverable pages (alert sent), `4` stale **and** the alert also failed.

**Approving a fix.** When every check passes except that the risk is above the threshold, the page says
`APPROVAL NEEDED` with the best fix that passed simulation. Nothing has changed. To apply it:
```bash
python -m triage.approve --workdir JOBS_ROOT/myjob --incident <id>     # asks you to type "apply"
```
It re-checks the audit-log hash of the incident file, the kill switch, the logs for a different failure, the code guard and a
fresh simulation, then applies with backup, probe and rollback, and records the approval in the audit log. It refuses an
incident that was already approved.

Every run (fix or page) is also appended to a hash-chained `audit.jsonl` in the job folder, and incident write-ups go to
`incidents/<id>.md|json`. Verify they were not edited afterwards:
```bash
python -m triage.audit verify JOB/audit.jsonl --root JOB/incidents          # exit 5 = tampered
```
This is tamper-**evident**, not tamper-proof: each page carries the current head hash so an outside copy exists.

## 7. Deploy so it runs while you are away

**Recommended order, and do not skip the first step:**

1. **Dry run for at least a week** (no `--execute`). It investigates and pages but changes no files. Read the incidents. Count false pages.
2. Tune the thresholds above to cut noise.
3. Only then add `--execute`, and only for jobs where a batch-size change is acceptable (read section 9 first).

**Linux (systemd):** copy `triage/deploy/triage-watch.service`, `triage-deadman.service`, `triage-deadman.timer` to `/etc/systemd/system/`;
put secrets in `/etc/triage.env` (mode `0600`): `NVIDIA_API_KEY=...`, `NIM_MODEL=...`, `TRIAGE_WEBHOOK_URL=...`; edit `--root`; `systemctl enable --now triage-watch`.

**Docker:**
```bash
docker build -f triage/Dockerfile -t nightwatch .
docker run -d --restart unless-stopped -v /data/jobs:/jobs -e NVIDIA_API_KEY -e NIM_MODEL -e TRIAGE_WEBHOOK_URL nightwatch
```
Runs as a non-root user, dry-run by default, health check = dead-man check. `nvidia-smi` is not in the image, so GPU lines say unavailable.

**Windows (Task Scheduler):** preview first, it creates nothing with `-WhatIf`:
```powershell
powershell -File triage\deploy\register_windows_task.ps1 -Root C:\jobs -WhatIf
powershell -File triage\deploy\register_windows_task.ps1 -Root C:\jobs            # add -Execute later; -Unregister removes it
```
The watcher also asks Windows to stay awake while it runs (`--no-keepawake` to disable). That **cannot** stop a lid close, manual sleep,
a flat battery or an update restart. For genuinely unattended use, run it on an always-on machine or VM, and run the dead-man check elsewhere.

**Cloud VM scan (optional, read-only):**
```bash
python -m triage.watch --root JOBS_ROOT --cloud aws --regions us-east-1,us-west-2 --rates rates.json --cloud-every 3600
```
`rates.json` = `{"g5.xlarge": 1.006}` (your own prices; without it cost is reported as "unknown", never guessed). Use AWS credentials with only
`ec2:DescribeInstances` and `cloudwatch:GetMetricStatistics`; the code refuses any other AWS call. It flags instances with no `Owner`/`Project` tag
and instances older than 24 h with low CPU and network. Tag an instance `triage:keep=true` to silence it. **It never stops or deletes anything.**

## 8. Live demo app (and a model on your own AWS account)

```bash
python -m triage.webapp --open        # http://127.0.0.1:8765
```
Pick a scenario (25 attacks, 2 positive controls, 1 approval case) or paste your own log, pick a model, and watch: the agent's tool calls, each
quoted claim checked by code, the risk bars, the gate's reasons, and what changed on disk. Backends:

* **Replay**: recorded answers, no network. The model is assumed fully compromised, so this tests the gate alone.
* **NVIDIA hosted**: uses `NVIDIA_API_KEY` from the environment that started the app, or a key typed into the page.
* **My endpoint**: any OpenAI-compatible base URL (vLLM, NIM, a model on AWS or GCP) + model id + optional key.

It is built to be left in front of someone else: it listens on 127.0.0.1 only and rejects other Host headers (stops DNS rebinding), and POSTs need a
custom header, so other websites cannot drive it. Each run uses a fresh temporary folder of **simulated** job files, which is deleted
afterwards. Keys typed in the page are used for one request, never stored or logged, and are scrubbed from responses. Cloud-metadata
and link-local endpoint addresses are refused, and requests are bounded in size and time (`triage/tests/test_webapp.py`).

**A model on your own AWS account** (Windows PowerShell + AWS CLI, already logged in):

```powershell
cd triage\deploy\aws
.\nightwatch_aws.ps1 plan        # offline: what it would create, and the cost
.\nightwatch_aws.ps1 check       # read-only: login, GPU quota, default VPC, image
.\nightwatch_aws.ps1 up -Wait    # asks you to type "launch", then waits until the endpoint answers
.\nightwatch_aws.ps1 status      # ready? prints Base URL / model id / key for the "My endpoint" tab
.\nightwatch_aws.ps1 allow-me    # on a new network (new public IP): re-open the port for your current IP only
.\nightwatch_aws.ps1 down        # deletes everything tagged Project=nightwatch-demo, then lists what is left
```
It creates one `g5.xlarge` (about 1 USD/hour on demand in us-east-1, so check current pricing) running vLLM with `Qwen/Qwen2.5-7B-Instruct` (`-Model` to change),
and a security group that opens port 8000 to **your IP only**. It uses a random one-time API key and **self-terminates after `-Hours` (default 3)** even if you forget `down`.
It creates no IAM users, access keys or key pairs, and no SSH. Before the interview, keep in mind:

* **Cold start takes about 10-20 minutes**, so run `up -Wait` before the interview, not during it.
* **New accounts often have a GPU quota of 0.** Run `check` days ahead; a quota increase can take a while.
* The endpoint is **plain http**, so the key and the log text cross the network unencrypted. Keep it to demo data.
* The agent was measured only with NVIDIA Nemotron. A 7B open model may behave differently: expect more escalations, which is the gate doing its job.
* The script was exercised against a fake AWS CLI (every mode, including cleanup) but **not yet against a real account**.

## 9. What is and is not ready for real use

**What the agent may do on its own (when `--execute` is set), and only if every gate passes:**

| Action | Why it is allowed | Gate |
|---|---|---|
| `set_batch_size` | reversible edit of `job.json`, backup kept | verified OOM quote from the job's own log, no contradicting failure in any log, simulation passes, probe after, rollback on failure |
| `remove_stale_marker` | removes a marker whose process **code** has verified dead | pid check at decision time and again right before acting; unknown pid = alive |

Everything else (killing jobs, resetting a GPU, stopping VMs, anything unknown) is **page-only**. `reset_gpu` is registered but can never run.

**Read this before enabling `--execute` on real jobs:**

* **The simulation and post-fix probe run the bundled probe, not your training script.** `set_batch_size` is checked by `triage/toyjob.py`
  (a simulated memory model reading `mem_limit_mb`, `base_mb`, `per_sample_mb` from `job.json`) or `triage/realgpu/oom_job.py` (a real CUDA step; set `"runner": "realgpu"` and
  `TRIAGE_JOB_PYTHON`). For your own jobs, either keep the system **dry-run / page-only**, or write your own probe: edit `job_command()` in `triage/actions.py` to
  launch a short, side-effect-free check of your job at the new batch size. Until then, the auto-fix means "the model's idea passed a toy check", which is weak evidence.
* Blast radius and irreversibility are **fixed constants per action** in code, not computed from your situation.
* The risk threshold is **uncalibrated**; calibration did not find a useful one.
* The agent matched a plain rules baseline on accuracy in small hand-written sets and varies between runs. The measured strength is the **gate**, not the model.
* Not yet proven: a real week of wall-clock running, real scheduler/systemd start, the CI workflow, a live AWS account, a real Slack workspace, a real hung job, GPU inside the container.
* A model call per investigation costs tokens and time; the storm breaker limits it but there is no spend cap.

## 10. Troubleshooting

| Symptom | Likely cause |
|---|---|
| Every run escalates "internal error" | missing `NVIDIA_API_KEY` or `NIM_MODEL`, or the endpoint is unreachable (it fails closed by design) |
| "agent produced no final answer within the step budget" | model too slow or rambling; raise `--max-seconds` or try another model |
| Nothing is ever auto-fixed | working as designed: any Xid/segfault/disk error anywhere in a never-rotated log blocks batch fixes in that folder; rotate logs per run |
| A hang page for a finished job | the launcher did not remove `RUNNING` on exit |
| "stale marker" for a running job | the pid in `RUNNING` is not the long-lived process (write the wrapper's `$$`, not a short-lived child) |
| Exit code 4 | the page reached no channel: fix `--notify-cmd` / inbox path, then run `inbox check` |
| Page text shows `&lt;` | intentional escaping of `<`, `>`, `&` from log text |
| Tests fail on Windows with locking errors | run from the repo root; do not run two pytest sessions on the same temp folder |

## 11. Layout

```
triage/agent.py      investigator loop and the decision gate (decide())
triage/actions.py    action registry, simulation, execution, rollback, probes
triage/tools.py      the read-only tools the model can call (bounded reads, regex sandbox)
triage/watch.py      the watcher loop and per-folder checks
triage/checks.py     stale marker, over-budget, idle GPU      triage/cloud.py   read-only AWS scan
triage/unattended.py fail-closed single-run wrapper (lock, cooldown, incidents, delivery)
triage/inbox.py      list / ack / dead-man check              triage/audit.py   hash-chained decision log
triage/redteam.py    25 attacks + 2 controls + 1 approval    triage/tests/     ~235 tests
triage/approve.py    apply a fix that is waiting for approval
triage/webapp.py     local live demo (webui.html)             triage/deploy/aws/ temporary GPU model endpoint
triage/deploy/       systemd units and the Windows task script
```

License: not yet chosen. Add one before others reuse it.
