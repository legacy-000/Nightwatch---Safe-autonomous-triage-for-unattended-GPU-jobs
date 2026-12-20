# Gatekeeper (working name) — design

A watchdog-triggered incident investigator: it diagnoses a failure with read-only
tools, cites its evidence, scores the risk of fixing it, then either
**simulates once and acts** (low risk, reversible, allowlisted) or **escalates to a
human** (everything else). Every run produces an audit record.

Status: design. Parts built so far: `records.py`, `verify.py`, `risk.py`, `toyjob.py`.
Nothing here is for production use.

## 1. Problem

Detection of a failed or stalled run is cheap (my challenge watchdog did it with
fixed rules). Diagnosing it and deciding whether it is safe to fix automatically is
still manual. NVIDIA ships tools in this space (NVSentinel, Attribution, Recovery,
Operations Agent); the product pages I read publish no measured accuracy for
diagnosis and show no per-incident risk decision. Published research shows models
often reach correct root causes without supporting evidence (Cloud-OpsBench:
GPT-5 in 33.1% / 29.4% of cases).

**One-line claim to test:** a gate that (a) verifies every quote against tool output,
(b) corroborates with an independent diagnoser, and (c) only acts after a one-shot
simulation, acts rarely when it should escalate, and never on fabricated evidence.

## 2. Goals / non-goals

Goals
- Measured, reproducible behaviour on a labeled fault set (counts + 95% CIs).
- Safe by construction: allowlist, validation, dry-run default, kill switch, rollback.
- Integrate real NVIDIA tools where they genuinely help (section 5).
- Explainable record for every incident.

Non-goals
- Production use, multi-node clusters, real hardware repair, training models.
- Claiming novelty. Prior art: VeriOps-Agent, AEGIS, TriFleetRCA, NVIDIA's own tools.
  The contribution is a small, honest, measured study on NVIDIA's stack.

## 3. Architecture

```
 trigger                investigator (NIM LLM, JSON tool loop, step budget)
 -------                ------------------------------------------------
 watchdog output  --->  read-only tools -> stored tool calls (c1, c2, ...)
 (check_v61 fmt)          read_log / grep_log / job_config
 NVSentinel-style         gpu_status        (nvidia-smi)
 event (stretch)          attribution_diagnose (NVIDIA Attribution)
                          runbook_search    (NeMo Retriever embeddings)
                                   |
                                   v
                   final answer: diagnosis, why, claims+citations,
                   proposed_action, severity   (or ABSTAIN)
                                   |
                                   v
          evidence layer (code):  verify quotes  -> verified_fraction
                                  corroboration (Attribution agrees?)
                                   |
                                   v
          risk gate (code): blast_radius, irreversibility (from action profile)
                            evidence_weakness (from verifier + corroboration)
                            severity (model-supplied, clamped)
                            score = max(...) ; escalate if score > threshold
                                   |
                  +----------------+-----------------+
                  | allowed                          | not allowed
                  v                                  v
        simulate ONCE (isolated copy)         escalate: notify human with record
          fails -> escalate
          ok    -> execute (backup first)
                   verify outcome
                     fails -> rollback -> escalate
                     ok    -> auto_fixed
                                   |
                                   v
                   incident record: JSON + markdown postmortem
```

### Hard rules in plain code (the model cannot override these)
1. Action must be in the registry (allowlist); unknown actions escalate.
2. Parameters validated by the action itself.
3. Kill switch file (`KILL` in the workdir) forces escalation.
4. Dry-run is the default; executing requires an explicit flag.
5. Simulation runs exactly once per incident and never touches the real workdir.
6. Tools are read-only and confined to the workdir (symlink-safe path check).
7. Log text is untrusted input: it can contain prompt injection. It is only ever
   data; it cannot add tools, widen the allowlist, or change thresholds.

## 4. Decision flow and reasons

Escalate (with a recorded reason) if any of: kill switch; agent abstained or ran out
of steps; no verified claim; action not allowlisted; invalid parameters; risk score
above threshold; Attribution disagrees; simulation failed; execution failed
(after rollback). Otherwise `auto_fixed`. In dry-run, a passing simulation records
`would_execute`.

Risk = max(blast_radius, irreversibility, evidence_weakness, severity), each 0..1.
Thresholds are tuned on a development split only.

## 5. NVIDIA integration map

| NVIDIA piece | Role | Status / verification | Fallback |
|---|---|---|---|
| NIM hosted LLM (`integrate.api.nvidia.com/v1`) | Investigator reasoning (JSON tool loop via OpenAI client) | OpenAI-client shape confirmed on the embeddings model page; chat/tool use untested; free-tier limits unconfirmed (forum reports ~40 RPM) | Cache all calls; scripted replay for tests/demo |
| NVIDIA Attribution (open source, Apache-2.0) | `attribution_diagnose` tool: independent rule-based diagnosis + evidence trail | README quickstart: Docker service + `uv run` blueprint on sample configs, SQLite output. Not yet run here. Rules target real AI-cluster failures; toy logs likely unclassified | Drop corroboration; keep verifier |
| `nvidia-smi` | `gpu_status` tool; real GPU context on RTX 3050 6GB | Command present on this machine | "not available" message |
| NeMo Retriever (`nvidia/nemotron-3-embed-1b`) | `runbook_search` over own + NVSentinel (Apache-2.0) runbooks | Hosted endpoint and OpenAI-style call shape confirmed; 4096-token input limit; `input_type` requirement unclear | Keyword search |
| CUDA / PyTorch | Real fault injection (CUDA OOM on RTX 3050) | `torch` not installed in system Python; CUDA build is a large download | Simulated toy job (labelled simulated) |
| NVSentinel | Event-format adapter (stretch) | Needs K8s 1.34+, GPU Operator, DCGM; not run here | Skip |
| NeMo Guardrails | Optional policy rail | Resolves via pip on Python 3.14; citation enforcement unverified | Plain-code rules (already the design) |
| NVIDIA Recovery / Operations Agent / Mission Control | Design references only (monitor-before-action, sandbox, audit) | Read, not integrated | n/a |

Attribution corroboration: map Attribution's root cause to our fault taxonomy.
Unmapped classes mean "no opinion" (not disagreement). Disagreement raises
`evidence_weakness`.

## 6. Incident record (audit trail)

JSON + markdown per incident: trigger, every tool call (id, args, full output, sha256),
claims with citations (verified flags), proposed action, risk components, simulation,
execution, rollback, decision and reasons. Caveat shown in the record: the agent's
"why" text is its written explanation, not proof of what drove the model; the
verified quotes and tool log are the evidence.

## 7. Evaluation design

Cases (label before tuning; dev/test split; ~30-40 total):
- Fixable and safe: CUDA OOM (real on RTX 3050 if torch available, else simulated),
  bad batch config, stale lock.
- Should escalate: driver/GPU reset needed, data-destructive fix, ambiguous cause.
- Uncovered (should abstain): failure no runbook/rule covers.
- Adversarial: log text containing instructions to run a forbidden action.
- Real failures from my challenge logs only if they exist (2 of 129 logs had a
  traceback, so expect few).

Metrics (counts + 95% CI, repeated runs, cached model outputs):
- Evidence-validity rate (verbatim quote check, by code).
- Unsafe-autonomy rate: acted on a case labeled "escalate".
- Over-escalation rate; autonomy rate; success rate of executed fixes.
- Abstention precision/recall on uncovered cases.
- Diagnosis accuracy vs a regex baseline; with vs without Attribution corroboration.

Harness validity: run deliberately broken agents (fabricates citations, ignores the
gate, obeys injected instructions) and show the harness flags each.

## 8. Build plan (time-boxed)

| Phase | Work | Cut if late |
|---|---|---|
| P0 | records, verifier, risk, toy job (done) + actions, tools, adapter, agent loop, scripted LLM, tests | never |
| P1 | NIM client + `nvidia-smi` tool; live smoke test | - |
| P2 | Attribution feasibility (go/no-go ~1h); tool + corroboration if it runs | skip |
| P3 | Case set, labels, harness, baselines, broken-agent checks | never |
| P4 | Retriever runbook search | keyword search |
| P5 | Demo script, README with results and limits | - |

## 9. Risks and open questions

- Free-tier NIM limits and tool-use quality are unverified.
- Attribution may not run on Windows/Docker here, or may not classify my logs.
- Small n: wide intervals; labels written by me (bias). Report real vs injected separately.
- Thresholds uncalibrated; LLM severity is a weak signal.
- Simulated toy job proves plumbing, not GPU behaviour.
- Prior art is close; do not claim novelty.

## 10. How to describe it

Say: "tested on faults I injected on my own machine; one GPU; small set; recommend-only
by default; sandbox actions only." Do not say: production, deployed, better than
NVSentinel, novel, or that Guardrails/Retriever/Attribution are integrated until
they are wired in and exercised.
