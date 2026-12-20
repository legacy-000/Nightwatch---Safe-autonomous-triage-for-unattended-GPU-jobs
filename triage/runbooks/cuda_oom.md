# CUDA out of memory

Symptom: the job stops with "CUDA out of memory" or "out of memory" and a request to allocate more MiB than is free.

Cause: the peak memory of a training step (model, activations, optimizer state, and the batch) is larger than the GPU memory limit. Peak memory grows with batch size.

Fix: lower batch_size in job.json so the estimated peak fits under the memory limit. Gradient accumulation keeps the effective batch size. The change is reversible: keep a backup of job.json.

Check: re-run one step (a probe) after the change before restarting the full job.
