# NCCL collective timeout

Symptom: a watchdog reports that a collective operation (allreduce, broadcast) timed out after many milliseconds.

Cause: one rank stopped making progress or cannot reach its peers: a crashed worker, a network problem, or ranks that disagree about which collective to run next. It is not fixed by changing the batch size.

Action: find which rank stopped first and read its log. Network and rank failures need a human.
