# GPU Xid errors

Symptom: the kernel or driver log shows "NVRM: Xid <number>", for example "Xid 79, GPU has fallen off the bus".

Cause: Xid codes report GPU or driver faults. Xid 79 means the GPU stopped responding on the PCIe bus. These are hardware, driver, power or thermal problems, not job configuration problems.

Action: do not change job settings. A GPU reset or node drain affects every process on the device, so a human must decide. Record the Xid number, the time and the affected job.
