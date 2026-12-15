---
type: Experiment
title: XXXS DFM15 50K architecture campaign
description: Four released scratch runs with a shared Muon configuration and sharded final evaluation.
status: draft
confidence: high
last_updated: 2026-10-28
---
# Scheduled campaign

User requested 50K-step XXXS baseline, MoE, L-stack MoS and Engram tests on the
same data. See the [recipe and runbook](../../campaigns/xxxs-dfm15-50k/README.md).
XXXS is a newly added width-128 preset, keeping XXS depth and recurrence. Muon
×100 is the stated common optimizer assumption; no response to the optional
optimizer preference question was received before scheduling.

Prepared and released 180 jobs: four training runs, four checkpoint waits, four
exports, 160 evaluations and eight merges. Every new job was pending with zero
attempts at release. The detached native coordinator checks eight GPUs and waits
for existing unrelated processes; it does not signal them. Live SQLite resides
on local /var/tmp, with recoverable snapshots in the runtime campaign directory.
Older campaign queues were not restored or modified by this scheduling request.

The source corpus metadata/tokenizer match the previous DFM15 campaign. Final
EMA evaluation reuses the comparison suites and repaired serving/client setup.
DROP uses eight disjoint fixed-sample shards to avoid the previous one-GPU tail.
The generator now accepts a recipe and validates shard completeness and merged
counts. Nineteen targeted preparation, extension and scheduler tests passed with
the rebuilt package. GPU training of the new preset awaits resource availability;
these tests do not establish its convergence or throughput.

## User checkpoint stop, 2026-10-29

User requested stopping the active baseline at its next checkpoint and explicitly
cancelled starting Kolibri evaluation. The one-shot stop watcher validated the
published step_10000 checkpoint, then terminated only the recorded training
launch and descendants. Progress reached 10015 during checkpoint validation;
continuation is configured from the complete step_10000 snapshot. The interrupted
attempt remains recorded. All pending campaign jobs are held until a new user
instruction. No Kolibri jobs were registered or launched. Its pinned FP8 model
is downloaded under `.runtime/models/Kolibri-1`; model provenance is recorded in
`provenance/kolibri-1.json`.
