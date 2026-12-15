---
type: Runbook
title: Training, checkpointing and recovery
description: Exact continuation, explicit initialization and suspension boundaries.
status: draft
confidence: high
last_updated: 2026-10-20
---
# Training and checkpoints

Checkpoint schema 1 uses one immutable directory per tag. Each rank writes its
RNG state; model/optimizer state, EMA slots, configuration, corpus metadata,
recurrence buffers and sample cursor are included. The manifest records total
schedule steps, world size, file sizes and SHA-256 hashes. Publication fsyncs
files and atomically renames a sibling partial directory. Interrupted partials
are never accepted by checkpoint waits or exact resumes. Older ephemeral
directories are removed only after the replacement validates.

Exact continuation validates the contract and original optimizer/configuration,
corpus metadata, schedule length and rank layout. Source code hashes are only
provenance. Python, NumPy and Torch are seeded per rank; DataLoader owns a separate
generator so rebuilding an iterator cannot advance restored training RNG state. Changing world size is rejected for exact RNG continuation; existing
row-cursor helpers do not establish bitwise continuation across world-size
changes. Corpus metadata equality does not prove unchanged token contents;
production immutable corpus identity qualification remains outstanding.

`checkpoint import --mode weights` deliberately discards optimizer, EMA, RNG,
cursor and schedules and records that decision. Use `initialize_from` for this
artifact; optimizer/EMA then initialize from the loaded weights. Exact imports
require every necessary state component. Historical checkpoints missing RNG or
total schedule state are rejected, not relabeled exact. DCP and unsharded
weights are supported. Do not load checkpoints from untrusted pickle sources.

`train --suspendable` enables the portable disk controller. Specify a checkpoint
path and optional `suspend_after_steps`. One advisory lock owns recovery. A
runtime `suspend.request` in the control directory requests a boundary stop;
`hold` prevents restart until explicitly removed. The worker publishes a complete
checkpoint and exits with status 75; the controller validates and restarts from
that checkpoint. Unexpected training failures are surfaced, not endlessly retried.

The CUDA controller/launcher/shim protocol has CPU tests and is opt-in through
`suspension_backend=cuda suspension_settings=/path/to/settings.json` together with
`--suspendable`. Settings supply shim/NCCL libraries, Redis and cuda-checkpoint
executables; exactly one launcher/supervisor owns recovery. The default is the
qualified disk path. GPU execution of this new CLI integration and a distributed
disk-suspension controller remain unqualified.
Do not launch multiple recovery controllers or use the single-process disk
supervisor inside each torchrun rank. Use scheduler-managed whole-launcher
checkpoint/restart boundaries for distributed training until that integration
is qualified. This is an outstanding acceptance item, not a CUDA parity claim.

Export validates the complete checkpoint, explicitly selects EMA or live weights,
converts only Mimir2, preserves tokenizer-owned templates and checks serialization
parity. Missing named EMA state raises. Exports publish by atomic directory rename.

## Mixed-precision export serialization (2026-10-22)

The first real XXS EMA export exposed a dtype-inference failure: the converted
model's first parameter, `model.z_L_init`, was BF16, while its 26 trained/EMA
parameter tensors were FP32. Transformers inferred BF16 for config.json from
that first parameter and reloaded FP32 weights as BF16. Exact serialization
validation correctly rejected FP32 versus BF16 logits; the checkpoint was intact.

Export now promotes floating persistent model state to a common lossless dtype
before saving and records the source and exported dtypes in export_receipt.json.
Mixed FP32/BF16 state exports as FP32; uniformly BF16 state remains BF16. The
nonpersistent rotary frequencies retain their constructor precision, matching
reload behavior. The zero-tolerance dtype-and-logit validation remains unchanged.
Regression tests cover both precision layouts with live and named EMA weights,
and check every reloaded persistent tensor against the selected checkpoint state.

The default XXS step-20000 export was retried on CPU through the native queue.
Attempt 1 remains recorded as failed; attempt 2 succeeded. All 33 evaluation jobs
remain pending and eligible after GPU availability, with the original detached
coordinator alive. No checkpoint or unrelated GPU process was changed. The
isolated CPU train/checkpoint/export/evaluate/exact-resume/suspension campaign
also passed; see the [qualification record](../../qualification/export-precision.json).

## Muon learning-rate follow-up (2026-10-23)

The first Muon run used the Adam-scale base rate with `muon_lr_scale=1` and
underperformed in final-window training loss. Two fresh seed-0 XXS/DFM15 20K-step
runs are queued via `campaigns/xxs-dfm15-20k/muon-learning-rates.json`:
`muon_lr100` and `muon_lr300`, changing only `muon_lr_scale` to 100 and 300.
Embedding/head base LR remains 0.00022; automatic recurrence scaling, 2K warmup,
weight decay, data, batch size and evaluation protocols remain unchanged.
At full backprop depth (H=2, L=3 calls), effective matrix rates are respectively
H=0.011/L=0.00733333 and H=0.033/L=0.022. During recurrence/warmup ramps the rates
follow the existing automatic schedule. The optimizer applies this LR to both
matrix updates and decoupled decay; the decay coefficient remains 0.1.

This brackets the 0.02 hidden-matrix LR in the
[upstream Muon example](https://github.com/KellerJordan/Muon), without assuming
that rate is optimal for a recurrent model. Auxiliary AdamW rates are not scaled.
These are fresh runs, not continuations of the underperforming checkpoint.

The extension utility accepts `--recipe` and inherits live repaired evaluation
configuration rather than stale preparation snapshots. Regression validation
covers unchanged existing jobs, inherited serving settings and terminal-only
training handoffs. Each added run has 38 jobs (including 33 TP=1 task jobs).
All 76 jobs are released, serially after balanced MoS and then each other;
training does not depend on successful merges. The existing coordinator remains
responsible for GPU availability and training launches.

At registration the previous coordinator was no longer alive: it had exited
because an evaluation worker returned nonzero. Restarted exactly one native
coordinator; startup recovered dead-owner attempts and the GPU probe reported no
external users. New LR jobs were verified pending with zero holds. The current
coordinator still surfaces an unexpected worker-process exit as fatal; automatic
recovery from repeated worker crashes remains an operational limitation.

User hold (2026-10-23): do not start training yet. Both Muon LR training jobs
are pending with explicit holds. The 100× launch had already begun before the
request; its verified owned launcher was stopped and its failed attempt retained.
Do not release either hold without a subsequent user instruction. Evaluation
jobs were not held by this request.

Superseded later on 2026-10-23: the user explicitly requested training to run
again. Released both Muon LR training holds; retain serial 100× then 300× order
and terminal evaluation handoffs. The earlier interrupted launch remains in
attempt history.
