---
type: Technical Reference
title: Comparison protocol evidence
description: Frozen task implementations, recovered log selections and remaining reproduction limits.
status: draft
confidence: high
last_updated: 2026-10-22
---
# Evaluation evidence

436 allowlisted HRM-test evaluation headers were recovered, including later
Inspect reruns and September campaigns. Records retain producing-log paths,
header hashes, sample IDs, sample/pass counts and generation settings. Credentials,
server model arguments and authentication configuration were not copied.

Versioned suites live under `src/mimir/evaluation/suites`. Custom tasks are
ordinary Inspect tasks. Eight Danish tasks come from the frozen September 25
run's source snapshot. The direct clients call Inspect AI and EuroEval; no TSV
execution backend, proxy, runtime model patch or score repair was ported.

The later DROP producer reports **9,535 samples**, not the older guide's 9,536.
The broken earlier DROP protocol stopped at a blank line; the selected built-in
Inspect protocol has no such stop sequence. HellaSwag's later multiple-choice
10-shot format and later MMLU/Winogrande/GSM8K variants are separate protocols.
Historical exceptions retaining original Mimir/HRM-Text or anomalous Qwen results
are documented in the manifest, never applied to new measurements automatically.

BERTScore rescoring uses stored final answers, xlm-roberta-large revision
c23d21b0620b635a76227c604d44e43a9f0ee389, layer 17, FP32, no IDF or baseline
rescaling. Empty answers score zero. Truncation is reported. The source counts
are 500 Nordjylland, 960 WMT EN-DA and 973 GovReport observations. No generation
rerun is implied by rescoring.

Superseded during implementation (2026-10-20): current EuroEval checkout 18.2.0
was initially considered for the dependency pin; it is unpublished and is not
the comparison-producing version. Recovered result records identify **17.7.0**,
one pass, few-shot, test split for angry-tweets, DALA, citizen tests and idioms.
The package and lock now pin 17.7.0. Source results preserve individual pass
statistics rather than presenting ten passes that were never run.

Inspect logs and normalized per-sample records preserve generations, targets,
raw scores and epoch/pass IDs. Mean metrics merge sample sums/counts; MCC/macro
F1 and pass@k have separate sufficient-statistic reducers. W&B is optional and
registers each metric explicitly before publishing a whole record with a
fractional epoch axis.

## Remaining comparison qualification

Recovered headers are evidence, not proof that today's downloaded datasets are
identical. Some tasks lack immutable dataset revisions or frozen bootstrap
membership. Historical model-specific chat-template variants are not fully
reconciled; export-owned templates remain the default, with an explicit server
spec required for overrides. Full benchmark replay, BERTScore encoder download,
EuroEval execution and judge-capacity behavior have not run in this initial CPU
campaign. Protocol manifests therefore retain qualification notes. Do not claim
published leaderboard reproduction from the local wiring fixtures.

## Serving toolchain repair (2026-10-22)

The first XXS campaign's 165 evaluation attempts failed before producing scores:
FlashInfer sampling JIT could not find `nvcc`. The installed runtime wheels were
not a complete compiler toolchain. Merely pointing CUDA_HOME at the original
mixed-version wheel directory is insufficient. Subsequent real-server preflight
also identified required cuRAND, cuBLAS and NVRTC headers.

`provenance/serving-toolchain.json` pins an isolated CUDA 13.2 compiler/header
installation. With the prepared environment active, run
`python tools/bootstrap_serving_toolchain.py .runtime/cuda-toolkit-13.2` and set
`server.cuda_home` to the returned directory in evaluation job configurations.
The server process receives CUDA_HOME/CUDA_PATH and its own compiler/interpreter
PATH; sibling environments remain untouched. Runtime library search paths are
not globally replaced. Server compatibility includes toolchain and compute dtype.

Serving now explicitly selects BF16 (matching training compute), instead of
allowing FP32 exported weights to select FP16 automatically. N-gram models use
`--no-async-scheduling`, as required by the pinned fork's recurrent n-gram cache.
Compiled execution remains enabled; each campaign task uses one GPU (TP=1).
`tools/qualify_serving.py` waits for an available GPU, tests generation and server
reuse, and optionally runs a small explicit qualification suite through Inspect.
This is a serving smoke test, not a benchmark score or numerical parity test.

The last 1,000 training steps are summarized in
`qualification/xxs-training-comparison.json`: arithmetic means of 200 logged
training batches per completed run. These are training observations, not held-out
or downstream measurements. Muon's default learning rates were not tuned.

A real one-sample Inspect preflight exposed a second client incompatibility:
Inspect rejects simultaneous `sample_id` and `sample_shuffle`. Frozen sample IDs
now take precedence; the historical shuffle seed is passed only when no explicit
IDs exist. The manifest retains both pieces of provenance and its sample set is
unchanged. The offline Inspect regression includes both fields and two passes.

Qualification completed on 2026-10-22: compiled BF16 generation and server reuse
passed on B200 for baseline, Engram, MoE and MoS, each TP=1. Engram additionally
passed a real one-sample BoolQ Inspect run using the frozen selection. Relevant
serving/evaluation/scheduler CPU tests: **27 passed**. Evidence:
`qualification/serving-toolchain.json`. This supersedes the startup blocker,
not the full benchmark-reproduction limitations above.

The live native queue was backed up before repair. All 231 evaluation jobs now
specify the isolated toolchain and BF16; 165 failed startup attempts were returned
to pending with attempt history preserved. All 66 temporary repair holds were
released and 10 unattempted blocked merges restored. No training state or user
hold was changed. Training retains terminal-attempt handoffs even if evaluation
or administrative jobs fail. The owned coordinator launches fresh evaluation
workers, which load the rebuilt Mimir wheel.

After release, the coordinator successfully exported balanced MoE and claimed
eight baseline evaluation attempts on GPUs 0–7. The live queue had zero holds;
33 balanced-MoS evaluations remain dependent on its pending training/export.

The first full task wave then exposed separate client/protocol adapter defects,
now covered by an additional qualification:

- Explicit OpenAI `responses_api=false` selects Chat Completions. The Responses
  endpoint rejected Inspect's few-shot assistant items with null IDs; no prompt
  text, choices or generation limits were changed.
- Danish `max_gen_toks=null` belonged to the historical `queued_danish` wrapper,
  not its direct task factories. Removed that argument from direct manifests.
  Preserved producer headers confirm solver caps (e.g. Daisy 100, DALA 8) and
  IFEval's evaluation-level 2048-token limit. All eight dataset counts match.
- HumanEval requires `human-eval==1.0.3`. Danish IFEval requires the pinned
  `josejg/instruction_following_eval` revision and langdetect, now in the
  evaluation extra and lock. Danish PIQA needs a separate runtime dataset;
  the copied data-only artifact has a receipt in `provenance/piqa-data.json`.
  Supply it via `task_args.dataset_path`; it is not redistributed in the wheel.

Real single-sample runs passed for few-shot MMLU, Daisy, DALA, Danish IFEval and
Danish PIQA. Runtime repair manifests are new files, preserving original attempt
paths and contents. Explicit transport options are carried in the Inspect call
arguments (`generation.model_args`) so already-running workers can use them on
subsequent jobs without interruption; new clients also default to Chat
Completions. Active attempts retain their snapshot; finished results are retained.

Client repair released 211 temporary holds, updated 216 pending/retried jobs and
retried five client failures. Eleven tasks had completed at release; active
attempts were not interrupted. Additional native `--eval-worker` processes were
launched only on GPUs reported available, with PID/create-time receipts under
the runtime campaign. They share transactional resource claims and are workers,
not recovery controllers. The original coordinator remains the sole controller;
its GPU availability gate also waits for these workers before training. No
unrelated process is signalled. The expanded targeted CPU suite passes 29 tests.

## EuroEval process isolation and continuity repair (2026-10-23)

The idle campaign was traced to EuroEval 17.7 calling `sys.exit(1)` at import
when the training environment contains `flash_attn`. This escaped the job's
Exception handler, killed its worker and caused the coordinator to exit on a
nonzero worker status. Restarting without changing this behavior was insufficient.

Supersedes the fatal-worker limitation noted in the training runbook: scheduler
jobs now record backend SystemExit as terminal failure and release their resource
claims. The coordinator warns on worker-process failures, periodically recovers
expired dead-owner leases, and continues scheduling. KeyboardInterrupt is not
swallowed; live owners and explicit holds remain protected. Regression tests
exercise both backend exit and continuation to training after worker failure.

EuroEval runs in a separate Python environment without FlashAttention, using
`controls.euroeval_python`. The native worker retains its persistent GPU server;
the subprocess is a CPU-only remote API client. Training and serving dependencies
are unchanged. Reproduce the environment with `uv venv .runtime/euroeval`, install
`provenance/euroeval-client-requirements.txt`, then install the built Mimir wheel
with `--no-deps`. The manifest records installed versions and excludes local
wheel paths. EuroEval 17.7 import and remote Benchmarker construction passed.
All 36 EuroEval jobs across nine runs received the isolated interpreter setting.
Twenty-one targeted scheduler/evaluation tests passed after rebuilding the wheel.
The restarted coordinator claimed the four baseline EuroEval tasks and four GPU
server processes were observed using memory; full EuroEval completion remains
separate from the import/constructor qualification.

## Dynamic single-GPU assignment (2026-10-23)

Fixed assignment left GPUs 1–4 empty while 55 ready tasks remained in queues
assigned to GPUs 0/5/6/7. This was queue imbalance, not absent work. Pending
campaign evaluations now set `allow_gpu_reassignment=true`; the preparation tool
also enables this for new runs. An idle worker may claim any eligible TP=1 job.
GPU, port and resource changes happen inside the SQLite claim transaction before
reservation and attempt snapshot publication. Busy resource checks, dependencies,
user holds and active snapshots remain authoritative. Pinned jobs and TP jobs
are not moved. Non-GPU resources (including judge reservations) are retained.

Seventeen scheduler/preparation tests passed against the rebuilt wheel, including
atomic reassignment snapshots, blocked-resource rollback and pinned/TP exclusions.
147 pending jobs were enabled at rollout; four additional native workers launched
on observed-free GPUs 1–4. The single coordinator and active evaluations were not
interrupted. Subsequent worker launches load the same dynamic assignment code.

## DROP tail latency observation (2026-10-23)

Balanced-MoS DROP ran as one 9,535-sample job with four concurrent requests and a
1,024-token output cap. At inspection, vLLM reported 9,490 completed requests,
all ending with `length` and none with `stop`; total completed output tokens were
9,717,760 (=9,490 ×1,024). Throughput was about 1,756 generated tokens/s, explaining
roughly 93 minutes for the full 9.76-million-token output budget. This establishes
length-cap exhaustion, not its cause (e.g. EOS learning versus template behavior).
Dynamic GPU assignment moves whole pending jobs; it cannot split an active DROP
job. Once other jobs finish, this leaves seven GPUs idle and delays all-GPU
training. Future preparations should shard DROP by disjoint frozen sample IDs
and merge sample statistics, while retaining prompt, generation cap and pass
count. Concurrency increases need measured throughput qualification.
