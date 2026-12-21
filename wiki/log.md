# Update log

- 2026-12-21 Added the [MTC v1.8 variant runbook](pages/mtc-v18-variants.md) and verified both historical samples’ epoch arrays.

- 2026-12-15: Verified the [cross-state serving patches](pages/cross-state-serving.md)
  against both pinned fork revisions and updated the bootstrap checksums.
  The CPU run with freshly patched sources passed 377 tests and 28 subtests.
  Three evaluation tests failed on a missing Inspect AI dependency. All seven
  evaluation tests passed in an isolated rerun with locked dependencies,
  covering all 380 tests across both runs. The uv 0.13.3 lock check passed.
  GPU checks were not repeated.

- 2026-12-15: Documented [agreement-free DFM15 reconstruction](pages/training-corpus-rebuild.md#dfm15-decontaminated-2026-12-15) and HF input inventory.
- 2026-11-22: Completed opt-in [cross-state serving](pages/cross-state-serving.md) patches and both-node BF16 GPU parity; recorded isolated deployment and upstream experiment queueing.

## 2026-10-20

Created independent Mimir package and OKF v0.2 bundle. Captured
  native working-tree provenance and dependency patches, ported model/training,
  implemented versioned checkpoints and SQLite scheduling, recovered comparison
  evidence, and qualified isolated CPU training/export/evaluation/resume.

Added opt-in single-stream looped recurrence, including absent H stacks,
cache/gradient checks and automatic LR handling. Qualified H MoE / L MoS
with independently selected residual levels and dense/sparse execution.
Inference export explicitly rejects looped recurrence pending fork support.

Prepared the initial implementation push to schneiderkamplab/Mimir on GitHub,
preserving the existing main history and initial MIT notice under licenses/.
Imported native code retains its Apache license and provenance. Runtime
environments, checkpoints, builds and logs remain excluded from Git.

## 2026-10-21

Added independent opt-ins for persistent H residual streams and branch-specific
L expert mixtures, with a preset and native CPU coverage. Branch mixtures retain
MoS top-k support and top-1 surrogate gradients. Small asymmetric initial mixer
preferences let copied experts specialize. Old checkpoints missing the flags
retain their disabled meaning. Inference exports reject the new semantics until
the pinned forks support them. See [the reference](pages/persistent-h-streams.md).

## 2026-10-22

Added an AGENTS.md verification checklist covering patched-dependency preservation,
source-versus-installed-wheel checks, CPU tests, isolated qualification campaigns,
and documentation validation. Verification reports must distinguish historical
results and unrun GPU checks from current evidence.

- 2026-10-22: Prepared four XXS DFM15 20K capacity ablations with native Mimir scheduling; 152 jobs held, zero attempts. Added atomic plan holds, capacity/queue tests and the linked campaign runbook. No training or evaluation started.

- 2026-10-22: User authorized activation of the XXS campaign after GPUs become free, then specified task-parallel evaluation without TP. Added native idle-GPU coordinator, filtered transactional claims and wait-state monitoring. Bound training to eight GPUs and evaluation to eight independent TP=1 workers; released 152 jobs and launched the detached coordinator. Verified waiting on existing GPU users with zero attempts. Installed pinned FA4 only in Mimir's isolated environment; CPU import and targeted tests passed.

- 2026-10-22: Implemented optional DeepSeek-V3-style MoE/MoS bias balancing, optimizer-step/GAS/distributed counting and persistent selection-only buffers. Updated reproducible Transformers/vLLM patches for inference. User requested one baseline Muon and two balanced-routing XXS runs; added the extension recipe and native queue-registration helper. Existing campaign settings remain unchanged.

- 2026-10-22: Completed and released the three additional XXS runs: one baseline Muon, balanced MoE and balanced MoS. Verified 266 jobs, no holds, zero attempts and a live GPU-waiting coordinator. Full CPU suite: 309 tests/28 subtests; installed feature checks: 17 tests/12 subtests. Fixed periodic queue backup replacement and verified its failure path (12 scheduler tests); restarted only the owned idle coordinator to load the fix.

- 2026-10-22: Fixed mixed-precision export inference: a BF16 recurrent initial-state parameter had caused FP32 EMA weights to reload as BF16. Export now uses lossless common persistent-state precision while preserving rotary buffer reconstruction and exact validation. Retried the real XXS default step-20000 export successfully on CPU; its 33 eval tasks remain pending GPU availability. Added mixed/uniform BF16 live/EMA regression tests and passed the isolated CPU continuation campaign.

- 2026-10-22: Diagnosed XXS evaluation startup failures in FlashInfer's incomplete
  CUDA compiler/header toolchain. Added isolated pinned bootstrap, explicit BF16,
  n-gram synchronous scheduling and real generation qualification tooling. See
  [evaluation evidence](pages/evaluation.md). Recorded final-window XXS training
  comparisons separately from downstream scores.
- 2026-10-23: Full evaluation rollout exposed and fixed Chat Completions transport,
  null legacy-wrapper task arguments, missing HumanEval/IFEval dependencies and
  the external PIQA data path. Five additional real client smoke tasks passed;
  all repair holds released, failed attempts requeued, successful results kept.
- 2026-10-23: Queued two fresh XXS/DFM15 Muon LR ablations (matrix multipliers
  100 and 300), preserving auxiliary rates and all other training settings.
  Added configurable extension recipes and live-setting inheritance regression.
- 2026-10-23: Fixed repeated idle-coordinator exits caused by EuroEval's
  FlashAttention import guard. Added isolated remote EuroEval execution, terminal
  backend-exit handling and coordinator recovery after worker crashes. Requeued
  affected attempts and restarted the single coordinator.
- 2026-10-23: Removed fixed per-GPU queue imbalance with opt-in transactional
  reassignment of pending TP=1 tasks; activated it for the XXS campaign and
  launched native workers on four observed-idle GPUs. Seventeen tests passed.
- 2026-10-28: Re-read completed XXS logs and extracted successful downstream
  task headers. Muon ×100 reverses the initial training-loss interpretation;
  downstream evidence is mixed. Recorded scratch evidence separately from
  untested continual-pretraining and H-stream/looped-recurrence hypotheses.
- 2026-10-28: Added width-128 XXXS preset and scheduled four 50K DFM15 runs
  (baseline, MoE, L MoS, Engram) using common Muon ×100. Added generic recipe
  selection, explicit capacity tolerance and eight-way frozen-sample DROP
  sharding; 19 targeted tests passed. Coordinator waits for unrelated GPUs.
- 2026-10-29: At user request stopped XXXS baseline after validated step_10000,
  prepared exact continuation and held all pending jobs. Kolibri was downloaded
  and prepared only; user explicitly requested no launch.
- 2026-11-02: Added tools/rebuild_corpus.py as the single Mimir Training Corpus 1.0 rebuild entry point: it drives the HRM-Text serial queue through published actions only (no sibling imports, no machine-specific default root), requires matched receipts per version, validates the sampled corpus against the V1 contract via mimir.corpus.validation, and writes a provenance receipt. Four CPU tests added and the real DFM9-lineage corpus validated (10 epochs, 2,428,697,540 rows, 202,238,551,523 tokens). See [Mimir Training Corpus 1.0 rebuild](pages/training-corpus-rebuild.md).
- 2026-11-03: Rebuilt the MTC v1 plan as a fully self-contained Mimir build: MTCv1/ vendors the verified DFM1-8 serial rebuild machinery (27 scripts, 6 config locks, git bundles for era revisions 45a297f/a6549a8/038e9a5/cd88c93 + data_io 0483afe, derived dfm1 input lock, dfm3 fallback lock, 28 later-acquisition pins with 20 snapshot mappings, and an agreement manifest with DBC/Lex.dk digests); tools/build_mtc_v1.py materializes a transient git repo from the bundles (zero code patches), composes the data/ overlay with read-only HRM-Text references, acquires ~0.70 TB of pinned HF inputs plus the two agreement datasets, drives the queue through generations 1-8 requiring matched receipts, and validates the DFM8 sample against the V1 contract. Superseded and removed tools/rebuild_corpus.py (it drove the HRM-Text queue and only covered gens 7-9). Six CPU tests pass; see [MTC v1 rebuild](pages/training-corpus-rebuild.md).

## 2026-11-03 — MTC v1: self-contained + reduced modes implemented

- `tools/mtc_selfcontained.py`: 51 exact-string patches over the vendored
  recipes — conditional comparisons (`matched` vs `self-contained` receipts),
  `status_ok` gates, adopt-the-frozen-lock recover paths (dfm6/7/8),
  optional agreement staging in the queue, per-dataset count-guard relief.
- Vendor now ships 175 files incl. the dfm7 (4.4 GB) and dfm8 (1.4 GB)
  special-source trees and 9 extra subprocess-referenced scripts
  (`join_tokenized_shards.py`, `build_tokenized_dfm7/8_tree.py`,
  `prepare_dfm7_special_sources.py`, shard/split/convert helpers).
- Driver: `--reference-root`/`--agreement-root` both optional (mode matrix in
  the page), `agreement-status.json` guard, `{{HRM-Text}}` path rebasing into
  the build tree, per-dataset lock filtering, refusal of references without
  agreements. 10 tests green.

- 2026-11-11: Inspected MTC v1 joint rebuild: stopped at DFM1 metadata comparison after all 17 arrays passed; isolated missing historical tokenizer_path metadata. DFM2–8 remain pending. See [rebuild runbook](pages/training-corpus-rebuild.md).

- 2026-11-11: Fixed MTC sampled-metadata portability without new CLI flags; 14 CPU tests passed, tokenizer hashes matched, and resumed the joint build from DFM1 comparison. See [runbook](pages/training-corpus-rebuild.md).

- 2026-11-11: Clarified MTC v1 exact DFM8 target, added HF-default portable tokenizer selection and complete-byte/frozen-manifest verification (18 CPU tests); documented direct-build and HF packaging opportunities.

- 2026-11-11: Measured 32 fresh conversion jobs with exact payload matches; none justified additional HF packaging (slowest 151 s). Fixed missing datasets==4.8.5 in dedicated MTC environment and locks.

- 2026-11-11: Measured MTC comparison I/O; installed eight-reader range comparisons with resumable receipts and ordered SHA256 proofs (22 tests passed), preserving the current partly completed serial scan.

- 2026-11-11: User declined parallel readers; reverted that implementation without interrupting the ongoing serial MTC comparison.

- 2026-11-12: MTC DFM1–4 verified; repaired DFM5 Sapient inventory check to resolve the reference overlay symlink. Exact 4,891-task inventory equality confirmed.

- 2026-11-12: DFM5 verified; repaired DFM6 historical acquisition-directory rebasing for three pinned Nemotron Agentic inputs. All 10,523 runtime input paths resolve.

- 2026-11-13: MTC v1 completed: DFM8 tokens.npy and all seven sampled epochs (29 NPY files) byte-identical; portable metadata and final corpus validation passed. Frozen SHA256 baseline and final provenance receipt saved.

- 2026-11-13: Implemented and launched CPU-parallel direct MTC v1 construction; 25 focused CPU tests passed. Final 29-file equivalence remains pending. See [corpus rebuild](pages/training-corpus-rebuild.md).

- 2026-11-13: Direct MTC v1 build completed: all 29 DFM8 NPY hashes, portable metadata and structural validation matched; approximately 87 minutes using cached raw inputs and 128 CPU workers. See [corpus rebuild](pages/training-corpus-rebuild.md).

- 2026-11-13: Prepared the direct MTC v1.5/DFM11 recipe (16,023 tasks, 12,226 inputs, ten epochs) and queued the CPU-parallel full build behind serial reference hash freezing. 29 focused tests passed; exact final verification pending. See [corpus rebuild](pages/training-corpus-rebuild.md).

- 2026-11-13: Fixed 11 declared-empty MTC v1.5 Parquet tasks after a partition-stage failure; six tests passed and the full build resumed with existing conversion receipts. See [corpus rebuild](pages/training-corpus-rebuild.md).

- 2026-11-14: Direct MTC v1.5/DFM11 construction completed: all 41 whole-file NPY hashes, portable metadata and structural validation matched. See [corpus rebuild](pages/training-corpus-rebuild.md).

- 2026-11-14: Implemented and launched direct MTC v1.8/DFM15 construction using verified Mimir v1.5 as its base cache, pinned HF additions, parallel native repairs and fused epoch assembly. Four focused CPU tests passed; final 13-file verification pending. See [corpus rebuild](pages/training-corpus-rebuild.md).

- 2026-11-14: Fixed the MTC v1.8 portable repository-key adapter for DFM13/14 materializers; five tests pass and the full build resumed from receipts. See [corpus rebuild](pages/training-corpus-rebuild.md).

- 2026-11-14: MTC v1.8 matched all 12 epoch arrays; corrected the final backing's unsigned-versus-signed NPY header and started a serial full-file hash recheck. Six focused tests pass; final qualification remains pending. See [corpus rebuild](pages/training-corpus-rebuild.md).

- 2026-11-14: All three direct MTC recipes verified: v1/DFM8 29 files, v1.5/DFM11 41, v1.8/DFM15 13. Completed v1.8 signed-header recovery and native-policy structural validation; prepared separate recipe/provenance commits with converted caches and build artifacts excluded. See [corpus rebuild](pages/training-corpus-rebuild.md).

- 2026-11-14: Migrated 542 GB of HF inputs into verified Mimir-owned storage, then deleted both redundant rebuild trees after metadata archival. Post-deletion checks passed for 83 final arrays and 38,158 input views; approximately 28.8 TiB additional filesystem free space observed. See [corpus rebuild](pages/training-corpus-rebuild.md).

- 2026-11-22: Added cross-state Transformers/vLLM adapter design and focused CPU qualification; full regression/GPU checks pending.
