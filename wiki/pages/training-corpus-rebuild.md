---
type: Runbook
title: MTC v1 (Mimir Training Corpus 1.0) rebuild
description: Self-contained driver that materializes the vendored DFM1-8 rebuild pipeline, acquires pinned HF inputs, rebuilds every generation, and validates the corpus against the V1 contract.
status: draft
confidence: high
last_updated: 2026-12-21
---
# MTC v1 (Mimir Training Corpus 1.0) rebuild

MTC v1 is the full DFM8 corpus. Mimir v1 is the DFM8 XL EMA step_1650000
checkpoint (verified mapping, 2026-10-20), and the DFM8 union is the DFM7
union (10,651 tasks) plus 69 additions, so a faithful rebuild spans the whole
DFM1-8 lineage. `tools/build_mtc_v1.py` reconstructs that lineage entirely
inside this repository: every DFM1-8 input comes from pinned Hugging Face
packages, and the only non-HF inputs are the two agreement-based datasets
(DBC, Lex.dk), supplied by the caller.

## Architecture

- `MTCv1/` (committed, plain directory — not a submodule) vendors the verified
  serial rebuild machinery: 27 scripts (queue driver, recipes for gens 1-8,
  converters, tokenizer drivers, acquisition tools), 6 config locks, git
  bundles for the HRM-Text main repo and the data_io submodule, and a sha256
  manifest. Era pins: main-repo revisions 45a297f/a6549a8/038e9a5/cd88c93,
  data_io 0483afe.
- Derived build inputs (generated at vendor time from the frozen locks and
  receipts): `dfm1_input_lock.json` (45 HF sources re-stamped as `resolved`),
  `dfm3_input_lock.json` (regenerate fallback only), `later_acquisition_pins.json`
  (28 pinned repos with allow patterns + the 20-entry friendly→repo snapshot
  map extracted from the frozen recipes), and `agreement_manifest.json`
  (sha256 of all 24 DBC + 1 Lex.dk input files).
- `builds/` is gitignored. `materialize` recreates a transient git repository
  from the bundles so the recipes' `git show <era-rev>:<path>` calls resolve
  with zero code patches, then composes `builds/MTCv1/data/` as an overlay:
  symlinks to caller-supplied agreement datasets, plus read-only HRM-Text
  comparison references (sampled_dfm, sampled_dfm2-8, tokenized trees,
  filtered_sources, converted receipt trees). All writes stay under
  `data/rebuild_hf_dfm/`.
- `acquire` downloads: DFM1 (≈550 GB incl. sapient_cleaned) via
  `prepare_dfm_hf_replay --input-lock --download`; the 28 pinned DFM6/7/8
  repos into `later-acquisition` (each file sha256-verified against the
  frozen locks, snapshot symlinks materialized); DFM5 (≈2.3 GB, 82 repos) via
  `rebuild_dfm5_acquire`. DFM2/3/4 run in the queue's default hf-package mode
  (≈147 GB of published packages fetched by the recipes themselves).
- `rebuild` initializes the queue (recipe `dfm1-hf-v1`, plan tokenizer
  workers) and per generation 1..8 runs `enable-dfmN` + `run`, requiring
  `dfmN/verified.json == matched` before proceeding (epochs 4/4/4/5/5/5/6/7).
- `validate`/`receipt` check the DFM8 sample against the V1 contract
  (`mimir.corpus.validation`) and write `provenance/mtcv1-rebuild.json` with
  the per-generation receipts, materialize receipt, vendor manifest digest,
  and pipeline revisions.

## Usage

One command runs the whole pipeline (every stage is idempotent and resumable,
so an interrupted build continues from where it stopped):

```bash
.venv/bin/python tools/build_mtc_v1.py build \
  --reference-root /work/dfm/HRM-Text \
  --agreement-root /work/dfm/HRM-Text/data/downloads/datasets
```

Both roots are optional; the driver creates the dedicated `mtc` conda
environment from `MTCv1/requirements.txt` on demand (`--python` overrides it):

| `--agreement-root` | `--reference-root` | Result |
| --- | --- | --- |
| given | given | Byte-identical rebuild; every comparison runs and must end `matched`. |
| given | omitted | Same corpus, `self-contained` receipts (no historical trees to compare). |
| omitted | omitted | Reduced corpus without the DBC/Lex.dk-only task families; `self-contained` receipts; frozen locks rebased and filtered. |
| omitted | given | Refused (comparisons would mismatch by construction). |

Agreement datasets are consumed per directory: `dbc/` and `lexdk/` under
`--agreement-root` are each optional; whichever is absent is excluded. The
stages can also be driven individually (`materialize`, `acquire`, `rebuild`,
`validate`, `receipt`, `status`). Expected wall clock is roughly a day for
generations 1-8 plus several hours of downloads (≈0.70 TB total).

## Design notes

- The vendored recipes keep every guard: input locks, acquisition digests,
  stage gates, matched comparisons. The driver fails loudly instead of
  bypassing a gate.
- Self-contained mode is implemented as 51 exact-string patches
  (`tools/mtc_selfcontained.py`, applied at vendor time): comparison stages
  write `self-contained` receipts when the reference tree is absent, gates
  accept both statuses via a `status_ok` helper, and the dfm6/dfm7/dfm8
  recover-lock stages adopt the vendored frozen lock (rebased into the build
  tree) instead of re-deriving inventories from references.
- Reduced mode filters task families by prefix (`dbc__`, `dbc_repaired__`,
  `lexdk__` — the agreement-only families in
  `docs/mimir-training-corpus-collections.json`) from the rebased locks and
  relaxes only the count guards that are not statically recomputable (dfm5
  union size, dfm8 composition), gated on `agreement-status.json`.
- `consumed_inputs` cross-checks each snapshot file sha256 against the
  acquisition, so snapshot materialization via symlinks is sound.
- Token-id ceiling checks read 64 windows of 256K tokens instead of scanning
  the full tokens.npy.
- The dfm7 special-source shards (4.4 GB) are build inputs and both
  special-source trees (dfm7 4.4 GB, dfm8 1.4 GB) back the conversion
  comparisons, so they are vendored whole (175 files total).

## Verification evidence

- `tests/test_build_mtc_v1.py` (10 tests, 2026-11-03, CPU): vendor manifest
  integrity, overlay composition with era-revision resolution, corpus
  validation accept/reject, receipt writing, status output, self-contained
  materialization, per-dataset lock filtering, reference-without-agreements
  refusal, idempotent build chaining.
- Bundle verification: all four main-repo era revisions and data_io 0483afe
  resolve from the bundles alone; `git show 0483afe:prefix_config_dfm8.yaml`
  sha256 equals the pinned `5d9469ce…917636b`.
- Pins cross-check: all 28 needed repos present in the historical
  later-acquisition manifest with revisions equal to the frozen locks.
- All 52 vendored scripts compile and import under the `mtc` environment
  (pinned numpy/pyarrow/tokenizers versions).

## History

- 2026-11-02: `tools/rebuild_corpus.py` drove the HRM-Text serial queue
  (gens 7-9) from Mimir; validated the real DFM9-lineage sample (10 epochs,
  2,428,697,540 rows, 202,238,551,523 tokens). Superseded 2026-11-03 when
  MTC v1 was correctly identified as the full DFM8 lineage and the tool was
  removed in favor of the self-contained driver above.

## Observed build status (2026-11-11)

The joint build is stopped, not running: `tools/build_mtc_v1.py status`
reports DFM1 blocked in comparison and DFM2–8 pending. The last build log
update is 2026-11-04 06:54 (filesystem timestamp). Acquisition stages report
complete; both agreement datasets are enabled.

The last comparison passed all 17 DFM1 token/index arrays before failing
with `Sample metadata mismatch`. Read-only inspection on November 11 found
the only metadata difference is the missing `tokenizer_info.tokenizer_path`
in the rebuilt metadata; the reference contains its historical absolute
path. All other metadata values match. This is a portability/provenance
metadata issue, not an observed token-array mismatch. No DFM1 matched receipt
was written, and the MTC v1 rebuild is not yet verified. A repair must retain
tokenizer identity verification while handling machine-specific paths; no
comparison gate was bypassed or job restarted during this status inspection.

## Metadata portability repair and restart (2026-11-11)

The stopped state above is superseded by a resumed build. The vendored queue,
its reproducible vendor-time patch, and the existing runtime queue now ignore
only `tokenizer_info.tokenizer_path` when comparing sampled metadata. All token
and index arrays and all other metadata remain exact comparisons. The tokenizer
files themselves were independently SHA256-matched to
`d569c356b9c88d4fb5fc2ab43f0b9f9c445336d3121588f1f2f6e2bdbc6fdc0f`.
The original materialization receipt is preserved; the runtime migration and
updated manifest digest are recorded in
`builds/MTCv1/metadata-comparison-migration.json`.

No CLI flags were added. Resume the existing tree with
`.venv/bin/python tools/build_mtc_v1.py build`; stored roots and completed stages
are reused. The build was launched detached with CPU-only subprocess settings,
logging to `logs/mtcv1-build.log`. DFM1 must repeat its full exact comparison
before later generations can proceed; restart is not a successful final receipt.

Validation: all 14 tests in `tests/test_build_mtc_v1.py` passed, including
missing historical path acceptance and rejection of changed token contents,
vocabulary size, and maximum sequence length. Vendor-manifest integrity passed.

Follow-up status (2026-11-11): DFM1 now has a `matched` receipt for all 17
arrays and metadata under the path-normalization policy above. DFM2 completed
prepare/generate/tokenize/assemble/sample and is comparing `tokens.npy`;
DFM3–8 remain pending. The comparison process showed 21,180 minor page faults
and 20 CPU ticks over a three-second observation, confirming ongoing activity.
The earlier DFM2 recipe-hold log line was followed by automatic recipe enabling
and progression; it is not the current state.

## Live HRM-Text dependencies in the reference-enabled build

Inspection on 2026-11-11 confirms live symlinks to historical sampled,
tokenized, filtered and converted trees, plus the two agreement source
directories. These are read-only by pipeline convention, not filesystem-enforced
read-only mounts. Reference use extends beyond final array comparisons:
DFM6–8 recovery reads historical task inventories and tokenizer metadata;
DFM6/7 also dereference the tokenizer path recorded in reference metadata.
Thus this particular reference-enabled run still depends on HRM-Text being
available. The scripts and git era objects are vendored inside Mimir; historical
absolute paths also remain in provenance and frozen locks (runtime DFM6–8 locks
are rebased). The advertised no-reference mode is a separate configuration,
not a description of this active run.

## MTC v1 target and portability changes (2026-11-11)

The user clarified that the acceptance target is byte-identical DFM8
`tokens.npy` and all seven sampled epochs. Historical DFM1–7 reconstructions
are temporary proof scaffolding, not a permanent product requirement. Once
this Mimir build has proved the DFM8 output, replace the serial historical
lineage with direct acquisition/conversion/Gemma tokenization/final sampling;
retain source preparation and ordering, not unused intermediate BPE arrays.
This direct workflow is deferred until the current proof completes.

Supersedes the live-dependency details above for tokenizer and inventory
recovery: DFM6–8 now adopt frozen inventories in both modes, rather than
recovering them from historical trees or reopening tokenizer paths in metadata.
Reference symlinks remain for comparisons in this run. Corpus tokenizer
metadata omits execution paths, and portable config locks use `${MTC_ROOT}`.
Original execution logs and materialization receipts remain historical evidence;
they have not been rewritten to erase their recorded locations. Git bundles
remain immutable historical archives. Portable final provenance omits local
materialization roots and includes tokenizer identities.

Both tokenizer defaults now come from HF:

- BPE: `sapientinc/HRM-Text-1B` at
  `22097cbcecdd1301afe30a19a3ee61b96a9863e5`. The published tokenizer differs
  from the historical definition in ByteLevel decoder/offset flags and empty
  versus null BPE affixes. `MTCv1/tokenizer-lock.json` explicitly records these
  compatibility settings and requires the reconstructed semantic hash to
  match; vocabularies/merges are not substituted from local historical data.
- Gemma: `google/gemma-4-31B-it` at
  `3548789868c5356dbf307c98e6f609007b82b3eb`, retaining the historical explicit
  BOS postprocessor and semantic-hash verification.

The single new override is `--tokenizer DIRECTORY` or
`--tokenizer REPO[@REVISION]` for Gemma. Local bytes are copied into the build;
HF revisions are frozen. Changing a recorded selection on resume is refused.
Both real default HF sources were downloaded/resolved and their reconstructed
identities verified in this session. The BPE default remains only while the
historical proof pipeline needs it.

Final comparisons now compare complete NPY file bytes, including headers,
and produce an expected-output SHA256 manifest. Successful stages copy these
small manifests into the portable bundle, refusing to replace different
baselines. Without original arrays, the same hashes can yield `matched`.
DFM8 refuses to claim verification when neither a reference nor a frozen
baseline exists. Intermediate `self-contained` receipts are construction
receipts only. A matched baseline is not yet available for DFM8: this run
must still complete its full comparison. DFM1's earlier receipt predates the
stronger complete-file-byte comparison and is retained as such.

Validation: 18 focused CPU tests passed, including frozen-manifest matching
without references, corruption rejection, HF/local selection and tokenizer
identity rejection. The build was restarted detached after these checks;
completed generation stages are reused and interrupted DFM2 comparison repeats.

## Packaging assessment for a future direct build (2026-11-11)

Read-only inspection of the current HRM-Text recipes and completed outputs:

- DFM1–7 sampled trees total approximately 6.27 TB of logical NPY file sizes;
  DFM8 is approximately 606.61 GB, including its 557.71 GB token backing.
  These are logical file sizes, not an estimate of additional physical disk
  consumption or a measured future speedup. Eliminating intermediate sampling
  and repeated scans is the largest structural saving. DFM6 retokenizes source
  text; it does not consume BPE token arrays as input text.
- DFM2/3/4 historical derivative packages already exist in pinned configuration:
  `schneiderkamplab/dfm2-dynaword-historical`,
  `schneiderkamplab/dfm3-common-pile-historical`, and
  `schneiderkamplab/dfm4-historical-additions`. Reuse them rather than republish.
- The DFM6 frozen inventory has 6,451 HF tasks and 4,072 converted-source
  tasks. Excluding agreement datasets and already-packaged DFM4 summaries
  leaves 28 public converted files, about 12.03 GB uncompressed on disk.
  These are candidates for a versioned normalized-source package, preserving
  task names, rows, ordering, nested-field order, content hashes, source pins
  and converter revisions. The largest is the 5.62 GB converted OPUS file;
  its upstream `opus-da-en-permissive` JSONL.gz is already published, so a
  second package is justified only if conversion is a measured bottleneck.
  DFM10 repaired OPUS is a different historical version, not a substitute.
- DFM7 special-source output is about 4.70 GB across 114 files, including
  98 Apertus shards and converted sources. DFM8 special-source output is
  about 1.44 GB across nine files. Publishing these deterministic derivatives
  could avoid repeated conversion/sharding and remove bulky vendored inputs.
  A live HF author/search listing found no `schneiderkamplab/dfm7*` repositories;
  that limited search is not proof that equivalent packages do not exist
  under other names. DFM8 synthetics/repaired OpenHermes are already published.
- Optional sharded Gemma token caches would save tokenization itself, but are
  larger and bind caches to the exact adapter/template/tokenizer. They are a
  separate acceleration tier, not required to prove independent reconstruction.

No uploads were performed. Prioritize final-output proof, then direct-build
elimination of redundant work, then publication of measured expensive text
conversions with exact frozen manifests. DBC/Lex.dk stay outside public packages.

### Publication decision rule (2026-11-11)

The user authorizes additional HF derivative publication when measured
conversion cost is significant; cheap mechanical conversions should remain
in the recipe. Measure conversion separately from comparison, transfer and
tokenization, and preserve exact source ordering/content. This does not
authorize publishing agreement-only sources or replacing existing packages.

A fresh-output benchmark was launched under
`builds/mtcv1-conversion-cost-20261111`: 28 public inherited conversions,
DFM7 special conversions (excluding the tiny Kaenguruen wrapper), Apertus
sharding, and the two DFM8 converter families. Four CPU processes run at a
time, without modifying source inputs or the active rebuild. Per-job records
separate conversion wall time from SHA256 output comparison and retain
failures. These are warm-input, shared-filesystem measurements under concurrent
load, not cold-network rebuild estimates. No publication decision is inferred
from file size or resumed/skipped-stage logs. Results must be inspected before
selecting packages.

Benchmark completed: all 32 jobs produced byte-identical payloads. Conversion
wall times (excluding comparison): OPUS 150.82 s, largest Danish–English
translation 61.23 s, DFM7 special sources 51.05 s, Apertus sharding 26.38 s,
DFM8 Giannor 30.15 s, SkoleGPT 1.53 s. Other public inputs took about
0.3–12 s each. `verified-results.json` consolidates successful retries; initial
missing-dependency failures are preserved under `failures/`. No additional
publication is justified by these measured conversion costs: retain mechanical
conversion and prioritize eliminating multi-terabyte intermediate sampling.
This decision can change if a future measured conversion is substantially
more expensive. No uploads occurred.

The benchmark uncovered a real rebuild dependency gap: `datasets` was missing
from the dedicated MTC environment. Installed/pinned `datasets==4.8.5`, matching
the successful HRM rebuild, added it to the environment preflight, refreshed
the transitive lock and vendor digests. `pip check`, pinned-version preflight,
and vendor-integrity checks passed. Only the dedicated MTC environment changed;
training environments and production jobs were untouched.

## Parallel comparison and restart receipts (2026-11-11)

DFM2's current `tokens.npy` has 732.21 GB; a reference comparison reads about
1.46 TB for that file alone. The serial process used around 23% of one CPU
while blocked on shared WekaFS reads. Conversion benchmarks were seconds to
minutes, so the active bottleneck is full-output comparison I/O, with
intermediate sample writing/scanning also substantial in the lineage workflow.

A 2 GiB-per-arm sustained comparison benchmark measured 84.46 MB/s logical
compared throughput with one reader versus 107.52 MB/s with eight readers
(27% improvement). Separate offsets and shared-storage load make this indicative,
not a guaranteed end-to-end speedup. A later nominal 16-thread trial only had
eight tasks and was slower; it is not evidence for 16-way scaling. Evidence:
`builds/mtcv1-comparison-benchmark/`.

Installed bounded eight-thread comparison of independent 256 MiB ranges in
`MTCv1/scripts/mtc_compare.py`, with at most two 8 MiB buffers per active reader.
Every byte, including NPY headers, is still compared. The portable proof uses
ordered per-range SHA256 values plus file size and range size; it does not
misrepresent combined chunk digests as a whole-file SHA256. Existing whole-file
baselines retain their legacy verification path. A single journal owner records
completed ranges, prints progress every roughly 15 seconds, and reuses successful
ranges after restart only when file identities, sizes, mtimes, ctimes, comparison
mode and expected hashes still match. Partial final journal lines are discarded;
changed contexts invalidate reuse. Input mutation during a scan fails verification.

All 22 comparison/build tests passed, covering exact no-reference matching,
changed-file rejection, interrupted journal recovery and completed-range reuse.
Runtime scripts and vendor hashes were updated. The existing DFM2 comparison
was 58% complete and was deliberately not restarted: losing its completed serial
scan would outweigh the measured speedup. Its already-loaded serial code finishes
normally; subsequent queue subprocesses use the parallel implementation.

Superseded by explicit user direction (2026-11-11): the parallel-reader
implementation above was withdrawn before any production comparison used it.
Removed the range comparator and its integration/tests; restored sequential
complete-file comparison and whole-file SHA256 baselines. The current scan
was not interrupted. Benchmark evidence and historical migration receipts
remain for provenance. Focus remains exact DFM8 reproduction, followed by
eliminating unnecessary intermediate rebuild stages.

## DFM1–4 matched; DFM5 overlay correction (2026-11-12)

The Mimir joint build now has matched receipts through DFM4, including the
complete-file comparisons for DFM2–4. It stopped in DFM5 prepare because the
Sapient inventory check compared resolved source parents against an unresolved
build-tree symlink. That incorrectly selected zero reference tasks. Resolving
both sides produces exactly 4,891 reference tasks, identical to the pinned
source-policy selection (no missing or extra names).

Fixed the vendored recipe, current runtime copy, and reproducible portability
patch to resolve the reference root. No source selection or equality requirement
was relaxed. Added a symlink-overlay regression test including an unrelated
source that must remain excluded.

Validation: all 19 focused CPU tests and OKF validation passed. The detached
joint build was restarted to retry DFM5 preparation, reusing matched DFM1–4.

## DFM5 matched; DFM6 acquisition-path correction (2026-11-12)

DFM5 has completed final comparison with a matched receipt. DFM6 preparation
stopped after validating about 8,900 sources because three Nemotron Agentic
paths retained the historical `name-revision` acquisition directory, while
Mimir downloads into `name`. The acquired source repository and revision
exactly match the frozen recipe (`nvidia/Nemotron-SFT-Agentic-v2` at
`49e79a3be5ab8cf7511a12958b95cfd6408cd8db`).

Configuration rebasing now maps revision-suffixed acquisition directories to
the logical source names using the pinned DFM1 acquisition lock. Applied the
same mapping to the current runtime locks. All 10,523 DFM6 input paths now
exist; source identities/revisions remain unchanged, and preparation still
performs its normal payload checks. Added a regression test for the mapping
and preservation of repository/revision identity.

All 20 focused CPU tests and wiki validation passed. Restarted the detached
build to retry DFM6 preparation, preserving the matched DFM1–5 receipts.

## MTC v1 exact reproduction completed (2026-11-13)

All DFM1–8 stages now have matched receipts. The final Mimir DFM8 comparison
verified all 29 NPY files byte-for-byte: `tokens.npy` plus four index arrays
for each of seven epochs. Portable metadata also matched. The final corpus
validator succeeded and wrote `provenance/mtcv1-rebuild.json`.

Final totals: 139,426,979,015 backing tokens; 1,528,197,237 sampled rows across
seven epochs; maximum sequence length 4,097; recorded total_length
70,479,433,697. The frozen whole-file SHA256 baseline is
`MTCv1/config/data/expected_dfm8.json`. This is actual reference comparison
evidence, not merely successful construction. The build process has exited.
The log's DFM9 recipe-hold message is outside the MTC v1 target; the driver
completed DFM8 and final validation successfully.

This establishes the requested prerequisite for a direct MTC v1 workflow.
At that point the streamlined workflow was not implemented. Implementation
is recorded below; the initially pending equivalence check subsequently passed,
as recorded in the completion section.


## Direct MTC v1 construction (2026-11-13)

The user authorized a one-command construction with extensive CPU concurrency,
after the staged DFM8 proof. Run `python tools/build_mtc_v1_direct.py build`;
inspect `python tools/build_mtc_v1_direct.py status`. The optional arguments are
`--agreement-root` (directory containing dbc/ and lexdk/), `--tokenizer`
(local directory or HF repository with optional @revision), and `--workers`.
The default tokenizer is the pinned HF Gemma tokenizer. No BPE arrays or
intermediate DFM sampled epochs are constructed.

The frozen `MTCv1/direct-source-manifest.json` contains 10,720 retained tasks,
10,615 raw inputs and 57 conversion groups. Each task retains its historical
renderer. The excluded SWE and Danish WildChat tasks are absent. The manifest
contains pinned HF identities and payload hashes, with DBC/Lex.dk as the only
agreement inputs. Execution-local cache hints may reuse hash-verified raw HF
payloads, but no prior converted output or token array is reused.

Default concurrency is 128 tokenization processes, 32 input verification/download
threads, 16 conversion processes, 16 partition/join threads and 32 disjoint
sampling-copy threads. Large Parquet inputs use ordered row-group jobs; large
JSONL inputs use conversation-preserving shards. Each tokenizer worker disables
nested tokenizer/Arrow thread pools. Ordered assembly preserves task order and
sampling retains the historical RNG sequence. Comparisons remain serial, as
requested. Per-stage receipts support restart; software/input signatures prevent
silently resuming with a different recipe.

The isolated full build was launched detached on 2026-11-13, logging to
`logs/mtcv1-direct-build.log` and writing `builds/MTCv1-direct/status.json`.
The existing matched staged build is preserved. Final acceptance requires all
29 frozen whole-file SHA256 comparisons, portable metadata equivalence and
structural validation. Until `builds/MTCv1-direct/verified.json` exists with
matched status, this direct implementation is not independently proven exact.

Validation: 25 focused CPU tests passed (direct manifest closure, raw-cache
identity checks, partition/join byte equivalence, Apertus tools projection,
multiline JSON boundaries and existing staged-driver tests).


## Direct construction verified (2026-11-13)

Supersedes the pending-verification status above: the direct build completed
successfully. All 29 NPY files matched the frozen DFM8 whole-file SHA256 baseline;
portable metadata and structural validation also passed. Evidence is in
`builds/MTCv1-direct/verified.json` and `provenance/mtcv1-direct-rebuild.json`.
The detached process exited normally.

The run used 128 tokenization workers, 10,615 raw inputs and 10,720 retained tasks.
It reproduced 139,426,979,015 backing tokens and 1,528,197,237 sampled rows across
seven epochs. Elapsed time from recorded setup to completion was approximately
87 minutes, including final serial verification. This timing used locally cached,
hash-verified raw HF inputs; it is not a cold-download benchmark. No historical
token arrays or intermediate BPE/sample generations were needed.


## Direct MTC v1.5 construction (2026-11-13)

User authorized the same direct construction for MTC v1.5. The mapping is
DFM11, established by the user-selected MTC v1.5/DFM11 experiment record in
the historical project, and the verified DFM11 HF-only rebuild. This is the
pretraining corpus, not the separate DFM11 post-training corpus.

`python tools/build_mtc_v15_direct.py build` constructs 16,023 final tasks and
ten sampled epochs. CLI options match the v1 direct builder: `--agreement-root`,
`--tokenizer`, and `--workers` (128 by default). `status` reads the live receipt.
The Gemma tokenizer defaults to the same pinned HF revision. The recipe vendors
additional code under `MTCv1.5/code` and records original revisions and hashes;
no native imports from the historical repository are used during construction.
Development-only recipe compilation uses verified historical provenance. The
published recipe contains no absolute source or tokenizer paths; raw-cache
hints and agreement input views are execution-local.

The frozen inventory contains 12,226 raw inputs and preserves inherited task
renames, source replacements, per-era adapters/templates, DOLCI mapping insertion
order, designated SWE targets, capped contexts, native first-user preservation,
and FineInstructions source-balanced selection. DBC repaired derivatives remain
within the explicit agreement-only exception. Public converted payloads and
historical token arrays are not reused. Source preparation runs concurrently; large HF export packages are unpacked
in eight ordered shard groups each, with ordered joins. The expensive SWE
conversion additionally uses 16 ordered source workers.
Tokenization uses 128 processes and final joins use 16 threads. Sampling runs
once, with ten epochs and the frozen DFM11 prefix policy. Comparisons stay serial.

A detached launch is queued behind the serial freeze of all 41 DFM11 reference
NPY hashes. The verified historical reference has exact integer array values,
shapes and dtypes; a fresh check also found all 41 NPY headers and sizes identical
to production DFM11. Baseline log: `logs/mtcv15-baseline.log`; build log:
`logs/mtcv15-direct-build.log`; status: `builds/MTCv1.5-direct/status.json`.
Successful completion must write `builds/MTCv1.5-direct/verified.json` after all
41 whole-file hashes, portable metadata and structural checks pass. This direct
v1.5 construction is not yet qualified.

Validation: 29 focused CPU tests passed across v1/v1.5/staged drivers, including
new checks for final inventory, context policies, target-message selection,
DOLCI key-order restoration and whole-versus-sharded native-renderer byte equality.
The five v1.5 tests passed again after source-receipt and parallel unpack changes;
the added test verifies exact cross-shard source order. Source worker pools use
spawn to avoid forking after library thread pools have initialized.


MTC v1.5 launch update (2026-11-13): all 41 baseline hashes are now frozen.
The queued full build started successfully and is hash-verifying the 12,226
inputs. The previously described reference-freeze wait has ended. Final direct
construction and equivalence verification remain pending.


Before tokenization, removed inherited DFM8 target fields from the new manifest
and explicitly bound its expected-output and prefix hashes to DFM11. Preserved
`v15-run-before-manifest-cleanup.json` and resumed verified acquisitions and
conversion receipts under the corrected manifest; no tokenization plan existed.
All 12,226 inputs passed verification. The five v1.5 tests pass, including
explicit assertions that the baseline and sampling-policy hashes target DFM11.

All 57 inherited conversions completed; the DFM9–11 additions are now converting
concurrently. An additional real-data smoke check converted the first ten raw
SWE conversations and matched the verified historical conversion prefix exactly
(408 retained turns, 7,182,725 bytes). Evidence:
`builds/MTCv1.5-direct/smoke/verified.json`. This checks the HF tokenizer-backed
conversion adapter, but does not replace the pending full output comparison.


### MTC v1.5 empty-task recovery (2026-11-13)

The direct run completed additions conversion but stopped during partitioning:
11 explicitly empty `code_meta_reasoning_repaired` tasks had zero-byte files
with Parquet suffixes. Fixed materialization to write valid zero-row Parquet
tables with the historical condition/instruction/response schema. Repaired
only those 11 outputs and receipts; preserved all other acquisitions and
conversions. Archived the previous software receipt as
`v15-run-before-empty-parquet-fix.json` before resuming, with no tokenization
plan yet created. Six v1.5 CPU tests pass, including the empty-Parquet case.
The detached full build was resumed; final 41-file verification remains pending.


Empty-task provenance: the historical per-shard repair receipts explain all 11
empty Code Meta Reasoning shards. Shards 8–11 rejected 101,279 rows as
`nested_meta_task` and one as `missing_image`; shards 21–27 rejected 177,240
rows from the explicitly excluded `code_quality_evaluation_high.txt` and
`code_quality_evaluation_low.txt` families (`unsafe_family` is the original
filter label). All 278,520 input rows were excluded before tokenization.
These zero-row task identities preserve the historical DFM11 inventory and
contribute no tokens or training examples; they are not missing downloads.
Evidence: the original `code_meta_reasoning_repaired/*.repair_meta.json`
receipts and `repair_code_meta_reasoning.py` deterministic filter.


### MTC v1.5 retained DFM9 conversions (2026-11-13)

The next partition attempt exposed missing retained DFM9 conversions. The direct
builder incorrectly skipped Croco-Munin and GSM Symbolic as superseded, and
converted only windowed SWE without its agentless branch. Fixed both omissions.
Croco-Munin now contains 49,988 rows and Danish GSM Symbolic 2,100 rows, rebuilt
from verified pinned inputs. Agentless conversion is running; a detached
`resume-after-agentless.sh` waits for that process, requires its completion
receipt, checks every final task source path, then resumes the full builder.
No tokenization plan exists yet. Prior software receipt was archived as
`v15-run-before-extension-fix.json`. Eight v1.5 tests pass, including the
extension and agentless conversion regressions. Final exact proof is pending.


## Direct MTC v1.5 exact reproduction completed (2026-11-14)

Supersedes the pending and blocked statuses above: the direct MTC v1.5
construction completed successfully at 2026-11-14T04:22:17.953928+01:00. All 41 NPY
files matched the frozen DFM11 whole-file SHA256 baseline: tokens.npy and
four index arrays for each of ten sampled epochs. Portable metadata and final
structural validation also passed. Evidence is recorded in
`builds/MTCv1.5-direct/verified.json` and
`provenance/mtcv15-direct-rebuild.json`. The build process has exited.

The result contains 16,023 tasks. Verified corpus totals: {'epochs': 10, 'max_seq_len': 4097, 'rows': 2355207110, 'tokens': 223595843215, 'total_length': 103214604702}.
No historical token arrays were used as construction inputs. The earlier
empty-task and omitted-extension failures remain documented above. The final
tokenization tail was dominated by a few native Nemotron Terminal shards;
128 workers did not keep all CPUs occupied through that tail.


## Direct MTC v1.8 construction (2026-11-14)

The user requested the same direct rebuild for MTC v1.8. Release records identify
Mimir v1.8 as the original XL EMA step 3,800,000 from the DFM15 training run;
MTC v1.8 therefore targets DFM15's native-reasoning-v2 pretraining corpus.
The historical HF-only DFM15 rebuild has a matched 13-array receipt. Its NPY
headers and sizes also match production DFM15. Serial whole-file baseline
hash freezing runs independently in `logs/mtcv18-baseline.log`.

The new command is `python tools/build_mtc_v18_direct.py build`, with optional
`--workers` (128), `--tokenizer` (HF repository or local directory), and
`--agreement-root`. `status` reports the current stage. The workflow reuses the
newly verified Mimir MTC v1.5 corpus and task arrays as a local dependency cache;
it invokes the v1.5 builder if needed. This is reuse of independently rebuilt,
verified Mimir data, not a dependency on historical HRM-Text token arrays.
The inherited source policy remains pinned HF plus DBC/Lex.dk agreements.

The additional source manifest freezes 15,389 HF files, 22,622 tasks across
DFM12–14 and 83 DFM15 reasoning-repair targets. Runtime code is vendored by hash,
with source-function extraction provenance. It contains no sibling imports.
Absolute raw-cache hints are execution-local and optional. Acquisition uses
32 threads; materialization/partitioning uses 32 processes; tokenization and
native repairs use 128 processes with 2,000-source-row jobs. Completion updates
are emitted per job during the last 128 jobs to avoid stale tail status.

Additions preserve original DaLA pair order and train-only/publication-pool
filters, per-component context caps, whole-row overlength removal, repeats,
source ordering and historical templates. Each additions layer samples three
epochs. The three historical combine shuffles are then composed into row-index
mappings, avoiding separate full DFM12/13/14 combined corpora. Native repair
operates on small ordered row ranges; final assembly redirects repaired rows,
removes quarantined rows, preserves the inherited shuffled order and copies the
final backing once. Epoch assembly is parallel across the three epochs; final
whole-file comparisons remain serial.

Machine-specific tokenizer locations are omitted from portable metadata.
Native template and reasoning-receipt locations use canonical repository-relative
artifact names; the substantive reasoning policy is preserved. Exact acceptance
requires all 13 final NPY hashes, portable metadata and structural validation.
No qualification is claimed until `builds/MTCv1.8-direct/verified.json` is matched.

Four focused CPU tests passed: fused epoch assembly matches the frozen sequential
merge implementation byte-for-byte; native redirect/quarantine preserves order;
gzip partitioning preserves Unicode, order and bounded job size; and the frozen
inventory is portable and complete. The detached full build has started,
recognized the verified v1.5 cache and begun hash-verifying the 15,389 inputs.
Log: `logs/mtcv18-direct-build.log`; status:
`builds/MTCv1.8-direct/status.json`. Existing v1 and v1.5 builds are preserved.

MTC v1.8 launch verification: all 15,389 additional HF input files passed their
frozen size/SHA256 checks. The build advanced to parallel source materialization.
The independent baseline freeze has completed the 12 epoch-index files and is
reading tokens.npy serially.


### MTC v1.8 materializer interface recovery (2026-11-14)

The initial materialization attempt stopped with `KeyError: hf_repo_id`: the
portable manifest stores `repo_id`, while the extracted DFM13/14 helper expects
`hf_repo_id`. The wrapper now explicitly supplies that alias without changing
the pinned repository or revision. Added a regression test exercising both
materializers with the portable schema; all five v1.8 tests pass. Archived
`run-before-materializer-repo-key-fix.json` and resumed the detached build with
verified inputs and completed materializations preserved. No tokenization plan
had been created. All 13 baseline hashes have finished freezing; final output
verification remains pending.

### MTC v1.8 final backing format recovery (2026-11-14)

Construction, native repairs and fused epoch assembly completed. All 12 sampled
index arrays matched the frozen DFM15 whole-file hashes. Final qualification
stopped at `tokens.npy`: the direct assembler wrote a `<u4` header, whereas the
reference uses `<i4` (same 263,803,473,872-element shape and four-byte width).
The assembler now emits signed int32; a byte-level regression test brings the
focused suite to six passing tests. Preserved the original header and run
signature in the build's recovery artifacts, then corrected only the dtype
header of the assembled backing. A detached serial SHA256 check is running;
`signed-backing-progress.json` and `signed-backing-result.json` record progress
and the result. Payload identity is not yet established, and no final verified
receipt has been issued. Software signature migration and final metadata/corpus
validation remain necessary before qualification or normal build resumption.

### Three direct recipes verified and prepared for Git (2026-11-14)

Superseding the pending v1.8 qualification above: the corrected complete backing
SHA256 is `b98883d307362c9a05e24fe31646052caaf937448ab85b7a45faaf03768fee63`,
exactly matching the frozen 1,055,213,895,616-byte DFM15 file. All 12 index arrays
were rechecked serially. Portable metadata and structural validation passed:
three epochs, 1,220,375,153 rows, 263,803,473,872 backing tokens, mean epoch
length 134,359,356,757 and maximum sequence length 4097. The validator now
explicitly accepts the frozen native reasoning policy and both signed/unsigned
64-bit indices. The original execution signature and header-recovery explanation
remain in the portable receipt. `builds/MTCv1.8-direct/verified.json` and
`provenance/mtcv18-direct-rebuild.json` report matched, 13 files.

All three direct outputs are now verified: MTC v1/DFM8 (29 files), v1.5/DFM11
(41 files), v1.8/DFM15 (13 files). Commit slices cover the shared v1 tooling and
recipe, v1.5 additions, v1.8 additions, then the combined knowledge record.
Only recipe/code bundles, pins, expected hashes, tests and portable provenance
belong in Git. Build directories, logs and the 5.8 GB historical converted cache
are ignored. Direct materialization now verifies and copies code without requiring
that cache; conversion already regenerates those sources from pinned HF inputs.
Historical staged materialization retains its explicit cache requirement. Its
cache-dependent tests skip on a clean checkout; the direct materialization test
runs without it. Earlier verified receipts retain their original software hashes;
the setup-only cache-dependency change does not rewrite those proofs.

The complete local MTC test set passed 44 tests. Completed v1.5/v1.8 builds now
validate their frozen recipe/baseline receipt before returning, without rerunning
setup after packaging-only software changes. Real completed-build invocations
confirmed both return successfully. Git's whitespace check reports only inherited
whitespace in frozen `MTCv1.5/code/materialize10.py` and the v1.5/v1.8 samplers;
those bytes remain unchanged to preserve the frozen code digests. Newly authored
code passes whitespace checks. Repository identity was unset, so commits use
explicit `Codex <codex@openai.com>` attribution without changing Git configuration.

A clean export of the three committed recipe slices passed 40 tests with four
historical-cache tests explicitly skipped. This export contains no untracked
converted data or build receipts; the direct materialization test passed there.
The shared v1, v1.5 and v1.8 slices are `8a9e030`, `e0f08d4` and `2891923`.
Unrelated training/evaluation edits and their wiki entries remain outside these
commits. No push or publication was performed.

### Local cache independence correction (2026-11-14)

The portable recipe proofs above did not establish local storage independence.
The actual direct runs reused pinned, hash-verified HF payloads through symlinks
into existing caches, including the HRM-Text independent rebuild directory.
This supersedes any interpretation that those local build trees were already
independent. The clean-export tests were CPU tests, not a complete network-only
rebuild. Final token/epoch byte-identity proofs remain valid.

Acquisition now copies or reflinks non-agreement inputs into a Mimir-owned
content-addressed cache, verifies complete size/SHA256, and publishes atomically.
Hard links are deliberately not used. Old external acquisition receipts no
longer bypass this ownership check. DBC/Lex.dk remain explicitly external.
The three recipes contain 38,158 HF input references to 27,551 unique payloads:
542,319,257,731 bytes total. The running migration validates each copied payload
and rewires active-build aliases only after the copies are complete. Historical
receipts and prior cache-hint locations are retained as migration evidence.
Cleanup of independent HRM-Text rebuild data is held until dependency inspection
has completed; no old rebuild data has been deleted.

Migration completion: all 27,551 unique HF payloads passed full size/SHA256
checks in Mimir-owned storage. All 38,158 input references now resolve there.
A complete audit of 119,296 links across the three active build trees found
193 external links, all DBC/Lex.dk agreement inputs, zero other external links
and zero scan errors. See `provenance/mtc-cache-independence.json`. Forty-seven
focused CPU tests passed, including donor removal/mutation and owned-cache
corruption. No final token or index arrays changed.

The first alias migration skipped a pinned HF repository's `__pycache__`
entry. The closure assertion caught this; the corrected scan includes that
directory. This is one unused 12,787-byte Python bytecode payload in the GSM
Symbolic snapshot. Its converter reads only Parquet. It remains in the frozen
source inventory for this migration; future inventory minimization is separate
from preserving the existing exact proof.

Disk inventory before retirement (allocated bytes, without reflink sharing
deduplication): HRM-Text independent rebuilds 19.395 TiB; Mimir staged MTC v1
9.476 TiB; current direct v1 1.395 TiB, v1.5 2.622 TiB, v1.8 2.263 TiB; shared
owned HF cache 0.493 TiB. HRM-Text outside the independent rebuild area: downloads
0.951 TiB, converted/cleaned/filtered sources 4.233 TiB, tokenized directories
8.224 TiB, sampled directories 24.292 TiB, other source/generation work 9.149
TiB. The full snapshot is `builds/cache-independence/disk-inventory.json`. It
excludes symlink targets and found no read errors; hardlinked file entries and
reflink sharing mean these totals are not an exact reclaimable-space estimate.

The user explicitly requested deletion of both large redundant areas. Verification
records and run metadata are being archived outside those targets before removal.
The additional 28 old conversion-benchmark links into HRM-Text rebuild downloads
were independently hashed and repointed to matching payloads in the owned cache.

Retirement completed: both `/work/dfm/HRM-Text/data/rebuild_hf_dfm` and
`builds/MTCv1` are absent. Their 111,961 and 58,146 metadata records respectively
were archived and independently read-back checked; all 15 matched independent
DFM receipts were explicitly checked before deletion. The two archives occupy
268,715,780 bytes under `builds/retired-rebuild-evidence/20261114/`. See
`provenance/mtc-rebuild-cleanup.json` for archive hashes and the deletion record.

Post-deletion checks passed for all 83 final NPY files (presence and pinned
sizes), all 27,551 owned HF payloads and all 38,158 input views. Original
whole-file final-array hash proofs remain retained; unchanged final arrays were
not rehashed. The filesystem observed 31,690,959,237,120 additional free bytes
(28.82 TiB), which is not exact per-directory attribution on a shared filesystem.
The current direct builds and owned cache remain available. Fresh input views
now preferentially reuse the owned cache without requiring the old donor or HF
access; the focused cache tests passed after that refinement.

Mimir OKF validation passes. HRM-Text's before/after validator output is identical:
one pre-existing oversized scheduler-page error and 14 existing broken-link
warnings, with no new validation findings from this cleanup.

## DFM15-decontaminated (2026-12-15)

Scope clarification for the November receipt. The verified direct MTC v1.8
target ends with native repairs at 263,803,473,872 tokens. The training sample
used for the audit also includes four HF additions and two conditioning passes
that append 331,478,973 tokens before filtering. The earlier 13-array proof
remains valid for its native target.

Run `python tools/build_mtc_v18_decontaminated.py inventory` for the file-level
HF inventory or use `build` for the [reconstruction](../../MTCv1.8/README.md#dfm15-decontaminated).
The direct v1.5 manifest covers inherited acquisition. Its 12,179 HF inputs,
15,389 later HF inputs and 34 training addition files cover 1,423 repositories
at 1,424 pins. All 27,602 inventory entries matched the manifests and addition
recipe. Live HF access rights were not tested.

The clean runtime initialized without agreement sources. The frozen sampler
matched eligible counts and backing lengths for all 47 excluded shards using
empty placeholders. A CPU replay from the existing direct native sample and
cached HF additions reproduced every appended token and all 16 epoch arrays,
including sidecars. Mimir validation with the reconstructed indices and the
qualified backing passed for 1,215,972,915 draws. No full fresh upstream
retokenization or second TB-scale corpus was needed for these checks.

All 15,744 retained-token block digests matched the audit proof in a streaming
comparison over the direct backing and regenerated extension. The 22 focused
CPU tests for direct v1.5, v1.8, decontamination and owned inputs passed.

## MTC v1.9 / DFM16 and DFM16-European (2026-12-21)

MTC v1.9 supersedes the earlier v1.8 label for DFM16. MTC v1.8 supplies DFM15.

The from-scratch request supersedes the European-only restriction and
prepared-parent requirement. Follow the [CPU rebuild](../../MTCv1.9/README.md)
from DFM15-decontaminated through one DFM16 parent to Europe. Eight new
public HF releases include audit selections and edits. Both targets keep
5× exposure for the first 5,000 Danish and 5,000 English stories per epoch.
All three epoch index replays matched for each target. The parent used
verified DFM15 inputs and public edits and stories. Europe used the split
parent. Unused duplicates are zero-filled with separate block hashes.
Cold full retokenization and the complete flat copy remain untested.

The 2026-12-21 CPU renderer supersedes the bundled length table. A cold
DFM16 index check renders additions once. Git stores only the length checksum.
