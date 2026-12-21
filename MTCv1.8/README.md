# MTC v1.8 / DFM15

```sh
python tools/build_mtc_v18_direct.py build --agreement-root /path/to/agreements --workers 128
```

Run from the repository root. See [shared requirements](../MTCv1/README.md).
The recipe uses the exactly verified MTC v1.5 build as its base cache, building
it first when needed. Pinned DFM12–14 additions, native reasoning repairs and
composed epoch shuffles construct DFM15 without full intermediate corpora.
Completion requires all 13 frozen NPY hashes, portable metadata and structural
validation. Tokens use the historical signed int32 NPY format; sampled indices
retain their historical 64-bit integer format. The portable proof is
`provenance/mtcv18-direct-rebuild.json`.

## DFM15-decontaminated

Run these commands from the Mimir repository root with the MTC dependencies.

```sh
python tools/build_mtc_v18_decontaminated.py inventory --output /tmp/dfm15-decontaminated.md
python tools/build_mtc_v18_decontaminated.py build --workers 32
```

The default build uses pinned HF data and the bundled replay files. Access to
individual datasets and the Gemma tokenizer may require authentication.
Set `--tokenizer` to a compatible tokenizer directory if needed. The default
workspace is `builds/MTCv1.8-decontaminated`. Allocate several TB for conversion,
tokenization, the intermediate samples and the final 1.09 TB corpus. Use
`--work` to select an isolated workspace. Only its final `sampled/` directory
is intended for training.

For a faster rebuild from the existing direct MTC v1.8 cache, append
`--native builds/MTCv1.8-direct/sampled`. This path defaults to the resolved
tokenizer in the direct v1.5 cache. A tokenizer override here must point to a
directory with the resolved MTC tokenizer. An optional `--additions DIR` uses
local files under `DIR/<addition name>/<HF path>` for the four final additions.
All 34 files are checked against the recipe.

The earlier direct target ends after native reasoning repair. The training
mixture includes four further datasets and two numeric-answer conditioning
passes. The files under `decontaminated/` freeze the following information.

* The 47 excluded Lex.dk and DBC shards contribute only their backing lengths
  and eligible row counts. Sparse zero arrays preserve the original sampler's
  offsets and permutation sizes. No agreement data is acquired on the default
  path. The intermediate `base/` and `native/` trees contain placeholders.
* The four HF additions are interleaved with seed 15000 plus the epoch number.
  The two conditioning maps select exact source rows. The first 1,250 edits
  replay token suffix replacements. The next 521,883 rows are decoded, rewritten
  and encoded with the frozen tokenizer.
* The 86,965 half-open removal intervals encode the combined-20 audit including
  agreement exclusions. The script replays that decision without rerunning the
  benchmark audit. It keeps draw order and multiplicity, projects both offsets
  and reconstructs the category and addition sidecars.
* SHA-256 checks cover retained bytes per original token block and all 16 epoch
  arrays. A mismatch prevents promotion from `sampled.partial/` to `sampled/`.
  The output uses portable Mimir metadata. Audit logs and decoded examples
  from the original build are outside the reconstruction target.

For an existing build, verify the 16 index arrays with the first command.
The second command also streams all retained token blocks without writing
another copy. Both accept `--sampled PATH` to check a different directory.

```sh
python tools/build_mtc_v18_decontaminated.py check-indices
python tools/build_mtc_v18_decontaminated.py verify --workers 16
```

## DFM15-daen

This is the historical Danish/English sample. It uses the original direct
MTC v1.8 sources **including agreement data**. Supply the same Lex.dk and
DBC inputs as for the direct build and keep the result under their access
conditions. The decontaminated cache omits required rows.

```sh
python tools/build_mtc_v18_daen.py inventory
python tools/build_mtc_v18_daen.py build --agreement-root /path/to/agreements --workers 32
```

The builder invokes the direct MTC v1.8 chain as needed, reconstructs the
training additions and both conditioning passes, then applies the frozen
row decisions to the original source shards. It reconstructs the exact
65,536-entry vocabulary from the resolved Gemma tokenizer and retained
token IDs. Prompts and responses are decoded and re-encoded separately.
All five NPY files per source must match their historical hashes. The
sampler uses seed 0, the original caps, repeated draws, context limit of
4,097 and permutation cursors carried across epochs.

The default workspace is `builds/MTCv1.8-daen`. Allow several TB for the
direct caches and about 1.3 TB more for the source pool and final sample.
Only `sampled/` is the final dataset. Re-running after interruption reuses
verified source shards. Use `--work DIR` to override the variant workspace.
The direct MTC caches stay in their standard locations.

With an existing DA/EN source pool, pass `--pool /path/to/tokenized`.
For a full build this also needs the resolved MTC tokenizer directory
via `--tokenizer` if the direct cache is absent. To replay all three epochs
and check their 12 array hashes using only the source lengths, run

```sh
python tools/build_mtc_v18_daen.py check-indices --pool /path/to/tokenized
```

| MTC v1.8 variant | Draws over three epochs | Sampled tokens |
| --- | ---: | ---: |
| DFM15-daen | 687,841,716 | 298,658,095,777 |
| DFM15-decontaminated | 1,215,972,915 | 401,403,771,435 |
