# MTC v1 / DFM8

Build the final Gemma-tokenized DFM8 backing and seven sampled epochs directly:

```sh
python tools/build_mtc_v1_direct.py build --agreement-root /path/to/agreements --workers 128
```

The agreement directory must contain `dbc/` and `lexdk/` matching the pinned
manifest. Other inputs and the default tokenizer come from pinned Hugging Face
revisions. `--tokenizer` accepts a local directory or HF identifier; semantic
identity is checked. Run from the repository root. The driver prepares its
isolated CPU environment and resumes completed stages under `builds/`.

Track recipes, frozen source inventories, code bundles, expected hashes, and
portable verification receipts. Converted JSONL/Parquet data, token arrays,
execution logs and caches are deliberately excluded from Git. The direct path
regenerates special sources from pinned inputs and requires no `MTCv1/data/`
cache. The historical staged driver remains available for provenance; its
materialization tests require that optional historical converted cache.

`provenance/mtcv1-direct-rebuild.json` records the exact 29-file proof. Receipts
retain the software hashes actually used; later setup-only packaging changes do
not rewrite that history. Comparisons remain serial. No BPE arrays are built.
