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
