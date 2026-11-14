# MTC v1.5 / DFM11

```sh
python tools/build_mtc_v15_direct.py build --agreement-root /path/to/agreements --workers 128
```

Run from the repository root. See [shared requirements](../MTCv1/README.md).
This recipe adds the pinned DFM9–11 sources and constructs the final backing
and ten sampled epochs directly. The agreement inputs include the repaired DBC
files identified in the manifest. Completion requires all 41 frozen NPY hashes,
portable metadata and structural validation. The portable proof is
`provenance/mtcv15-direct-rebuild.json`.
