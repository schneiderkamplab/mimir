# MTC v1.9 / DFM16 and DFM16-European

Run from the Mimir root with the [MTC environment](../MTCv1/README.md)
and [additional CPU dependencies](dfm16/requirements.txt). Keep Conda available
for the inherited build and configure HF access for the Gemma tokenizer and
any restricted upstream datasets. Allow several TB of scratch space for
the inherited build, downloads, conversion and about 1.3 TB per output.

```sh
python tools/build_mtc_v19_dfm16.py build --workers 16
python tools/build_mtc_v19_dfm16_european.py build --workers 16
```

Either command starts from a clean checkout. The European command builds
the same DFM16 parent when absent. Outputs go to `builds/DFM16/sampled`
and `builds/DFM16-european/sampled`. Use `--work DIR` to change the current
target's workspace. Pass `--dfm15 DIR/sampled` to reuse a verified
DFM15-decontaminated build or `--dfm16 DIR/sampled` to select an existing
parent for Europe. Replace `build` with `inventory` for offline counts or
`check-indices` to verify sampling without writing the current target's
final token array. This still requires or builds the parent. DFM16 obtains
prompt and response lengths during CPU rendering. A cold index check must
render the additions once. Repeated runs reuse the local shard files in
`sources/` under the workspace and verify the combined length checksum.

DFM16 starts with the [agreement-free MTC v1.8 / DFM15 chain](../MTCv1.8/README.md#dfm15-decontaminated). The
[source manifest](dfm16/sources.json.gz) pins the public additions and
their rendering order. The [recipe](dfm16/recipe.json) pins reviewed edits,
the complete synthetic curriculum, Silo and Dolci selections, and the
first 5,000 Danish and 5,000 English SimpleStories dialogues. CPU adapters
recover selected messages from upstream files. No generation, model review
or GPU processing is needed. The builder checks rendered shards, token
blocks, the repair suffix and epoch arrays before promoting the output.

| Target | Sampled tokens across three epochs | SimpleStories exposures per epoch |
| --- | ---: | ---: |
| DFM16 | 452,325,799,277 | 5× |
| DFM16-European | 402,708,140,210 | 5× |

The [European masks](dfm16-european/recipe.json) exclude non-European
draws and retain a seeded 10% of the designated transformed sources.
They preserve parent order and story multiplicity. Both flat token arrays
keep historical coordinates. The rebuild zero-fills 47,861 unused duplicate
spans missing from the public releases. No sampled instruction, response
or repair uses those spans. The backing differs from the original split
cache and has separate block hashes. European filtering operates on draws,
so the backing can still contain excluded content. Keep assembled outputs
local under the upstream access conditions.
