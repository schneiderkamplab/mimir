"""Rebuild DFM16 from the agreement-free lineage, reviewed additions and pinned stories."""

import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import zstandard as zstd

if __package__:
    from . import build_mtc_v19_dfm16_european as eu
    from . import mtc_dfm16_lineage as lineage
    from . import mtc_dfm16_sources as source
else:
    import build_mtc_v19_dfm16_european as eu
    import mtc_dfm16_lineage as lineage
    import mtc_dfm16_sources as source
R = eu.ROOT / "MTCv1.9/dfm16"
D15 = eu.ROOT / "MTCv1.8/decontaminated"
read, verify = eu.read, eu.verify


def stories(folder, spec, offset):
    for k in ("selection.jsonl", "render.json", "tokens.npy"):
        p = folder / "metadata" / k
        if not p.exists():
            url = f"https://huggingface.co/datasets/{spec['repo_id']}/resolve/{spec['revision']}/metadata/{k}"
            p.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(url, timeout=120) as f:
                data = f.read()
            if hashlib.sha256(data).hexdigest() != spec["files"]["metadata/" + k]:
                raise ValueError(k)
            p.write_bytes(data)
        verify(p, spec["files"]["metadata/" + k])
    with (folder / "metadata/selection.jsonl").open() as f:
        sel = {r["id"]: r for r in map(json.loads, f)}
    if Counter(r["language"] for r in sel.values()) != {"da": 5000, "en": 5000}:
        raise ValueError("Dialogue counts")
    draws = []
    seen = Counter()
    for i, _, a, b, c in read(folder / "metadata/render.json")["targets"]:
        seen[i] += 1
        draws.extend(
            [[offset + a, b, offset + a + b, c, 2]] * (5 - int(sel[i]["existing"]))
        )
    if len(draws) != 99458 or seen != {i: r["targets"] for i, r in sel.items()}:
        raise ValueError("Story targets")
    return np.array(draws), np.load(folder / "metadata/tokens.npy", "r")


def edits(cache, pins):
    cache.mkdir(parents=True, exist_ok=True)

    def acquire(k):
        q = cache / Path(k).name
        if not q.exists():
            partial = q.with_name(q.name + ".partial")
            shutil.copyfile(source.listed(pins, k), partial)
            partial.replace(q)
        verify(q, pins["files"][k])

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(acquire, [k for k in pins["files"] if k.startswith("edits/")]))


def collect_lengths(parts, results):
    """Check all prompt and response boundaries, including unsampled rows."""
    data = np.empty((sum(p["rows"] for p in parts), 2), dtype="<u4")
    offset = 0
    for j, (part, raw) in enumerate(zip(parts, results, strict=True)):
        stop = offset + part["rows"]
        data[offset:stop] = np.frombuffer(raw, dtype="<u4").reshape(part["rows"], 2)
        offset = stop
        if j % 100 == 0:
            print("Rendered", j, flush=True)
    if (
        hashlib.sha256(data).hexdigest()
        != "d0b5245308eb98d542b1b6845bb373820355f7dd885e171cc0965d1c89154fe9"
    ):
        raise ValueError("Unexpected DFM16 prompt or response lengths")
    return data


def additions(m, lens):
    limits = np.load(R / "removal-intervals.npy").astype("i8")
    right = limits[:, 1]
    prefix = np.r_[0, (right - limits[:, 0]).cumsum()]
    chunks = []
    i = 0
    for p in m["parts"]:
        b, d = lens[i : i + p["rows"]].astype("i8").T
        i += p["rows"]
        a = np.r_[0, (b + d).cumsum()[:-1]]
        if "gaps" in p:
            js, x = np.array(p["gaps"], dtype="i8").reshape(-1, 2).T
            inc = np.zeros(len(a), dtype="i8")
            inc[js] = np.diff(x - a[js], prepend=0)
            a += inc.cumsum()
        if a[-1] + b[-1] + d[-1] != p.get("retained_end", p["end"] - p["start"]):
            raise ValueError(p["source"])
        a += p["start"]
        group = np.column_stack([a, b, a + b, d, np.full(len(a), p["category"])])
        chunks.append(np.tile(group[(b + d <= 4097) & (d > 0)], (p["repeat"], 1)))
    v = np.concatenate(chunks)
    if i != len(lens) or len(v) != sum(m["stages"]):
        raise ValueError("Addition count")
    for j in (0, 2):
        v[:, j] -= prefix[right.searchsorted(v[:, j], "right")]
    z = np.load(R / "edits.npz")
    v[z["position"]] = z["values"]
    return v


def epoch(e, base, cache, out, m, recipe, draws, extra, aux):
    folder = f"epoch_{e}"
    dst = out / folder
    dst.mkdir()
    for k in ("inventory.csv", "review.json"):
        (dst / k).write_bytes(gzip.decompress((R / f"{e}-{k}.gz").read_bytes()))
    info = read(dst / "review.json")
    size = info["rows"]
    mask = np.load(cache / f"filter-{e}.npz")
    patch = np.load(cache / f"patch-{e}.npz")
    keep = np.unpackbits(mask["raw"], count=int(mask["raw_rows"])).astype(bool)
    added = np.unpackbits(mask["added"], count=len(extra)).astype(bool)
    selected = np.unpackbits(
        mask["inherited"], count=len(np.load(base / folder / "inst_start.npy", "r"))
    ).astype(bool)
    plan = lineage.order(e, keep, added, m["stages"])
    special = mask["special"]
    if (
        len(plan) + len(special) + len(draws) != size
        or (plan == 1).sum() != selected.sum()
    ):
        raise ValueError("Sampling plan")
    indices = np.flatnonzero(plan > 1)
    additions = extra[plan[indices] - 2]
    indices += (special - np.arange(len(special))).searchsorted(indices, "right")
    del plan
    ix, values = patch["pos"], patch["values"]
    rng = np.random.default_rng(162100 + e)
    pos = np.sort(rng.choice(size, len(draws), replace=False))
    vals = rng.permutation(draws)
    np.save(out / f"edited-{e}.npy", pos)
    fields = ["inst_start", "inst_len", "resp_start", "resp_len"] + (
        ["category_id"] if not e else []
    )
    for j, k in enumerate(fields):
        src = np.load(base / folder / (k + ".npy"), "r")
        stream = src[selected]
        if k.endswith("_start"):
            stream = lineage.project(stream, *aux)
        tmp = np.zeros(size - len(pos), src.dtype)
        slots = np.ones(len(tmp), bool)
        slots[special] = False
        slots[indices] = False
        tmp[slots] = stream
        tmp[indices] = additions[:, j]
        tmp[ix] = values[:, j]
        a = np.lib.format.open_memmap(dst / (k + ".npy"), "w+", src.dtype, (size,))
        for start in range(0, size, 4000000):
            stop = min(size, start + 4000000)
            lo, hi = pos.searchsorted([start, stop])
            free = np.ones(stop - start, bool)
            free[pos[lo:hi] - start] = False
            a[start:stop][free] = tmp[start - lo : stop - hi]
            a[pos[lo:hi]] = vals[lo:hi, j]
        a.flush()
        verify(dst / (k + ".npy"), recipe["expected"][folder + "/" + k + ".npy"])
        print("Verified", folder, k, flush=True)
    ins = patch["insertions"]
    ins[:, 0] += (pos - np.arange(len(pos))).searchsorted(ins[:, 0], "right")
    np.save(dst / "insertions.npy", ins)
    for k, h in recipe["expected"].items():
        if (
            k.startswith(folder + "/") and Path(k).stem not in fields
        ) or k == f"edited-{e}.npy":
            verify(out / k, h)
    return info


def sample(base, cache, out, m, recipe, draws, workers, lens):
    extra = additions(m, lens)
    prior = read(D15 / "recipe.json")
    cut = lineage.cuts(
        np.load(D15 / "removal-intervals.npy"),
        np.load(R / "removal-intervals.npy"),
        read(D15 / "token-blocks.json")["original_tokens"],
    )
    aux = lineage.lookup(cut, prior["stored_tokens"])
    with ThreadPoolExecutor(min(workers, 3)) as pool:
        return list(
            pool.map(
                lambda e: epoch(e, base, cache, out, m, recipe, draws, extra, aux),
                range(3),
            )
        )


def compact(src, dst, intervals):
    cursor = 0
    written = 0
    for a, b in intervals:
        n = int(a) - cursor
        if n < 0:
            raise ValueError("Overlapping cuts")
        dst[written : written + n] = src[cursor:a]
        written += n
        cursor = int(b)
    dst[written:] = src[cursor:]
    if written + len(src) - cursor != len(dst):
        raise ValueError("Compaction size")


def operations(cache, k, dtype):
    with (
        (cache / k).open("rb") as f,
        zstd.ZstdDecompressor().stream_reader(f) as stream,
    ):
        return np.frombuffer(stream.read(), dtype=dtype)


def repair(base, dest, cache):
    from numba import njit

    @njit
    def copy(a, b, starts, offsets, lens, ins):
        cur = idx = 0
        for i in range(len(starts)):
            start = starts[i]
            while cur < start:
                b[cur] = ins[idx]
                idx += 1
                cur += 1
            for j in range(lens[i]):
                b[cur] = a[offsets[i] + j]
                cur += 1
        while cur < len(b):
            b[cur] = ins[idx]
            idx += 1
            cur += 1

    starts = operations(cache, "span-starts.u4.zst", "<u4").cumsum(dtype="i8")
    offsets = operations(cache, "source-offsets.i8.zst", "<i8").cumsum()
    lengths = operations(cache, "span-lengths.u4.zst", "<u4").astype("i8")
    ins = operations(cache, "insertions.i4.zst", "<i4")
    if (
        len(starts) != len(offsets)
        or len(starts) != len(lengths)
        or offsets.min() < 0
        or (offsets + lengths).max() > len(base)
        or (starts[1:] < starts[:-1] + lengths[:-1]).any()
        or starts[-1] + lengths[-1] > len(dest)
        or len(ins) + lengths.sum() != len(dest)
    ):
        raise ValueError("Invalid edit program")
    copy(base, dest, starts, offsets, lengths, ins)


def assemble(base, out, work, cache, m, extra, workers):
    prior = np.load(base / "tokens.npy", "r")
    b15 = read(D15 / "token-blocks.json")
    if prior.dtype != np.dtype("<i4") or len(prior) != b15["retained_tokens"]:
        raise ValueError("DFM15 backing")
    parts = read(R / "tokens.parts.json")
    dst = np.lib.format.open_memmap(
        out / "tokens.npy",
        "w+",
        "<i4",
        (parts["base_length"] + parts["suffix_length"],),
    )
    proof = read(R / "compact-blocks.json")
    cuts = np.load(R / "removal-intervals.npy").astype("i8")
    exclude = lineage.cuts(
        np.load(D15 / "removal-intervals.npy"), cuts, b15["original_tokens"]
    )
    bound = eu.boundaries(
        proof["original_tokens"], proof["block_size_in_original_tokens"], cuts
    )
    prefix = len(prior) - int(np.diff(exclude).sum())
    old = eu.boundaries(
        b15["original_tokens"],
        b15["block_size_in_original_tokens"],
        np.load(D15 / "removal-intervals.npy"),
    )

    def prefix_block(i):
        a, b = old[i : i + 2]
        left, right = bound[i], min(bound[i + 1], prefix)
        select = exclude[
            exclude[:, 1].searchsorted(a, "right") : exclude[:, 0].searchsorted(b)
        ]
        compact(prior[a:b], dst[left:right], np.clip(select - a, 0, b - a))

    def addition(job):
        j, p = job
        lo, hi = p["start"], p["end"]
        a = m["parts"][j - 1]["mapped_end"] if j else prefix
        b = p["mapped_end"]
        patch = cuts[cuts[:, 1].searchsorted(lo, "right") : cuts[:, 0].searchsorted(hi)]
        src = np.memmap(work / f"{j:05d}.i32", "<i4", "r")
        compact(src, dst[a:b], np.clip(patch - lo, 0, hi - lo))

    def check(i):
        if (
            hashlib.sha256(dst[bound[i] : bound[i + 1]]).hexdigest()
            != proof["digests"][i]
        ):
            raise ValueError(f"Block {i}")

    with ThreadPoolExecutor(min(workers, 16)) as pool:
        list(pool.map(prefix_block, range(len(old) - 1)))
        list(pool.map(addition, enumerate(m["parts"])))
        list(pool.map(check, range(len(bound) - 1)))
    n = parts["base_length"]
    repair(dst[:n], dst[n : -len(extra)], cache)
    dst[-len(extra) :] = extra
    if hashlib.sha256(dst[n:]).hexdigest() != parts["suffix_sha256"]:
        raise ValueError("Repair suffix")
    dst.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inventory", "build", "check-indices"])
    parser.add_argument("--work", type=Path, default=eu.ROOT / "builds/DFM16")
    parser.add_argument(
        "--dfm15",
        type=Path,
        help="Optional verified MTC v1.8 decontaminated sampled directory",
    )
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--tokenizer", type=Path, help="Optional path to original tokenizer.json"
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Positive worker count required")
    recipe = read(R / "recipe.json")
    with gzip.open(R / "sources.json.gz") as stream:
        m = json.load(stream)
    if args.action == "inventory":
        print(
            json.dumps(
                {
                    "sources": sorted({p["source"] for p in m["parts"]}),
                    "stories": recipe["stories"]["repo_id"],
                    "epochs": [
                        json.loads(
                            gzip.decompress((R / f"{e}-review.json.gz").read_bytes())
                        )
                        for e in range(3)
                    ],
                },
                indent=2,
            )
        )
        return
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    dst = work / "sampled"
    if dst.exists():
        raise FileExistsError(dst)
    base = args.dfm15 or work / "inherited/sampled"
    if not args.dfm15 and not base.exists():
        cmd = [
            sys.executable,
            str(eu.ROOT / "tools/build_mtc_v18_decontaminated.py"),
            "build",
            "--work",
            str(base.parent),
            "--workers",
            str(args.workers),
        ]
        if args.tokenizer:
            cmd.extend(["--tokenizer", str(args.tokenizer.resolve().parent)])
        subprocess.run(cmd, cwd=eu.ROOT, check=True)
    for k, h in read(D15 / "recipe.json")["arrays"].items():
        verify(base / k, h)
    cache = work / "audit"
    edits(cache, recipe["edits"])
    parts = read(R / "tokens.parts.json")
    draws, extra = stories(
        work / "stories",
        recipe["stories"],
        parts["base_length"] + parts["suffix_length"] - 3494454,
    )
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        out = Path(tmp) / "sampled"
        out.mkdir()
        t = read(eu.ROOT / "MTCv1/direct-source-manifest.json")["tokenizer"]
        tokenizer = args.tokenizer or Path(
            source.hf_hub_download(
                t["tokenizer_repo"], "tokenizer.json", revision=t["tokenizer_revision"]
            )
        )
        verify(tokenizer, t["tokenizer_sha256"])
        inputs = work / "sources"
        inputs.mkdir(exist_ok=True)
        paths = source.prepare(inputs, m, recipe, args.workers)
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        names = {r["repo_id"]: r["name"] for r in m["decisions"]}
        with ProcessPoolExecutor(
            args.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=source.init,
            initargs=(tokenizer, inputs, paths, names),
        ) as pool:
            lens = collect_lengths(
                m["parts"], pool.map(source.render, enumerate(m["parts"]))
            )
        reports = sample(base, cache, out, m, recipe, draws, args.workers, lens)
        if args.action == "check-indices":
            return
        assemble(base, out, inputs, cache, m, extra, args.workers)
        for k in (
            "tokens.parts.json",
            "validated.json",
            "removal-intervals.npy",
            "compact-blocks.json",
            "chat_template.jinja",
        ):
            shutil.copyfile(R / k, out / k)
        shutil.copyfile(tokenizer, out / "tokenizer.json")
        meta = {
            "variant": "DFM16",
            "vocab_size": None,
            "max_seq_len": 4097,
            "total_length": round(sum(x["tokens"] for x in reports) / 3),
            "tokenizer_info": {
                "vocab_size": 262144,
                "tokenizer_path": "tokenizer.json",
                "chat_template_path": "chat_template.jinja",
                "enable_thinking": False,
                "template_mode": "jinja_chat_template",
            },
        }
        (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        out.rename(dst)
    print(dst)


if __name__ == "__main__":
    main()
