"""Rebuild the historical DFM15-daen three-epoch sample from MTC v1.8."""

import argparse
import gzip
import hashlib
import io
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "MTCv1.8/daen"
FIELDS = ("inst_start", "inst_len", "resp_start", "resp_len")


def read(path):
    return json.loads(path.read_bytes())


def verify(path, h):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != h:
            raise ValueError(f"Checksum mismatch: {path}")


def sources():
    return json.loads(gzip.decompress((R / "sources.json.gz").read_bytes()))


def draw(tasks, rng, size):
    """Carry each source's permutation cursor across epochs, matching the MTC sampler."""
    rows = np.empty(size, dtype="i8")
    pos = 0
    for t in tasks:
        left = t["draws"]
        while left:
            if t["cursor"] == len(t["perm"]):
                t["perm"] = rng.permutation(t["n"])
                t["cursor"] = 0
            i = t["cursor"]
            take = min(left, len(t["perm"]) - i)
            rows[pos : pos + take] = t["offset"] + t["perm"][i : i + take]
            pos += take
            t["cursor"] += take
            left -= take
    if pos != size:
        raise ValueError("Incorrect draw count")
    return rows[rng.permutation(size)]


def sample(entries, lengths, out, workers):
    expected = read(R / "expected.json")
    policy = {x["prefix"]: x for x in yaml.safe_load((R / "prefix.yaml").read_bytes())}
    cols = np.empty((4, sum(e["rows"] for e in entries)), dtype="i8")
    tasks = []
    base = offset = 0
    for e, values in zip(entries, lengths, strict=True):
        rule = policy[e["name"]]
        a, b = values.T
        total = a + b
        if len(a) != e["rows"] or total.sum() != e["tokens"]:
            raise ValueError(e["name"])
        starts = total.cumsum() - total + base
        base += e["tokens"]
        keep = (b >= 2) & (
            (a < 4097) if rule["long_context"] == "truncate" else (total <= 4097)
        )
        n = int(keep.sum())
        cols[:, offset : offset + n] = [
            x[keep] for x in (starts, a, starts + a, np.minimum(b, 4097 - a))
        ]
        tasks.append(
            {
                "n": n,
                "offset": offset,
                "draws": min(rule.get("max_per_file", n), n) * rule["repeat"],
                "perm": [],
                "cursor": 0,
            }
        )
        offset += n
    if base != expected["backing_tokens"]:
        raise ValueError("Wrong backing length")
    rng = np.random.Generator(np.random.Philox(seed=0))
    for epoch in expected["epochs"]:
        folder = out / f"epoch_{epoch['epoch_index']}"
        folder.mkdir()
        order = draw(tasks, rng, epoch["rows"])

        def column(j, order=order, folder=folder, epoch=epoch):
            path = folder / (FIELDS[j] + ".npy")
            a = cols[j, order]
            np.save(path, a)
            verify(path, epoch["index_sha256"][FIELDS[j]])
            return int(a.sum())

        with ThreadPoolExecutor(min(workers, 4)) as pool:
            totals = list(pool.map(column, range(4)))
        if (
            totals[1] + totals[3] != epoch["stored_sampled_tokens"]
            or totals[3] != epoch["target_tokens"]
        ):
            raise ValueError("Token totals")
        print("Verified", folder.name, epoch["stored_sampled_tokens"], flush=True)
        del order


def make_tokenizer(original, dest):
    verify(
        original,
        read(ROOT / "MTCv1/direct-source-manifest.json")["tokenizer"][
            "tokenizer_semantic_sha256"
        ],
    )
    obj = read(original)
    model = obj["model"]
    reverse = {v: k for k, v in model["vocab"].items()}
    ids = {reverse[i]: j for j, i in enumerate(np.load(R / "vocab.npy"))}
    model["vocab"] = ids
    model["merges"] = [
        p for p in model["merges"] if p[0] in ids and p[1] in ids and p[0] + p[1] in ids
    ]
    for t in obj["added_tokens"]:
        t["id"] = ids[t["content"]]
    orders = {frozenset(x): x for x in read(R / "key-order.json")}

    def restore(x):
        if isinstance(x, list):
            return [restore(v) for v in x]
        if isinstance(x, dict):
            return {k: restore(x[k]) for k in orders.get(frozenset(x), x)}
        return x

    dest.write_text(json.dumps(restore(obj), ensure_ascii=False, indent=2) + "\n")
    verify(dest, read(R / "expected.json")["tokenizer_sha256"])


def selections(entries):
    raw = gzip.decompress((R / "selection.gz").read_bytes())
    masks = {}
    offset = 0
    for e in entries:
        n = (e["source_rows"] + 7) // 8
        masks[e["name"]] = raw[offset : offset + n]
        offset += n
    if offset != len(raw):
        raise ValueError("Selection byte count")
    return masks


def source_dir(e, base, native, work):
    if e["start"] >= 263803473872:
        return work / "extras" / e["name"]
    v = e["version"]
    folder = {11: base / "tokenized", 15: native / "repaired"}.get(
        v, native / f"layer{v}/sampling-tree"
    )
    return folder / e["name"]


def initialize(old, new, parent, extension):
    global OLD, NEW, PARENT, EXTRA, MAPS
    OLD = Tokenizer.from_file(str(old))
    NEW = Tokenizer.from_file(str(new))
    PARENT = np.load(parent, "r")
    EXTRA = np.memmap(extension, "<i4", "r")
    MAPS = []
    with np.load(R.parent / "decontaminated/conditioning.npz") as data:
        for i in range(2):
            a, b = data[f"old{i}"], data[f"new{i}"]
            order = np.argsort(a[:, 0])
            MAPS.append((a[order], b[order]))


def coordinates(e, path, mask):
    rows = np.flatnonzero(
        np.unpackbits(np.frombuffer(mask, dtype="u1"), count=e["source_rows"])
    )
    if len(rows) != e["rows"]:
        raise ValueError(e["name"])
    coords = np.empty((len(rows), 4), "u8")
    for j, k in enumerate(FIELDS):
        a = np.load(path / (k + ".npy"), "r")
        if len(a) != e["source_rows"]:
            raise ValueError(path)
        coords[:, j] = a[rows]
    coords[:, ::2] += e["start"]
    for a, b in MAPS:
        ix = np.minimum(a[:, 0].searchsorted(coords[:, 0]), len(a) - 1)
        hit = np.all(a[ix] == coords, axis=1)
        coords[hit] = b[ix[hit]]
    return coords


def encode(start, length):
    a, n = int(start), int(length)
    data = PARENT if a < len(PARENT) else EXTRA
    if data is EXTRA:
        a -= len(PARENT)
    text = OLD.decode(data[a : a + n].tolist(), skip_special_tokens=False)
    return NEW.encode(text, add_special_tokens=False).ids


def convert(job):
    e, path, mask, root = job
    dest = root / e["name"]
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
            stage = Path(tmp) / "pool"
            stage.mkdir()
            rows = coordinates(e, path, mask)
            indices = np.empty((4, len(rows)), "u8")
            out = np.lib.format.open_memmap(
                stage / "tokens.npy", "w+", "<u4", (e["tokens"],)
            )
            pos = 0
            for i, (a, b, c, d) in enumerate(rows):
                for j, start, n in ((0, a, b), (2, c, d)):
                    ids = encode(start, n)
                    indices[j : j + 2, i] = (pos, len(ids))
                    out[pos : pos + len(ids)] = ids
                    pos += len(ids)
            if pos != e["tokens"]:
                raise ValueError(e["name"])
            del out
            for k, v in zip(FIELDS, indices):
                np.save(stage / (k + ".npy"), v)
            check_source(stage, e)
            stage.rename(dest)
    else:
        check_source(dest, e)
    return e["name"]


def check_source(path, e):
    for k, h in e["files"].items():
        verify(path / k, h)


def extend(work, native, old, workers, local):
    import mtc_v18_extensions as ext
    from build_mtc_v18_decontaminated import checked_recipe

    recipe = checked_recipe()
    parent = np.load(native / "sampled/tokens.npy", "r")
    if parent.shape != (263803473872,) or parent.dtype != np.int32:
        raise ValueError("Wrong native parent")
    tail = work / "extension.i32"
    indices = {}
    with multiprocessing.get_context("spawn").Pool(
        min(workers, 32), ext.init, (old,)
    ) as pool:
        with tail.open("wb") as stream:
            ext.additions(
                pool, recipe, local, len(parent), stream, source_indices=indices
            )
        ext.conditioning(pool, parent, tail)
    verify(tail, "3b6b14475101b04f5fcc7bba11ceeb1c70040105ffb596a0b210512b53c37cd3")
    for name in ("gsm-symbolic-en-train", "linguistic-quality-da"):
        folder = work / "extras" / (name + "__train.jsonl")
        folder.mkdir(parents=True, exist_ok=True)
        for k, v in zip(FIELDS, indices[name].T):
            np.save(folder / (k + ".npy"), v)
    return tail


def rebuild_pool(args, entries, work, base, native, old):
    tail = extend(work, native, old, args.workers, args.additions)
    masks = selections(entries)
    folder = work / "tokenized"
    folder.mkdir(exist_ok=True)
    jobs = [
        (e, source_dir(e, base, native, work), masks[e["name"]], folder)
        for e in sorted(entries, key=lambda e: -e["tokens"])
    ]
    with multiprocessing.get_context("spawn").Pool(
        args.workers,
        initialize,
        (old, work / "tokenizer.json", native / "sampled/tokens.npy", tail),
    ) as pool:
        for i, _ in enumerate(pool.imap_unordered(convert, jobs), 1):
            if i % 100 == 0:
                print("Verified sources", i, flush=True)
    return folder


def lengths(folder, e):
    data = []
    for k in ("inst_len.npy", "resp_len.npy"):
        buf = (folder / e["name"] / k).read_bytes()
        if hashlib.sha256(buf).hexdigest() != e["files"][k]:
            raise ValueError(e["name"])
        data.append(np.load(io.BytesIO(buf)))
    return np.stack(data, axis=1).astype("i8")


def backing(folder, entries, out, workers):
    size = read(R / "expected.json")["backing_tokens"]
    dest = np.lib.format.open_memmap(out / "tokens.npy", "w+", "<i4", (size,))

    def copy(job):
        start, e = job
        path = folder / e["name"] / "tokens.npy"
        a = np.load(path, "r")
        if a.dtype != np.uint32 or len(a) != e["tokens"]:
            raise ValueError(path)
        b = dest[start : start + len(a)]
        b[:] = a
        # The source NPY header encodes uint32. The sampler stores identical bits as int32.
        with path.open("rb") as f:
            h = hashlib.sha256(f.read(a.offset))
        h.update(b)
        if h.hexdigest() != e["files"]["tokens.npy"]:
            raise ValueError(path)

    starts = np.cumsum([0] + [e["tokens"] for e in entries])
    if starts[-1] != size:
        raise ValueError("Backing size")
    with ThreadPoolExecutor(min(workers, 16)) as pool:
        list(pool.map(copy, zip(starts[:-1], entries)))
    dest.flush()


def metadata(out, work):
    epochs = read(R / "expected.json")["epochs"]
    info = {
        "tokenizer_path": "tokenizer.json",
        "chat_template_path": "chat_template.jinja",
        "vocab_size": 65536,
        "template_mode": "preserved_rendered_text",
        "enable_thinking": False,
        "reasoning_policy": "original_per_example_native_channels_preserved",
    }
    meta = {
        "tokenizer_info": info,
        "vocab_size": None,
        "max_seq_len": 4097,
        "total_length": round(
            sum(e["stored_sampled_tokens"] for e in epochs) / len(epochs)
        ),
    }
    shutil.copyfile(work / "tokenizer.json", out / "tokenizer.json")
    shutil.copyfile(
        R.parent / "code/native-template.jinja", out / "chat_template.jinja"
    )
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inventory", "build", "check-indices"])
    parser.add_argument("--work", type=Path, default=ROOT / "builds/MTCv1.8-daen")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--agreement-root", type=Path)
    parser.add_argument(
        "--tokenizer", help="Gemma tokenizer directory or HF repo for direct MTC v1.8"
    )
    parser.add_argument("--additions", type=Path)
    parser.add_argument(
        "--pool", type=Path, help="Reuse an existing DFM15-daen tokenized source pool"
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Positive worker count required")
    for k, h in read(R / "checksums.json").items():
        verify(R / k, h)
    entries = sorted(sources(), key=lambda e: e["name"])
    if args.action == "inventory":
        print(json.dumps(read(R / "expected.json"), indent=2))
        return
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    out = work / "sampled"
    native = ROOT / "builds/MTCv1.8-direct"
    base = ROOT / "builds/MTCv1.5-direct"
    old = base / "runtime/tokenizers/gemma4/resolved/tokenizer.json"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    with (
        (work / "build.lock").open("a") as lock,
        tempfile.TemporaryDirectory(dir=work) as tmp,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "build" and out.exists():
            raise FileExistsError(out)
        folder = args.pool
        if not folder:
            cmd = [
                sys.executable,
                str(ROOT / "tools/build_mtc_v18_direct.py"),
                "build",
                "--workers",
                str(args.workers),
            ]
            if args.agreement_root:
                cmd.extend(["--agreement-root", str(args.agreement_root.resolve())])
            if args.tokenizer:
                cmd.extend(["--tokenizer", args.tokenizer])
            subprocess.run(cmd, check=True)
        if not folder or args.action == "build":
            if folder and args.tokenizer:
                old = Path(args.tokenizer) / "tokenizer.json"
            make_tokenizer(old, work / "tokenizer.json")
        if not folder:
            folder = rebuild_pool(args, entries, work, base, native, old)
        stage = Path(tmp) / "sampled"
        stage.mkdir()
        with ThreadPoolExecutor(min(args.workers, 64)) as pool:
            sample(
                entries,
                pool.map(lambda e: lengths(folder, e), entries),
                stage,
                args.workers,
            )
        if args.action == "check-indices":
            return
        backing(folder, entries, stage, args.workers)
        metadata(stage, work)
        stage.rename(out)
        print("Verified", out)


if __name__ == "__main__":
    main()
