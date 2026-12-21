"""Rebuild only DFM16-European from the pinned DFM16 parent on CPU."""

import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "MTCv1.9/dfm16-european"


def read(path):
    return json.loads(path.read_bytes())


def verify(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {path}")


def boundaries(n, step, intervals):
    left, right = intervals.astype("i8").T
    x = np.arange(0, n + step, step, dtype="i8")
    x[-1] = n
    prior = right.searchsorted(x, "right")
    removed = np.r_[0, (right - left).cumsum()][prior]
    return x - removed - np.maximum(0, x - np.r_[left, n][prior])


def tokens(src, out, workers):
    parts = read(src / "tokens.parts.json")
    flat = (src / "tokens.npy").exists()
    blocks = (
        read(R.parent / "dfm16/compact-blocks.json")
        if flat
        else read(src / "token-blocks.json")
    )
    bounds = boundaries(
        blocks["original_tokens"],
        blocks["block_size_in_original_tokens"],
        np.load(src / "removal-intervals.npy"),
    )
    if flat:
        data = np.load(src / "tokens.npy", "r")
        base, suffix = data[: parts["base_length"]], data[parts["base_length"] :]
    else:
        base = np.load(src / "tokens.base.npy", "r")
        suffix = np.load(src / "tokens.suffix.npy", "r")
    if (
        base.shape != (parts["base_length"],)
        or suffix.shape != (parts["suffix_length"],)
        or base.dtype != np.dtype("<i4")
        or suffix.dtype != base.dtype
        or bounds[-1] != len(base)
        or len(bounds) != len(blocks["digests"]) + 1
    ):
        raise ValueError("Unexpected token layout")
    dest = np.lib.format.open_memmap(
        out / "tokens.npy", "w+", base.dtype, (len(base) + len(suffix),)
    )

    def copy(i):
        s = slice(bounds[i], bounds[i + 1])
        dest[s] = base[s]
        if hashlib.sha256(dest[s]).hexdigest() != blocks["digests"][i]:
            raise ValueError(f"Corrupt token block {i}")

    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(copy, range(len(bounds) - 1)), 1):
            if i % 1000 == 0:
                print("Verified blocks", i, flush=True)
    dest[len(base) :] = suffix
    if hashlib.sha256(dest[len(base) :]).hexdigest() != parts["suffix_sha256"]:
        raise ValueError("Corrupt suffix")
    dest.flush()


def preflight(src, recipe):
    try:
        verify(src / "validated.json", recipe["inputs"]["validated.json"])
    except (OSError, ValueError) as exc:
        raise ValueError("Expected the qualified DFM16 parent cache") from exc
    for k, h in recipe["inputs"].items():
        if (src / "tokens.npy").exists() and k in (
            "tokens.suffix.npy",
            "token-blocks.json",
        ):
            continue
        verify(src / k, h)


def filter_array(src, dst, keep, n):
    a = np.load(src, "r")
    if a.shape != keep.shape:
        raise ValueError(src)
    b = np.lib.format.open_memmap(dst, "w+", a.dtype, (n,))
    cursor = 0
    for start in range(0, len(a), 4000000):
        s = slice(start, start + 4000000)
        chunk = a[s][keep[s]]
        b[cursor : cursor + len(chunk)] = chunk
        cursor += len(chunk)
    if cursor != n:
        raise ValueError("Wrong retained count")
    b.flush()


def epoch(src, out, recipe, e):
    folder = f"epoch_{e}"
    dst = out / folder
    dst.mkdir()
    p = R / f"drop-{e}.gz"
    spec = recipe["masks"][e]
    verify(p, spec["sha256"])
    keep = (
        np.unpackbits(
            np.frombuffer(gzip.decompress(p.read_bytes()), "u1"), count=spec["rows"]
        )
        == 0
    )
    for k in ("inventory.csv", "review.json"):
        (dst / k).write_bytes(gzip.decompress((R / f"{e}-{k}.gz").read_bytes()))
    info = read(dst / "review.json")
    if int(keep.sum()) != info["rows"]:
        raise ValueError("Wrong mask")
    fields = ["inst_start", "inst_len", "resp_start", "resp_len"]
    if e == 0:
        fields.append("category_id")
    for k in fields:
        filter_array(src / folder / f"{k}.npy", dst / f"{k}.npy", keep, info["rows"])
    ins = np.load(src / folder / "insertions.npy")
    if not keep[ins[:, 0]].all():
        raise ValueError("Missing insertion")
    ins[:, 0] -= np.flatnonzero(~keep).searchsorted(ins[:, 0])
    np.save(dst / "insertions.npy", ins)
    for k, h in recipe["expected"].items():
        if k.startswith(folder + "/"):
            verify(out / k, h)
    print("Verified", folder, info["tokens"], flush=True)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inventory", "build", "check-indices"])
    parser.add_argument("--dfm16", type=Path)
    parser.add_argument("--work", type=Path, default=ROOT / "builds/DFM16-european")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    recipe = read(R / "recipe.json")
    if args.action == "inventory":
        for e in range(3):
            print(gzip.decompress((R / f"{e}-review.json.gz").read_bytes()).decode())
        return
    if args.workers < 1:
        parser.error("Supply a positive worker count")
    src = args.dfm16 or ROOT / "builds/DFM16/sampled"
    dst = args.work / "sampled"
    if dst.exists():
        raise FileExistsError(dst)
    if not args.dfm16 and not src.exists():
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/build_mtc_v19_dfm16.py"),
                "build",
                "--workers",
                str(args.workers),
            ],
            check=True,
            cwd=ROOT,
        )
    preflight(src, recipe)
    args.work.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.work) as tmp:
        out = Path(tmp) / "sampled"
        out.mkdir()
        with ThreadPoolExecutor(min(args.workers, 3)) as pool:
            reviews = list(pool.map(lambda e: epoch(src, out, recipe, e), range(3)))
        if args.action == "check-indices":
            return
        tokens(src, out, args.workers)
        for k in ("tokenizer.json", "chat_template.jinja"):
            shutil.copyfile(src / k, out / k)
            verify(out / k, recipe["inputs"][k])
        meta = {
            "variant": recipe["variant"],
            "parent": recipe["parent"],
            "tokenizer_info": {
                "vocab_size": 262144,
                "tokenizer_path": "tokenizer.json",
                "chat_template_path": "chat_template.jinja",
                "enable_thinking": False,
                "template_mode": "jinja_chat_template",
            },
            "vocab_size": None,
            "max_seq_len": 4097,
            "total_length": round(sum(r["tokens"] for r in reviews) / 3),
        }
        (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        out.rename(dst)
    print(dst)


if __name__ == "__main__":
    main()
