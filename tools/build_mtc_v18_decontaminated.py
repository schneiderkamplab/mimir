"""Reconstruct the agreement-free, combined-20 training mixture."""

import argparse
import gzip
import hashlib
import json
import multiprocessing
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from mtc_v18_extensions import R, V, additions, conditioning, digest, init

ROOT = V.parent
FIELDS = ("inst_start", "inst_len", "resp_start", "resp_len")


def load(p):
    return json.loads(p.read_bytes())


def write(p, x):
    p.write_text(json.dumps(x, indent=2) + "\n")


def epoch(base, out, added, report, workers):
    e = report["epoch"]
    folder = out / f"epoch_{e}"
    folder.mkdir(parents=True, exist_ok=True)
    src = [np.load(base / f"epoch_{e}/{k}.npy", "r") for k in FIELDS]
    n = len(src[0]) + len(added)
    rng = np.random.default_rng(15000 + e)
    positions = np.sort(rng.choice(n, len(added), replace=False))
    extra = added[rng.permutation(len(added))]
    z = np.load(R / "conditioning.npz")
    old, new = [np.concatenate([z[k + "0"], z[k + "1"]]) for k in ["old", "new"]]
    order = np.argsort(old[:, 0])
    old, new = old[order], new[order]
    keys = old[:, 0].copy()
    left, right = np.load(R / "removal-intervals.npy").T.copy()
    prefix = np.r_[np.uint64(0), (right - left).cumsum()]
    if e == 0:
        with gzip.open(R / "source-ranges.json.gz") as source:
            ranges = json.load(source)["ranges"]
        ends = np.array([v["end"] for v in ranges], dtype="u8")
        cats = np.array([v["category"] for v in ranges], dtype="u1")

    def chunk(lo):
        hi = min(n, lo + 500000)
        l, h = positions.searchsorted([lo, hi])
        mask = np.zeros(hi - lo, bool)
        mask[positions[l:h] - lo] = True
        rows = np.empty((4, hi - lo), dtype="u8")
        rows[:, mask] = extra[l:h].T
        for dest, source in zip(rows, src):
            dest[~mask] = source[lo - l : hi - h]
        a, b, c, d = rows
        idx = np.minimum(keys.searchsorted(a), len(keys) - 1)
        hit = keys[idx] == a
        if not np.array_equal(old[idx[hit]], rows[:, hit].T):
            raise ValueError("Unexpected conditioning input")
        rows[:, hit] = new[idx[hit]].T
        keep = np.ones(len(a), bool)
        for s, length in ((a, b), (c, d)):
            i = right.searchsorted(s, side="right")
            keep &= (i == len(left)) | (
                s + length <= left[np.minimum(i, len(left) - 1)]
            )
            s -= prefix[i]
        data = rows[:, keep]
        category = cats[ends.searchsorted(data[0], side="right")] if e == 0 else None
        return data, category, np.flatnonzero(mask[keep]), int(hit.sum())

    size = report["rows"]

    def dest(k, dtype):
        return np.lib.format.open_memmap(
            folder / (k + ".npy"), "w+", dtype, shape=(size,)
        )

    arrays = [dest(k, "<u8") for k in FIELDS]
    if e == 0:
        category = dest("category_id", "u1")
    cursor = changed = tokens = 0
    pos = []
    with ThreadPoolExecutor(workers) as pool:
        starts = range(0, n, 500000)
        for i in range(0, len(starts), workers * 2):
            for rows, cat, p, count in pool.map(chunk, starts[i : i + workers * 2]):
                sl = slice(cursor, cursor + rows.shape[1])
                for target, data in zip(arrays, rows):
                    target[sl] = data
                if e == 0:
                    category[sl] = cat
                pos.append(p + cursor)
                cursor = sl.stop
                tokens += int(rows[1].sum() + rows[3].sum())
                changed += count
    if (cursor, tokens, changed) != (size, report["tokens"], len(keys)):
        raise ValueError((cursor, tokens, changed))
    np.save(folder / "addition_positions.npy", np.concatenate(pos))
    write(folder / "full-mixture.json", report)
    print("Rebuilt epoch", e, cursor, tokens, flush=True)


def compact(base, tail, output, recipe, workers):
    cuts = np.load(R / "removal-intervals.npy")
    left, right = cuts.T.copy()
    prefix = np.r_[np.uint64(0), (right - left).cumsum()]
    n = len(base) + len(tail)
    stored = n - int(prefix[-1])
    if stored != recipe["stored_tokens"]:
        raise ValueError("Wrong backing length")
    if output is not None:
        dst = np.lib.format.open_memmap(output, "w+", "<i4", shape=(stored,))
    proof = load(R / "token-blocks.json")
    size = proof["block_size_in_original_tokens"]

    def copy(i):
        lo = i * size
        hi = min(n, lo + size)
        idx = right.searchsorted(np.uint64(lo), side="right")
        pos = lo - int(prefix[idx])
        if idx < len(left):
            pos -= max(0, lo - int(left[idx]))
        h = hashlib.sha256()

        def emit(a, b):
            nonlocal pos
            for buf, offset in ((base, 0), (tail, len(base))):
                x, y = max(a - offset, 0), min(b - offset, len(buf))
                if y <= x:
                    continue
                view = buf[x:y]
                h.update(view)
                if output is not None:
                    dst[pos : pos + y - x] = view
                pos += y - x

        for a, b in cuts[idx : left.searchsorted(np.uint64(hi))]:
            emit(lo, int(a))
            lo = int(b)
        emit(lo, hi)
        if h.hexdigest() != proof["digests"][i]:
            raise ValueError(f"Token mismatch at block {i}")

    if len(proof["digests"]) != (n + size - 1) // size:
        raise ValueError("Missing proof")
    with ThreadPoolExecutor(min(16, workers)) as pool:
        for i, _ in enumerate(pool.map(copy, range(len(proof["digests"])))):
            if i % 1000 == 0:
                print("Verified block", i, flush=True)
    if output is not None:
        dst.flush()


def inventory(recipe, output):
    files = {}
    for stage in ("MTCv1.5", "MTCv1.8"):
        for s in load(ROOT / stage / "direct-source-manifest.json")["sources"].values():
            if s["kind"] == "agreement":
                continue
            if s["kind"] != "hf":
                raise ValueError(s)
            files.setdefault(
                (s["repo"], s["revision"], s["file"], s["sha256"]), set()
            ).add(stage)
    for entry in recipe["additions"]:
        for file, sha in entry["files"].items():
            files.setdefault((entry["repo"], entry["revision"], file, sha), set()).add(
                "Training additions"
            )
    pins = {}
    for (repo, rev, file, sha), stages in sorted(files.items()):
        group = pins.setdefault((repo, rev), {})
        if file in group:
            raise ValueError((repo, rev, file))
        group[file] = (sha, ", ".join(sorted(stages)))
    count = len({k[0] for k in pins})
    with output.open("w") as f:
        print(
            f"""# DFM15-decontaminated · MTC v1.8 training mixture

{count:,} distinct Hugging Face dataset repositories, {len(pins):,} repository revisions and {len(files):,} pinned files.
This is the acquisition list for the reconstruction code. It includes package metadata and conversion inputs.
A repository can supply multiple upstream datasets. Some examples are excluded during processing.
The v1.5 base uses 12,179 files, the native v1.8 extensions use 15,389 and the training additions use 34.
Keep both revisions of `danish-foundation-models/multilingual-gsm-symbolic`. The English training split uses a different pin from the inherited files.
Access to gated or private inputs may require an authorized HF account.

Run `python tools/build_mtc_v18_decontaminated.py build` from the Mimir repository.
The MTCv1.5 manifest already includes the inherited v1 inputs. MTCv1.8 adds the later packages and native repairs.
The training mixture then adds Faroese and Icelandic Dyna-Instruct, English GSM-Symbolic training data and Danish Linguistic Quality.
The recipe replays both math conditioning passes and applies the combined-20 audit mask.
Lex.dk and both DBC versions are excluded. No agreement files or benchmark downloads are required.
Reproduction also needs the Mimir code, bundled conversion tools, templates and frozen replay data in `MTCv1.8/decontaminated/`.
The recipe SHA-256 is `{digest(R / "recipe.json")}`. The audit identity is `{recipe["audit_identity"]}`.

The separate tokenizer input is [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it/blob/3548789868c5356dbf307c98e6f609007b82b3eb/tokenizer.json).
The MTCv1 manifest specifies the tokenizer compatibility checks.

Expected output contains 261,400,546,235 stored tokens and 401,403,771,435 scheduled tokens over three epochs.

## Dataset index

| HF dataset | Revision | Files | Stage |
|---|---|---:|---|""",
            file=f,
        )
        for (repo, rev), items in pins.items():
            print(
                f"| [{repo}](https://huggingface.co/datasets/{repo}/tree/{rev}) | `{rev}` | {len(items)} | {', '.join(sorted({x[1] for x in items.values()}))} |",
                file=f,
            )
        print(
            "\n## Exact input files\n\nEach block lists SHA-256 followed by the path relative to the repository root.",
            file=f,
        )
        for (repo, rev), items in pins.items():
            print(f"\n### {repo} @ {rev}\n\n```text", file=f)
            for file, (sha, _) in items.items():
                print(sha, file, sep="  ", file=f)
            print("```", file=f)


class Replay:
    """Keep Philox draws and offsets stable without acquiring excluded examples."""

    def __init__(self, recipe):
        self.slots = recipe["slots"]

    def strip(self, m):
        omitted = {k for k, s in m["sources"].items() if s["kind"] == "agreement"}
        removed = {t["name"] for t in m["tasks"] if t["name"] in self.slots}
        if len(omitted) != 47 or removed != set(self.slots):
            raise ValueError("Agreement inventory changed")
        for k in omitted:
            del m["sources"][k]
        m["transforms"] = {
            k: t for k, t in m["transforms"].items() if t.get("source") not in omitted
        }
        m["tasks"] = [t for t in m["tasks"] if t["name"] not in removed]
        extra = m["extra"]["dfm10"]
        extra["tasks"] = [t for t in extra["tasks"] if t["task"] not in removed]
        import re

        if re.search("|".join(omitted), json.dumps(m)):
            raise ValueError("Dangling agreement dependency")

    def prepare(self, m, work):
        from build_mtc_v1_direct import legacy

        self.strip(m)
        runtime = work / "runtime"
        if not runtime.exists():
            prior = legacy.TREE
            try:
                legacy.TREE = runtime
                legacy.materialize(None, None, include_data=False)
            finally:
                legacy.TREE = prior
        if any(load(runtime / "agreement-status.json").values()):
            raise ValueError("Unexpected agreements")

    def fill_slots(self, root):
        for name, (tokens, rows) in self.slots.items():
            folder = root / name
            folder.mkdir(parents=True, exist_ok=True)
            # One unused row accounts for the residual backing length. The sampler
            # drops it before the first permutation because its response is empty.
            a = np.arange(rows + 1, dtype="<u8") * 3
            b = np.ones_like(a)
            d = b * 2
            b[-1] = tokens - 3 * rows
            d[-1] = 0
            for k, x in zip(FIELDS, (a, b, a + b, d)):
                np.save(folder / (k + ".npy"), x)
            with (folder / "tokens.npy").open("wb") as f:
                np.lib.format.write_array_header_1_0(
                    f, {"descr": "<u4", "fortran_order": False, "shape": (tokens,)}
                )
                f.truncate(f.tell() + 4 * tokens)

    def base(self, args, work):
        import build_mtc_v15_direct as v15

        v15.WORK = v15.sources.WORK = work
        v15.build(args, replay=self)
        return work / "runtime/tokenizers/gemma4/resolved/tokenizer.json"

    def build(self, args, work):
        import build_mtc_v18_direct as direct

        direct.BASE = work / "base"
        direct.W = direct.pipe.WORK = work / "native"
        direct.build(args, replay=self)
        return (
            direct.W / "sampled",
            direct.BASE / "runtime/tokenizers/gemma4/resolved/tokenizer.json",
        )


def checked_recipe():
    recipe = load(R / "recipe.json")
    for root, items in ((ROOT, recipe["manifests"]), (R, recipe["checksums"])):
        for name, sha in items.items():
            if digest(root / name) != sha:
                raise ValueError(f"Changed frozen input {name}")
    if (
        digest(V / "code/native-template.jinja")
        != "dd2ee955c6d6808406a058518ca50c922a184f46ffbe8eaa508bf68d9f012958"
    ):
        raise ValueError("Template changed")
    return recipe


def validate(stage, recipe):
    import sys

    from mtc_v18_pipeline import validate_corpus

    sys.path.insert(0, str(ROOT / "src"))
    metadata = load(V / "expected_dfm15.json")["metadata"]
    metadata["total_length"] = round(
        sum(e["tokens"] for e in recipe["epochs"]) / len(recipe["epochs"])
    )
    write(stage / "metadata.json", metadata)
    summary = validate_corpus(stage, expected_epochs=3)
    summary.pop("path")
    return summary


def verify_indices(sample, recipe):
    for name, sha in recipe["arrays"].items():
        if digest(sample / name) != sha:
            raise ValueError(f"Epoch array mismatch {name}")
    print("Verified", len(recipe["arrays"]), "epoch arrays", flush=True)


def verify_sample(sample, recipe, workers):
    verify_indices(sample, recipe)
    tokens = np.load(sample / "tokens.npy", "r")
    if tokens.shape != (recipe["stored_tokens"],) or tokens.dtype != np.dtype("<i4"):
        raise ValueError("Unexpected token layout")
    proof = load(R / "token-blocks.json")
    cuts = np.load(R / "removal-intervals.npy").astype("i8")
    left, right = cuts.T.copy()
    n, step = proof["original_tokens"], proof["block_size_in_original_tokens"]
    boundaries = np.arange(0, n + step, step, dtype="i8").clip(max=n)
    idx = right.searchsorted(boundaries, "right")
    offsets = boundaries - np.r_[0, (right - left).cumsum()][idx]
    offsets -= np.maximum(0, boundaries - np.r_[left, n][idx])
    if len(offsets) != len(proof["digests"]) + 1 or offsets[-1] != len(tokens):
        raise ValueError("Invalid token proof")

    def check(i):
        if (
            hashlib.sha256(tokens[offsets[i] : offsets[i + 1]]).hexdigest()
            != proof["digests"][i]
        ):
            raise ValueError(f"Token mismatch at block {i}")

    with ThreadPoolExecutor(min(workers, 16)) as pool:
        for i, _ in enumerate(pool.map(check, range(len(offsets) - 1)), 1):
            if i % 1000 == 0:
                print("Verified blocks", i, flush=True)
    print("Verified", len(proof["digests"]), "token blocks", flush=True)


def build(args, recipe):
    work = args.work.resolve()
    out = work / "sampled"
    stage = work / "sampled.partial"
    if out.exists():
        raise FileExistsError(out)
    if args.native:
        base = args.native
        token = (
            Path(
                args.tokenizer
                or ROOT / "builds/MTCv1.5-direct/runtime/tokenizers/gemma4/resolved"
            )
            / "tokenizer.json"
        )
    else:
        base, token = Replay(recipe).build(args, work)
    if (
        digest(token)
        != load(ROOT / "MTCv1/direct-source-manifest.json")["tokenizer"][
            "tokenizer_semantic_sha256"
        ]
    ):
        raise ValueError("Supply the resolved MTC tokenizer")
    a = np.load(base / "tokens.npy", "r")
    if a.dtype != np.int32 or len(a) != 263803473872:
        raise ValueError("Expected native-only MTC v1.8 backing")
    stage.mkdir(exist_ok=True)
    tail = work / "extension.i32"
    with multiprocessing.get_context("spawn").Pool(
        min(args.workers, 32), init, (token,)
    ) as pool:
        with tail.open("wb") as f:
            added = additions(pool, recipe, args.additions, len(a), f)
        conditioning(pool, a, tail)
    for report in recipe["epochs"]:
        epoch(base, stage, added, report, min(24, args.workers))
    verify_indices(stage, recipe)
    compact(a, np.memmap(tail, "<i4", "r"), stage / "tokens.npy", recipe, args.workers)
    summary = validate(stage, recipe)
    shutil.copyfile(V / "code/native-template.jinja", stage / "chat_template.jinja")
    with (
        gzip.open(R / "source-ranges.json.gz") as src,
        (stage / "source-ranges.json").open("wb") as dst,
    ):
        shutil.copyfileobj(src, dst)
    for name in ("removal-intervals.npy", "token-blocks.json"):
        shutil.copyfile(R / name, stage / name)
    write(
        stage / "validated.json",
        dict(
            dataset="DFM15-decontaminated",
            summary=summary,
            math_answer_conditioning="numeric_only_10pct_hash_cohort_mode_preserved_v2",
            sampling_source_caps={"lexdk": 0, "dbc": 0, "dbc_repaired": 0},
            recipe_sha256=digest(R / "recipe.json"),
            **recipe,
        ),
    )
    stage.rename(out)
    print("Verified", out)


def main():
    import fcntl
    import os
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["inventory", "build", "verify", "check-indices"]
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/dfm15-decontaminated.md"),
        help="Markdown inventory path",
    )
    parser.add_argument(
        "--work", type=Path, default=ROOT / "builds/MTCv1.8-decontaminated"
    )
    parser.add_argument(
        "--native", type=Path, help="Reuse direct MTC v1.8 sampled directory"
    )
    parser.add_argument(
        "--tokenizer",
        help="Tokenizer directory or HF repo. With --native use the resolved directory",
    )
    parser.add_argument(
        "--additions",
        type=Path,
        help="Optional local root containing <addition name>/<HF path>",
    )
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--sampled", type=Path, help="Override verification input")
    args = parser.parse_args()
    if args.sampled and args.action not in ("verify", "check-indices"):
        parser.error("--sampled is only for verification")
    if args.workers < 1:
        parser.error("workers must be positive")
    recipe = checked_recipe()
    if args.action == "inventory":
        inventory(recipe, args.output)
        return
    if args.action == "verify":
        return verify_sample(
            args.sampled or args.work / "sampled", recipe, args.workers
        )
    if args.action == "check-indices":
        return verify_indices(args.sampled or args.work / "sampled", recipe)
    from build_mtc_v1 import ensure_env

    python = ensure_env()
    if Path(sys.executable).resolve() != Path(python).resolve():
        os.execve(
            str(python),
            [str(python), str(Path(__file__).resolve()), *sys.argv[1:]],
            {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "PYTHONHASHSEED": "2",
            },
        )
    args.agreement_root = None
    args.work.mkdir(parents=True, exist_ok=True)
    with (args.work / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build(args, recipe)


if __name__ == "__main__":
    main()
