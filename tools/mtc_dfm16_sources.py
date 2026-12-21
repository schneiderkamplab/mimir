"""Acquire revision-pinned sources and recreate the five DFM16 addition stages."""

import gzip
import hashlib
import json
import os
import sqlite3
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import ijson
import jinja2
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

R = Path(__file__).resolve().parents[1] / "MTCv1.9/dfm16"
sys.path.insert(0, str(R / "code"))
from decisions import Reject, adapt
from render import (
    examples_from_messages,
    normalize_message,
    tokenize_example,
    tools_from_messages,
)


def verify(p, h):
    with p.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != h:
            raise ValueError(p)


def get(repo, rev, k, h=None):
    p = Path(hf_hub_download(repo, k, repo_type="dataset", revision=rev))
    if h:
        verify(p, h)
    return p


def listed(spec, k):
    return get(spec["repo_id"], spec["revision"], k, spec["files"][k])


def rows(path):
    if path.suffix == ".parquet":
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            yield from batch.to_pylist()
    elif path.suffix == ".jsonl":
        with path.open() as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)
    elif path.suffix == ".json":
        with path.open("rb") as stream:
            yield from ijson.items(stream, "item", use_float=True)
    else:
        raise ValueError(f"Unsupported file: {path}")


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def semantic_key(repo, row, converted):
    if repo in ("nvidia/OpenScienceReasoning-2", "nvidia/Nemotron-RL-knowledge-mcqa"):
        prompt = (
            row["input"]
            if "input" in row
            else row["responses_create_params"]["input"][-1]["content"]
        )
        # Remove only the recognized instruction prefix, not problem text/options.
        if prompt.startswith(
            (
                "Solve the following problem.",
                "Answer the following multiple choice question.",
            )
        ):
            prompt = prompt.split("\n\n", 1)[-1]
        return "science:" + fingerprint(" ".join(prompt.split()).casefold())
    return "messages:" + fingerprint(
        {
            k: converted[k]
            for k in ("messages", "tools", "target_message_index")
            if k in converted
        }
    )


def validate(example):
    messages = example["messages"]
    if not messages or messages[-1]["role"] != "assistant":
        raise Reject("missing_assistant_target")
    names = {t["function"]["name"] for t in example.get("tools", [])}
    calls = {}
    for message in messages:
        if message["role"] not in ("system", "user", "assistant", "tool"):
            raise Reject("unknown_role")
        if not isinstance(message.get("content"), str):
            raise Reject("nontext_content")
        for call in message.get("tool_calls", []):
            if call["function"]["name"] not in names or not isinstance(
                call["function"]["arguments"], dict
            ):
                raise Reject("invalid_native_call")
            calls[call["id"]] = call["function"]["name"]
        if message["role"] == "tool" and calls.get(
            message.get("tool_call_id")
        ) != message.get("name"):
            raise Reject("unmatched_tool_response")
    target = messages[-1]
    if not target["content"].strip() and not target.get("tool_calls"):
        raise Reject("empty_target")


def decisions(work, sources):
    if (work / "complete").exists():
        return
    work.mkdir(parents=True, exist_ok=True)
    database = work / "scratch.sqlite"
    database.unlink(missing_ok=True)
    db = sqlite3.connect(database)
    db.execute("create table seen (key text primary key)")
    for spec in sorted(
        sources, key=lambda x: x["repo_id"] != "nvidia/OpenScienceReasoning-2"
    ):
        repo = spec["repo_id"]
        counts = Counter()
        folder = work / spec["name"]
        print("Converting", repo, flush=True)
        with ExitStack() as stack:
            writers = {}
            for file in spec["files"]:
                src = get(repo, spec["revision"], file["path"], file["sha256"])
                for i, row in enumerate(rows(src)):
                    key = str(row.get("id", row.get("uuid", i)))
                    try:
                        items = adapt(repo, row, key)
                    except (Reject, KeyError, TypeError, ValueError):
                        continue
                    for ex in items:
                        try:
                            validate(ex)
                        except Reject:
                            continue
                        if not db.execute(
                            "insert or ignore into seen values (?)",
                            (semantic_key(repo, row, ex),),
                        ).rowcount:
                            continue
                        mode = (
                            "thinking"
                            if any(r.get("reasoning_content") for r in ex["messages"])
                            else "direct"
                        )
                        path = folder / mode / f"part-{counts[mode] % 64:05d}.jsonl"
                        if path not in writers:
                            path.parent.mkdir(exist_ok=True, parents=True)
                            writers[path] = stack.enter_context(path.open("w"))
                        writers[path].write(json.dumps(ex, ensure_ascii=False) + "\n")
                        counts[mode] += 1
    db.close()
    database.unlink()
    (work / "complete").touch()


def select_file(job):
    spec, src, rows_to_take, dest = job
    if dest.exists():
        return
    path = get(spec["source"], spec["revision"], src, spec["source_files"][src])
    opener = gzip.open if src.endswith(".gz") else open
    with opener(path, "rt") as f, dest.with_suffix(".partial").open("w") as w:
        for i, s in enumerate(f):
            if i not in rows_to_take:
                continue
            r = json.loads(s)
            for ordinal, t, thinking in rows_to_take[i]:
                if "messages_is" in r:
                    raw = r["messages_is"]
                    messages = [
                        {k: v for k, v in normalize_message(m).items() if v is not None}
                        for m in raw[: t + 1]
                    ]
                    tools = tools_from_messages(raw)
                else:
                    user, assistant = r["messages"]
                    trace, answer = assistant["content"][7:].split("</think>")
                    msg = {"role": "assistant", "content": answer.strip()}
                    if thinking:
                        msg["reasoning_content"] = trace.strip()
                    messages = [{"role": "user", "content": user["content"]}, msg]
                    tools = []
                w.write(
                    json.dumps(
                        [
                            ordinal,
                            {
                                "messages": messages,
                                "tools": tools,
                                "target_message_index": t,
                                "thinking": thinking,
                            },
                        ],
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    dest.with_suffix(".partial").rename(dest)


def selections(work, pin, workers):
    for spec in json.loads(listed(pin, "sources.json").read_bytes()):
        name = Path(spec["ordered_selection"]).stem
        dest = work / name
        if (dest / "complete").exists():
            continue
        dest.mkdir(exist_ok=True, parents=True)
        file = pq.ParquetFile(listed(pin, spec["ordered_selection"]))
        groups = {}
        ordinal = 0
        for batch in file.iter_batches(batch_size=65536):
            for r in batch.to_pylist():
                groups.setdefault(r["source_file"], {}).setdefault(
                    r["source_row"], []
                ).append((ordinal, r["target_message_index"], r["enable_thinking"]))
                ordinal += 1
        if ordinal != spec["rows"]:
            raise ValueError(name)
        tasks = [
            (spec, s, g, dest / f"part-{j}.jsonl")
            for j, (s, g) in enumerate(groups.items())
        ]
        with ThreadPoolExecutor(min(workers, 8)) as pool:
            list(pool.map(select_file, tasks))
        # Reconstruct the accepted order from the audit reference table.
        database = dest / "scratch.sqlite"
        database.unlink(missing_ok=True)
        db = sqlite3.connect(database)
        db.execute("create table records (i integer primary key, v text)")
        for _, _, _, p in tasks:
            with p.open() as f:
                db.executemany(
                    "insert into records values (?,?)",
                    (
                        (int(i[1:]), s[1:-2])
                        for i, s in (line.split(",", 1) for line in f)
                    ),
                )
        with ExitStack() as stack:
            for j, (i, s) in enumerate(
                db.execute("select i,v from records order by i")
            ):
                if i != j:
                    raise ValueError("Missing accepted row")
                if i % 1024 == 0:
                    stack.close()
                    w = stack.enter_context((dest / f"{i // 1024:05d}.jsonl").open("w"))
                w.write(s + "\n")
            if j + 1 != ordinal:
                raise ValueError("Selection count")
        db.close()
        database.unlink()
        (dest / "complete").touch()


def prepare(work, m, pins, workers):
    decisions(work / "decisions", m["decisions"])
    selections(work, pins["selection"], workers)
    table = pq.read_table(listed(pins["curriculum"], "data/train.parquet"))
    for shard in sorted(set(table["shard"].to_pylist())):
        import pyarrow.compute as pc

        records = table.filter(pc.equal(table["shard"], shard))
        with (work / (shard + ".jsonl")).open("w") as f:
            for s in records["messages_json"].to_pylist():
                f.write('{"messages":' + s + "}\n")
    t = pq.read_table(
        get(
            "schneiderkamplab/synth-kg-text-hetionet",
            m["hetionet"],
            "data/train.parquet",
        ),
        columns=["messages"],
    )
    for i in range(64):
        a, b = len(t) * i // 64, len(t) * (i + 1) // 64
        pq.write_table(t.slice(a, b - a), work / f"train-{i:05d}-of-00064.parquet")
    jobs = {(p["repo"], p["filename"]) for p in m["parts"] if p["mode"] == "hf"}

    def fetch(job):
        repo, k = job
        return job, get("schneiderkamplab/" + repo, m["release"][repo], k)

    with ThreadPoolExecutor(min(workers, 12)) as pool:
        return dict(pool.map(fetch, jobs))


def records(p, work, paths, decision_names):
    k = p["filename"]
    if p["mode"] == "hf":
        f = pq.ParquetFile(paths[p["repo"], k])
        batches = (
            [f.read_row_group(p["group"])]
            if "group" in p
            else f.iter_batches(batch_size=256)
        )
        for batch in batches:
            for x in batch.to_pylist():
                yield {
                    "messages": json.loads(x["messages_json"]),
                    "tools": json.loads(x["tools_json"]),
                    "target_message_index": x["target_message_index"],
                    "thinking": x["enable_thinking"],
                }
        return
    if p["mode"] == "hetionet":
        path = work / Path(k).name
    elif p["mode"] == "selection":
        path = work / p["repo"] / f"{p['group']:05d}.jsonl"
    elif p["mode"] == "curriculum":
        path = work / (k + ".jsonl")
    else:
        path = work / "decisions" / decision_names[p["source"]] / k
    yield from rows(path)


def init(token, work, paths, names):
    global TOKEN, TEMPLATE, WORK, PATHS, NAMES
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    TOKEN = Tokenizer.from_file(str(token))
    TEMPLATE = jinja2.Environment().from_string((R / "chat_template.jinja").read_text())
    WORK, PATHS, NAMES = work, paths, names


def render(job):
    j, p = job
    dest = WORK / f"{j:05d}.i32"
    lengths = dest.with_suffix(".lengths")
    if dest.exists() and lengths.exists():
        verify(dest, p["rendered_sha256"])
        return lengths.read_bytes()
    pairs = np.empty((p["rows"], 2), dtype="<u4")
    gaps = dict(p.get("gaps", []))
    n = 0
    with dest.with_suffix(".partial").open("wb") as f:
        for rec in records(p, WORK, PATHS, NAMES):
            for ex in examples_from_messages(
                rec["messages"], rec.get("tools"), rec.get("target_message_index")
            ):
                pair = tokenize_example(
                    TOKEN,
                    TEMPLATE,
                    ex,
                    rec.get("thinking", p["filename"].startswith("thinking/")),
                )
                if pair is None:
                    continue
                if n in gaps:
                    f.seek(4 * gaps[n])
                pairs[n] = len(pair[0]), len(pair[1])
                f.write(np.asarray(pair[0] + pair[1], dtype="<i4").tobytes())
                n += 1
        if n != p["rows"] or f.tell() != 4 * p.get(
            "retained_end", p["end"] - p["start"]
        ):
            raise ValueError((j, p["source"], n, f.tell()))
        f.truncate(4 * (p["end"] - p["start"]))
    verify(dest.with_suffix(".partial"), p["rendered_sha256"])
    dest.with_suffix(".partial").rename(dest)
    raw = pairs.tobytes()
    tmp = lengths.with_suffix(".lengths.partial")
    tmp.write_bytes(raw)
    tmp.replace(lengths)
    return raw
