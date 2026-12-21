"""Reproduce the registered training additions and both answer-format passes."""

import gzip
import json
import re
from decimal import Decimal
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from mtc_direct_workers import digest, module

V = Path(__file__).resolve().parents[1] / "MTCv1.8"
R = V / "decontaminated"


def convert(name, row):
    if name == "gsm-symbolic-en-train":
        reasoning, sep, answer = row["answer"].rpartition("####")
        if not sep or answer.strip() != str(row["target"]).strip():
            raise ValueError("Unverified GSM final answer")
        reasoning = re.sub(r"<<[^<>]*>>", "", reasoning).strip()
        messages = [
            {"role": "user", "content": row["question"]},
            {
                "role": "assistant",
                "reasoning_content": reasoning,
                "content": "\\boxed{" + answer.strip() + "}",
            },
        ]
    else:
        messages = [
            {
                "role": "user",
                "content": "Ret den sproglige fejl i denne sætning. "
                "Svar kun med den rettede sætning:\n\n" + row["bad sentence"],
            },
            {"role": "assistant", "content": row["good sentence"]},
        ]
    if any(not m["content"].strip() for m in messages):
        raise ValueError("Empty message")
    return {"messages": messages}


VERSION = 2
INSTRUCTION = "\n\nPut your final answer on its own line in the form ANSWER: <number>."
NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
ENDING = re.compile(
    r"(?:\\boxed\{\s*(?P<box>" + NUMBER + r")\s*\}|####\s*(?P<hash>" + NUMBER + r"))"
    r"(?P<suffix>\s*(?:\$\$?|\\\]|\\\))?\s*[.*]*\s*)$"
)
CONSTRAINT = re.compile(
    r"\\boxed|\bboxed\b|\bfbox\b|ANSWER\s*:|####|\bJSON\b|\bformat\b|"
    r"\b(?:return|output|give|provide|respond|answer)\s+(?:with\s+)?only\b|"
    r"\bonly\s+(?:give|return|output|provide|respond|answer)\b|"
    r"\bprove\b|\bproof\b|\btool\b|\bcode\b",
    re.IGNORECASE,
)


def condition(prompt, response):
    """Never infer answers, change reasoning modes, or override explicit formats."""
    if prompt.count("<|turn>user\n") != 1 or "<|tool" in prompt + response:
        return None, "not_single_turn_math"
    pos = prompt.rfind("<|turn>user\n") + len("<|turn>user\n")
    end = prompt.find("<turn|>", pos)
    if end < pos or CONSTRAINT.search(prompt):
        return None, "existing_constraint"
    if response.count("<turn|>") != 1 or not response.rstrip().endswith("<turn|>"):
        return None, "nonterminal_response"
    body = response[: response.rfind("<turn|>")].rstrip()
    channel = body.rfind("<channel|>")
    if "<|channel>thought" in response and channel < 0:
        return None, "answer_inside_thought"
    final = body[channel + len("<channel|>") :] if channel >= 0 else body
    match = ENDING.search(final)
    direct = re.fullmatch(NUMBER, final.strip())
    if match is None and direct is None:
        return None, "no_unambiguous_numeric_final"
    answer = ((match["box"] or match["hash"]) if match else direct[0]).replace(",", "")
    Decimal(answer)
    # Preserve worked solutions verbatim; append an explicitly requested final line.
    # A bare direct answer needs no duplicated answer, and native thoughts stay intact.
    before = (
        body
        if not direct
        else (body[: channel + len("<channel|>")] if channel >= 0 else "")
    )
    revised = before + ("\n" if before else "") + "ANSWER: " + answer + "<turn|>\n"
    revised_prompt = prompt[:end] + INSTRUCTION + prompt[end:]
    assert revised.count("<|channel>thought") == response.count("<|channel>thought")
    return (revised_prompt, revised, answer), "answer_format"


def init(tokenizer):
    global adapter
    adapter = module(V / "code/adapter.py", "extension_adapter")
    adapter.init_worker(
        str(tokenizer),
        str(V / "code/native-template.jinja"),
        "",
        False,
        False,
        False,
        None,
        False,
    )


def render(job):
    name, rows = job
    buf = bytearray()
    lengths = []
    for messages in rows:
        (example,) = adapter.examples_from_messages(messages)
        prompt, answer = adapter.tokenize_example(
            adapter.WORKER_TOKENIZER,
            adapter.WORKER_TEMPLATE,
            example,
            name == "gsm-symbolic-en-train",
        )
        lengths.append((len(prompt), len(answer)))
        buf.extend(np.asarray(prompt + answer, "<i4").tobytes())
    return lengths, buf


def batches(entry, local):
    name = entry["name"]
    seen = set()
    for file, checksum in sorted(entry["files"].items()):
        if local:
            path = local / name / file
        else:
            from huggingface_hub import hf_hub_download

            path = Path(
                hf_hub_download(
                    entry["repo"], file, revision=entry["revision"], repo_type="dataset"
                )
            )
        if digest(path) != checksum:
            raise ValueError(path)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2048):
            rows = []
            for row in batch.to_pylist():
                if "dyna" in name:
                    messages = row["messages"]
                else:
                    messages = convert(name, row)["messages"]
                    key = json.dumps(messages, sort_keys=True)
                    if key in seen:
                        continue
                    seen.add(key)
                rows.append(messages)
            yield name, rows


def additions(pool, recipe, local, offset, stream, *, source_indices=None):
    pieces = []
    for entry in recipe["additions"]:
        lengths = []
        for pairs, buf in pool.imap(render, batches(entry, local)):
            stream.write(buf)
            lengths.extend(pairs)
        i, r = np.array(lengths, dtype=np.uint64).T
        n = i + r
        if len(n) != entry["rows"] or n.sum() != entry["tokens"]:
            raise ValueError(entry["name"])
        s = offset + n.cumsum() - n
        if source_indices is not None:
            source_indices[entry["name"]] = np.column_stack(
                (s - offset, i, s + i - offset, r)
            )
        pieces.append(np.column_stack((s, i, s + i, r))[(n <= 4097) & (r > 0)])
        offset += int(n.sum())
        print(entry["name"], len(n), flush=True)
    return np.concatenate(pieces)


def rewrite(batch):
    tok = adapter.WORKER_TOKENIZER
    result = bytearray()
    for p, r, i, j in batch:
        (prompt, answer, _), _ = condition(
            tok.decode(p.tolist(), False), tok.decode(r.tolist(), False)
        )
        x, y = [tok.encode(t, add_special_tokens=False).ids for t in (prompt, answer)]
        if (len(x), len(y)) != (i, j):
            raise ValueError("Conditioning length mismatch")
        result.extend(np.asarray(x + y, "<i4").tobytes())
    return result


def conditioning(pool, base, path):
    z = np.load(R / "conditioning.npz")
    n = len(base)
    with path.open("ab") as stream:
        for v in range(2):
            stream.flush()
            tail = np.memmap(path, "<i4", "r")
            old, new = z[f"old{v}"], z[f"new{v}"]
            if n + len(tail) != new[0, 0]:
                raise ValueError("Extension offset mismatch")

            def read(a, b, tail=tail):
                return base[a : a + b] if a < n else tail[a - n : a - n + b]

            if v == 0:
                with gzip.open(R / "first-pass-edits.json.gz") as source:
                    edits = iter(json.load(source))
                for a, b, c, d in old.tolist():
                    for x in (read(a, b), read(c, d)):
                        k, end = next(edits)
                        stream.write(x[:k].tobytes())
                        stream.write(np.asarray(end, "<i4").tobytes())
            else:

                def chunks(old=old, new=new, read=read):
                    for start in range(0, len(old), 256):
                        yield [
                            (np.asarray(read(a, b)), np.asarray(read(c, d)), i, j)
                            for (a, b, c, d), (_, i, _, j) in zip(
                                old[start : start + 256].tolist(),
                                new[start : start + 256].tolist(),
                            )
                        ]

                for buf in pool.imap(rewrite, chunks()):
                    stream.write(buf)
