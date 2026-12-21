import hashlib
import json

import numpy as np
import pytest

from tools import build_mtc_v18_daen as builder


def test_frozen_selection():
    entries = builder.sources()
    expected = builder.read(builder.R / "expected.json")
    masks = builder.selections(entries)
    assert len(entries) == len(masks) == expected["source_tasks"]
    assert sum(e["tokens"] for e in entries) == expected["backing_tokens"]
    for e in entries:
        bits = np.unpackbits(
            np.frombuffer(masks[e["name"]], dtype="u1"), count=e["source_rows"]
        )
        assert bits.sum() == e["rows"]


def test_exact_conditioning_and_offset(tmp_path, monkeypatch):
    for k, v in zip(builder.FIELDS, [[0, 4, 9], [2, 3, 1], [2, 7, 10], [2, 2, 3]]):
        np.save(tmp_path / (k + ".npy"), v)
    old = np.array([[104, 3, 107, 2], [109, 1, 110, 4]])
    new = np.array([[901, 4, 905, 3], [910, 2, 912, 4]])
    monkeypatch.setattr(builder, "MAPS", [(old, new)], raising=False)
    e = {"name": "demo", "source_rows": 3, "rows": 2, "start": 100}
    coords = builder.coordinates(e, tmp_path, bytes([0b01100000]))
    np.testing.assert_array_equal(coords, [new[0], [109, 1, 110, 3]])


def test_sampling_carries_permutation(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "R", tmp_path)
    (tmp_path / "prefix.yaml").write_text(
        "- prefix: example\n  repeat: 1\n  max_per_file: 1\n  long_context: truncate\n"
    )
    rng = np.random.Generator(np.random.Philox(seed=0))
    epochs = []
    for i, index in enumerate(rng.permutation(2)):
        values = [[0, 2, 2, 4095], [4102, 1, 4103, 3]][index]
        hashes = {}
        for k, v in zip(builder.FIELDS, values):
            p = tmp_path / (k + ".npy")
            np.save(p, np.array([v], dtype="i8"))
            hashes[k] = hashlib.sha256(p.read_bytes()).hexdigest()
        epochs.append(
            {
                "epoch_index": i,
                "rows": 1,
                "index_sha256": hashes,
                "stored_sampled_tokens": values[1] + values[3],
                "target_tokens": values[3],
            }
        )
    (tmp_path / "expected.json").write_text(
        json.dumps({"epochs": epochs, "backing_tokens": 4108})
    )
    builder.sample(
        [{"name": "example", "rows": 3, "tokens": 4108}],
        [np.array([[2, 4100], [1, 3], [1, 1]])],
        tmp_path,
        2,
    )


def test_signed_backing_checks_source_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "R", tmp_path)
    (tmp_path / "expected.json").write_text('{"backing_tokens": 3}')
    src = tmp_path / "demo"
    src.mkdir()
    p = src / "tokens.npy"
    np.save(p, np.array([1, 65535, 0], dtype="<u4"))
    e = {
        "name": "demo",
        "tokens": 3,
        "files": {"tokens.npy": hashlib.sha256(p.read_bytes()).hexdigest()},
    }
    builder.backing(tmp_path, [e], tmp_path, 1)
    result = np.load(tmp_path / "tokens.npy")
    assert result.dtype == np.int32
    np.testing.assert_array_equal(result, [1, 65535, 0])
    np.save(p, np.array([2, 65535, 0], dtype="<u4"))
    with pytest.raises(ValueError):
        builder.backing(tmp_path, [e], tmp_path, 1)
