import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
import build_mtc_v18_decontaminated as builder


def test_inventory(tmp_path):
    recipe = builder.checked_recipe()
    manifest = builder.load(builder.ROOT / "MTCv1.5/direct-source-manifest.json")
    builder.Replay(recipe).strip(manifest)
    assert len(manifest["sources"]) == 12179
    assert {s["kind"] for s in manifest["sources"].values()} == {"hf"}
    path = tmp_path / "list.md"
    builder.inventory(recipe, path)
    lines = path.read_text().splitlines()
    assert sum(line.startswith("### ") for line in lines) == 1424
    assert sum(len(line) > 66 and line[64:66] == "  " for line in lines) == 27602


def test_compact_across_block_and_extension(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "R", tmp_path)
    cuts = np.array([[0, 1], [3, 6], [9, 11], [15, 16]], dtype="u8")
    np.save(tmp_path / "removal-intervals.npy", cuts)
    tokens = np.arange(16, dtype="<i4")
    keep = np.ones(len(tokens), bool)
    for a, b in cuts:
        keep[a:b] = False
    hashes = [
        hashlib.sha256(tokens[i : i + 4][keep[i : i + 4]]).hexdigest()
        for i in range(0, 16, 4)
    ]
    (tmp_path / "token-blocks.json").write_text(
        json.dumps(
            {
                "original_tokens": 16,
                "block_size_in_original_tokens": 4,
                "digests": hashes,
            }
        )
    )
    path = tmp_path / "tokens.npy"

    def run():
        builder.compact(
            tokens[:7], tokens[7:], path, {"stored_tokens": int(keep.sum())}, 2
        )

    run()
    np.testing.assert_array_equal(np.load(path), tokens[keep])
    recipe = {"stored_tokens": int(keep.sum()), "arrays": {}}
    builder.verify_sample(tmp_path, recipe, 2)
    damaged = np.load(path, "r+")
    damaged[1] += 1
    damaged.flush()
    with pytest.raises(ValueError, match="Token mismatch"):
        builder.verify_sample(tmp_path, recipe, 2)
    del damaged
    tokens[7] += 1
    with pytest.raises(ValueError, match="Token mismatch"):
        run()
