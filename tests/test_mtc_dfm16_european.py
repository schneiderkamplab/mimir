import hashlib
import json
import sys

import numpy as np
import pytest

from tools import build_mtc_v19_dfm16_european as builder


def test_flat_tokens(tmp_path, monkeypatch):
    base = np.array([0, 1, 2, 6, 7, 9], dtype="<i4")
    suffix = np.array([10, 11], dtype="<i4")
    np.save(tmp_path / "tokens.base.npy", base)
    np.save(tmp_path / "tokens.suffix.npy", suffix)
    np.save(tmp_path / "removal-intervals.npy", np.array([[3, 6], [8, 9]], dtype="u8"))
    (tmp_path / "tokens.parts.json").write_text(
        json.dumps(
            {
                "base_length": 6,
                "suffix_length": 2,
                "suffix_sha256": hashlib.sha256(suffix).hexdigest(),
            }
        )
    )
    (tmp_path / "token-blocks.json").write_text(
        json.dumps(
            {
                "original_tokens": 10,
                "block_size_in_original_tokens": 4,
                "digests": [
                    hashlib.sha256(x).hexdigest()
                    for x in (base[:3], base[3:5], base[5:])
                ],
            }
        )
    )
    builder.tokens(tmp_path, tmp_path, 2)
    np.testing.assert_array_equal(np.load(tmp_path / "tokens.npy"), np.r_[base, suffix])
    parent = tmp_path / "dfm16"
    parent.mkdir()
    (parent / "compact-blocks.json").write_bytes(
        (tmp_path / "token-blocks.json").read_bytes()
    )
    monkeypatch.setattr(builder, "R", tmp_path / "dfm16-european")
    builder.tokens(tmp_path, parent, 2)
    np.testing.assert_array_equal(np.load(parent / "tokens.npy"), np.r_[base, suffix])
    (tmp_path / "tokens.npy").unlink()
    base[3] = 0
    np.save(tmp_path / "tokens.base.npy", base)
    with pytest.raises(ValueError, match="Corrupt token block"):
        builder.tokens(tmp_path, tmp_path, 2)


def test_reject_other_variant(tmp_path):
    (tmp_path / "validated.json").write_text("[]")
    with pytest.raises(ValueError, match="DFM16 parent"):
        builder.preflight(tmp_path, builder.read(builder.R / "recipe.json"))


def test_inventory(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["builder", "inventory"])
    builder.main()
    s = capsys.readouterr().out
    for n in [134238146708, 134236146279, 134233847223]:
        assert str(n) in s


def test_filter_preserves_order(tmp_path):
    src = tmp_path / "in.npy"
    dst = tmp_path / "out.npy"
    np.save(src, np.arange(5, dtype="u8"))
    builder.filter_array(src, dst, np.array([False, True, True, False, True]), 3)
    np.testing.assert_array_equal(np.load(dst), [1, 2, 4])
