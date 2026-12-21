import numpy as np
import pytest

from tools import build_mtc_v19_dfm16 as builder
from tools import mtc_dfm16_lineage as lineage


def test_project_compacted_positions():
    old = np.array([[2, 4], [8, 9]])
    new = np.array([[1, 5], [8, 9], [10, 14]])
    cuts = lineage.cuts(old, new, 12)
    np.testing.assert_array_equal(cuts, [[1, 3], [7, 9]])
    dst = np.empty(5)
    builder.compact(np.delete(np.arange(12), [2, 3, 8]), dst, cuts)
    np.testing.assert_array_equal(dst, [0, 5, 6, 7, 9])
    projected = lineage.project(
        np.array([0, 3, 4, 5, 6], dtype="u8"), *lineage.lookup(cuts, 9)
    )
    np.testing.assert_array_equal(projected, np.arange(5))


def test_withdrawals_preserve_shuffle():
    full = lineage.order(1, np.ones(7, bool), np.ones(5, bool), [2, 3])
    selected = lineage.order(
        1, np.ones(7, bool), np.array([True, False, True, False, True]), [2, 3]
    )
    np.testing.assert_array_equal(selected, full[~np.isin(full, [3, 5])])


def test_reject_overlapping_cuts():
    with pytest.raises(ValueError, match="Overlapping"):
        builder.compact(np.arange(8), np.empty(5), [(1, 3), (2, 4)])


def test_render_recovers_boundaries_from_pairs(tmp_path, monkeypatch):
    import hashlib

    src = builder.source
    for name, value in {
        "WORK": tmp_path,
        "PATHS": {},
        "NAMES": {},
        "TOKEN": None,
        "TEMPLATE": None,
    }.items():
        monkeypatch.setattr(src, name, value, raising=False)
    monkeypatch.setattr(src, "records", lambda *_: [{"messages": [1]}])
    monkeypatch.setattr(
        src, "examples_from_messages", lambda *_: [([1, 2], [3]), ([4], [5, 6])]
    )
    monkeypatch.setattr(
        src, "tokenize_example", lambda token, template, pair, thinking: pair
    )
    tokens = np.array([1, 2, 3, 0, 0, 4, 5, 6], dtype="<i4")
    part = {
        "filename": "demo",
        "start": 0,
        "end": 8,
        "gaps": [[1, 5]],
        "rows": 2,
        "rendered_sha256": hashlib.sha256(tokens).hexdigest(),
    }
    expected = np.array([[2, 1], [1, 2]], dtype="<u4").tobytes()
    # A previous build may have cached only the token file.
    (tmp_path / "00000.i32").write_bytes(tokens.tobytes())
    assert src.render((0, part)) == expected
    monkeypatch.setattr(src, "records", lambda *_: pytest.fail("Unexpected re-render"))
    assert src.render((0, part)) == expected
    with pytest.raises(ValueError, match="prompt or response"):
        builder.collect_lengths([part], [expected])
