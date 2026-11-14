import hashlib
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).parents[1]/'tools'))
from mtc_owned_inputs import own_input


def test_owned_copy_survives_source_changes_and_removal(tmp_path):
    source=tmp_path/'original';source.write_bytes(b'pinned input')
    spec=dict(size=12,sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    owned=own_input(source,spec,tmp_path/'cache')
    assert not owned.is_symlink()
    assert owned.stat().st_ino != source.stat().st_ino
    source.write_bytes(b'changed');source.unlink()
    assert owned.read_bytes()==b'pinned input'
    assert own_input(source,spec,tmp_path/'cache')==owned


def test_bad_copy_never_published(tmp_path):
    source=tmp_path/'original';source.write_bytes(b'bad')
    spec=dict(size=3,sha256='0'*64)
    with pytest.raises(ValueError,match='Pinned input'):own_input(source,spec,tmp_path/'cache')
    assert not list((tmp_path/'cache').rglob('*.partial'))
    assert not (tmp_path/'cache'/'00'/('0'*64)).exists()


def test_acquisition_migrates_old_external_receipt(tmp_path,monkeypatch):
    import build_mtc_v1_direct as build
    from mtc_direct_workers import write_json
    source=tmp_path/'old-cache'/'payload';source.parent.mkdir();source.write_bytes(b'pinned input')
    spec=dict(kind='hf',file='payload',size=12,sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    work=tmp_path/'build';cache=tmp_path/'owned'
    monkeypatch.setattr(build,'WORK',work)
    monkeypatch.setattr(build,'OWNED_INPUT_CACHE',cache)
    monkeypatch.setattr(build,'own_input',lambda p,s:own_input(p,s,cache))
    dest=work/'inputs'/'key'/'payload';dest.parent.mkdir(parents=True);dest.symlink_to(source)
    write_json(work/'acquired/key.json',dict(source=spec,stamp=build.stamp(dest)))
    _,path=build.acquire_one(('key',spec,str(source),None))
    assert Path(path).resolve().is_relative_to(cache)
    source.unlink()
    assert Path(path).read_bytes()==b'pinned input'
    assert build.acquire_one(('key',spec,None,None))[1]==path

    # A fresh input view reuses the owned cache with no donor or HF access.
    _,fresh=build.acquire_one(('fresh-key',spec,None,None))
    assert Path(fresh).read_bytes()==b'pinned input'
