import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

REPO=Path(__file__).parents[1]
sys.path.insert(0,str(REPO/'tools'))
import build_mtc_v1_direct as direct
import mtc_direct_workers as workers


def test_frozen_direct_manifest_closure():
    m=direct.load(direct.MANIFEST)
    assert len(m['tasks'])==10720
    names={t['name'] for t in m['tasks']}
    assert len(names)==10720
    assert not any(n.startswith(('nemotron_swe__','danish_wildchat4_8m__')) for n in names)
    assert m['epochs']==7 and m['seed']==0
    assert direct.digest(direct.VENDOR/'config/data/expected_dfm8.json')==m['expected_output_sha256']
    text=direct.MANIFEST.read_text()
    assert '/work/' not in text and 'tokenizer_path' not in text and 'sampled_dfm' not in text
    for source in m['sources'].values():
        assert len(source['sha256'])==64
        assert not Path(source['file']).is_absolute() and '..' not in Path(source['file']).parts
        if source['kind']=='hf':assert len(source['revision'])==40
        else:assert source['file'].startswith(('dbc/','lexdk/'))
    for t in m['tasks']:
        assert (t['source'] in m['sources']) if 'source' in t else (t['transform'] in m['transforms'])


def fixture_adapter(tmp_path):
    path=tmp_path/'adapter.py'
    path.write_text('''def hrm_row_to_messages(condition, instruction, response):
    return instruction, response

def tokenize_example(tokenizer, template, example, thinking):
    return tokenizer.encode(example[0]).ids, tokenizer.encode(example[1]).ids
''')
    tok=Tokenizer(models.WordLevel({'[UNK]':0,'hello':1,'world':2,'answer':3},unk_token='[UNK]'))
    tok.pre_tokenizer=pre_tokenizers.Whitespace()
    tokenizer=tmp_path/'tokenizer.json';tok.save(str(tokenizer))
    template=tmp_path/'template';template.write_text('{{ x }}')
    workers.initialize({'test':str(path)},tokenizer,template)


def test_partition_join_preserves_exact_task_arrays(tmp_path):
    fixture_adapter(tmp_path)
    source=tmp_path/'input.parquet'
    pq.write_table(pa.table({'condition':['direct']*9,'instruction':['hello world']*9,'response':['answer']*9}),source,row_group_size=3)
    base=dict(task='task',adapter='test',source=str(source),fingerprint='frozen')
    whole=tmp_path/'whole'
    workers.tokenize(dict(base,part=0,output=str(whole)))
    parts=[]
    for group in range(3):
        target=tmp_path/'parts'/str(group);parts.append(str(target))
        workers.tokenize(dict(base,part=group,row_groups=[group],output=str(target)))
    joined=tmp_path/'joined'
    workers.join_task(('task',parts,joined,'frozen'))
    for name in workers.DTYPES:
        assert (whole/(name+'.npy')).read_bytes()==(joined/(name+'.npy')).read_bytes()
    assert workers.tokenize(dict(base,part=0,output=str(whole)))['cached'] is True


def test_projected_apertus_shards_do_not_restore_dropped_tools(tmp_path):
    source=tmp_path/'apertus.parquet'
    pq.write_table(pa.table({'messages':[[{'role':'user','content':'hi'}]],'tools':[[{'name':'tool'}]]}),source)
    class Adapter:
        @staticmethod
        def examples_from_messages(messages,tools):yield tools
    assert list(workers.parquet_examples(Adapter,source,[0],['messages']))==[None]
    assert list(workers.parquet_examples(Adapter,source))[0]==[{'name':'tool'}]


def test_acquisition_verifies_cached_raw_inputs_and_detects_mutation(tmp_path,monkeypatch):
    monkeypatch.setattr(direct,'WORK',tmp_path/'build')
    from mtc_owned_inputs import own_input
    cache=tmp_path/'owned'
    monkeypatch.setattr(direct,'OWNED_INPUT_CACHE',cache)
    monkeypatch.setattr(direct,'own_input',lambda p,s:own_input(p,s,cache))
    raw=tmp_path/'raw.jsonl';raw.write_bytes(b'payload')
    source=dict(kind='hf',repo='test/source',revision='a'*40,file='data/train.jsonl',size=7,sha256=workers.digest(raw))
    key,path=direct.acquire_one(('key',source,str(raw),None))
    assert Path(path).read_bytes()==b'payload'
    raw.write_bytes(b'changed')
    assert direct.acquire_one(('key',source,str(raw),None))[1]==path
    assert Path(path).read_bytes()==b'payload'
    Path(path).resolve().write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='Owned cache digest mismatch'):
        direct.acquire_one(('key',source,str(raw),None))


def test_json_object_split_keeps_multiline_and_conversation_boundaries(tmp_path):
    module=workers.module(REPO/'MTCv1/scripts/split_jsonl_objects.py','split_test')
    source=tmp_path/'multi.jsonl';source.write_text('{"messages": [\n{"role":"user", "content":"one"}] }\n{"response":"two"}\n')
    objects=list(module.complete_json_objects(source))
    assert len(objects)==2
    assert json.loads(objects[0])['messages'][0]['content']=='one'
    assert json.loads(objects[1])['response']=='two'


def test_code_only_vendor_validation_without_converted_cache(tmp_path,monkeypatch):
 vendor=tmp_path/'vendor';vendor.mkdir()
 code=vendor/'code.py';code.write_text('# pinned code\n')
 manifest=dict(files={'code.py':direct.digest(code),'data/optional.jsonl':'0'*64})
 (vendor/'vendor_manifest.json').write_text(json.dumps(manifest))
 monkeypatch.setattr(direct.legacy,'VENDOR',vendor)
 assert direct.legacy.check_vendor()==manifest
 with pytest.raises(ValueError,match='optional.jsonl'):direct.legacy.check_vendor(include_data=True)
 code.write_text('# changed\n')
 with pytest.raises(ValueError,match='code.py'):direct.legacy.check_vendor()


def test_direct_materialization_excludes_converted_cache(tmp_path,monkeypatch):
 tree=tmp_path/'runtime';monkeypatch.setattr(direct.legacy,'TREE',tree)
 direct.legacy.materialize(None,None,include_data=False)
 assert (tree/'scripts/mtc_portable.py').is_file()
 assert not (tree/'data/dfm7_special_sources').is_symlink()
 assert not (tree/'data/dfm8_special_sources').is_symlink()
