import json,sys
from pathlib import Path
import pytest
import pyarrow as pa
import pyarrow.parquet as pq
ROOT=Path(__file__).parents[1];sys.path.insert(0,str(ROOT/'tools'))
import mtc_v15_sources as sources
import mtc_v15_workers as workers

def test_target_message_index_is_preserved(tmp_path):
 p=tmp_path/'native.parquet'
 pq.write_table(pa.Table.from_pylist([dict(messages=[dict(role='user',content='x'),dict(role='assistant',content='a'),dict(role='assistant',content='b')],target_message_index=2)]),p)
 class Adapter:
  @staticmethod
  def examples_from_messages(messages,tools,target_message_index=None):yield target_message_index
 assert list(workers.parquet_examples(Adapter,p))==[2]

def test_dolci_restores_only_mapping_order():
 published={'b':{'z':1,'a':2},'a':[{'d':3,'c':4}]};raw={'a':[{'c':99,'d':99}],'b':{'a':99,'z':99}}
 result=sources.restore_order(published,raw)
 assert result==published and list(result)==['a','b'] and list(result['b'])==['a','z']
 assert list(result['a'][0])==['c','d']
 with pytest.raises(ValueError):sources.restore_order(published,{'b':{}})

def test_frozen_inventory_and_context_policies():
 m=json.loads((ROOT/'MTCv1.5/direct-source-manifest.json').read_text());tasks=m['tasks']
 assert len(tasks)==len({t['name'] for t in tasks})==16023
 assert m['epochs']==10
 assert m['expected_output_sha256']==workers.digest(ROOT/'MTCv1.5/expected_dfm11.json')
 assert m['prefix_sha256']==workers.digest(ROOT/'MTCv1.5/code/prefix.yaml')
 assert '/work/' not in json.dumps(m)
 native=[t for t in tasks if t['adapter']=='native10']
 assert any(t.get('preserve_first_user') is True and t['max_seq_len']==4096 for t in native)
 assert any(t.get('max_seq_len') is None and 'swe' in t['name'] for t in native)
 assert all(t['max_seq_len']==4096 for t in tasks if t['adapter']=='dfm11')
 for s in m['sources'].values():
  assert s['size']>=0 and len(s['sha256'])==64
  assert s['kind']=='agreement' or len(s['revision'])==40

def test_real_native_renderer_shard_equivalence(tmp_path):
 from tokenizers import Tokenizer,models,pre_tokenizers
 import numpy as np
 tok=Tokenizer(models.WordLevel({'[UNK]':0,'a':1,'b':2,'user':3,'assistant':4},unk_token='[UNK]'));tok.pre_tokenizer=pre_tokenizers.Whitespace()
 token=tmp_path/'tokenizer.json';tok.save(str(token))
 template=tmp_path/'template.jinja';template.write_text('{% for m in messages %}{{m.role}} {{m.content}} {% endfor %}')
 workers.initialize({'native10':str(ROOT/'MTCv1.5/code/native10.py')},token,{'native10':template})
 p=tmp_path/'rows.parquet';pq.write_table(pa.Table.from_pylist([dict(messages=[dict(role='user',content='a'),dict(role='assistant',content='b'),dict(role='user',content='a'),dict(role='assistant',content='a')],target_message_index=3)]*4),p,row_group_size=2)
 base=dict(task='native',adapter='native10',source=str(p),fingerprint='test',max_seq_len=4096,preserve_first_user=True)
 whole=tmp_path/'whole';workers.tokenize(dict(base,part=0,output=str(whole)))
 parts=[]
 for i in range(2):
  out=tmp_path/f'part{i}';parts.append(out);workers.tokenize(dict(base,part=i,output=str(out),row_groups=[i]))
 joined=tmp_path/'joined';workers.join_task(('native',parts,joined,'test'))
 assert len(np.load(whole/'inst_len.npy'))==4
 for name in workers.DTYPES:assert (whole/(name+'.npy')).read_bytes()==(joined/(name+'.npy')).read_bytes()

def test_parallel_export_unpack_preserves_source_order(tmp_path,monkeypatch):
 import gzip
 monkeypatch.setattr(sources,'WORK',tmp_path/'build')
 inputs={};files={}
 for i in range(32):
  p=tmp_path/f'{i}.gz'
  with gzip.open(p,'wt') as f:f.write(json.dumps(dict(source=dict(source_file='original.jsonl',source_row=i+1),messages=[dict(role='user',content=str(i))],metadata=dict(sequence=i)))+'\n')
  inputs[str(i)]=str(p);files[f'data/train-{i:05d}.jsonl.gz']=str(i)
 manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps(dict(rows=32)))
 inputs['manifest']=str(manifest);files['metadata/manifest.json']='manifest'
 _,records=sources.unpack10(('example/repo',dict(files=files),inputs))
 r=records['original.jsonl']
 assert r['rows']==32 and r['first']==1 and r['last']==32
 assert [json.loads(line)['sequence'] for line in Path(r['path']).read_text().splitlines()]==list(range(32))


def test_declared_empty_parquet_is_readable(tmp_path,monkeypatch):
 monkeypatch.setattr(sources,'WORK',tmp_path)
 task=dict(task='empty.parquet',component='code_meta_reasoning_repaired',native=False,input=dict(empty_task=True))
 sources.materialize10((task,{}, {},tmp_path))
 p=tmp_path/'extra/dfm10/payloads/empty.parquet'
 table=pq.read_table(p)
 assert table.num_rows==0 and table.column_names==['condition','instruction','response']
 assert list(workers.parquet_examples(None,p))==[]


def test_dfm9_extension_sources_are_converted(tmp_path,monkeypatch):
 monkeypatch.setattr(sources,'WORK',tmp_path/'build')
 for name,table,expected in [
  ('croco_munin_da_50k',pa.table({'prompt':['question'],'chosen':['answer']}),'croco_munin_da_sft/data/croco_munin_da_50k.parquet'),
  ('multilingual_gsm_symbolic',pa.table({'question':['q','x'],'answer':['a','y'],'language':['dan','eng']}),'gsm_symbolic_da/data/gsm_symbolic_da.parquet')]:
  raw=tmp_path/(name+'.parquet');pq.write_table(table,raw)
  sources.convert9((name,dict(files={'data/train.parquet':'input'}),{'input':str(raw)},None))
  result=pq.read_table(tmp_path/'build/extra/dfm9/converted'/expected)
  assert result.num_rows==1

def test_agentless_conversion_is_not_omitted(tmp_path,monkeypatch):
 from tokenizers import Tokenizer,models,pre_tokenizers
 monkeypatch.setattr(sources,'WORK',tmp_path)
 tok=Tokenizer(models.WordLevel({'[UNK]':0,'question':1,'answer':2},unk_token='[UNK]'));tok.pre_tokenizer=pre_tokenizers.Whitespace()
 token=tmp_path/'tokenizer.json';tok.save(str(token))
 out=tmp_path/'extra/dfm9';raw=out/'raw/nemotron_swe/data/agentless.jsonl';raw.parent.mkdir(parents=True)
 raw.write_text(json.dumps({'messages':[{'role':'user','content':'question'},{'role':'assistant','content':'answer'}]})+'\n')
 sources.ensure_agentless(out,token)
 assert pq.read_table(out/'converted/nemotron_swe_windowed/data/agentless.parquet').num_rows==1
 assert (out/'agentless.done.json').exists()


def test_verified_build_does_not_repeat_setup(tmp_path,monkeypatch):
 import build_mtc_v15_direct as build
 import json,pytest
 from types import SimpleNamespace
 monkeypatch.setattr(build,'WORK',tmp_path)
 monkeypatch.setattr(build.base,'WORK',tmp_path)
 receipt=json.loads((build.ROOT/'provenance/mtcv15-direct-rebuild.json').read_text())
 (tmp_path/'verified.json').write_text(json.dumps(receipt))
 monkeypatch.setattr(build,'setup',lambda *_:pytest.fail('verified build repeated setup'))
 build.build(SimpleNamespace())
 assert json.loads((tmp_path/'status.json').read_text())['status']=='matched'
 receipt['signature']['baseline']='incorrect';(tmp_path/'verified.json').write_text(json.dumps(receipt))
 with pytest.raises(ValueError,match='frozen recipe'):build.build(SimpleNamespace())
