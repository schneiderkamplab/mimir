import json,sys,gzip
from pathlib import Path
import numpy as np
ROOT=Path(__file__).parents[1];sys.path.insert(0,str(ROOT/'tools'))
import mtc_v18_pipeline as p
from mtc_direct_workers import module

def make_epoch(root,starts):
 root.mkdir(parents=True)
 for k in p.FIELDS:
  values=np.asarray(starts,dtype=np.uint64)+(1 if k=='resp_start' else 0) if k.endswith('_start') else np.ones(len(starts),dtype=np.uint64)
  np.save(root/(k+'.npy'),values)

def test_fused_assembly_matches_frozen_sequential_merges(tmp_path,monkeypatch):
 monkeypatch.setattr(p,'WORK',tmp_path/'work')
 lengths=[7,3,0,5];token_offsets=[0,100,150,200];layers=[]
 reference=module(ROOT/'MTCv1.8/code/reference_merge.py','reference_merge')
 for i,n in enumerate(lengths):
  root=tmp_path/f'layer{i}';make_epoch(root/'epoch_0',list(range(0,n*2,2)));layers.append(str(root))
 current=Path(layers[0])/'epoch_0'
 for i in range(1,4):
  dest=tmp_path/f'merge{i}';reference.merge_epoch(current,Path(layers[i])/'epoch_0',dest,token_offsets[i],0);current=dest
 result=p.assemble_epoch((0,layers,[],token_offsets))
 assert result['rows']==sum(lengths)
 for k in p.FIELDS:assert (current/(k+'.npy')).read_bytes()==(p.WORK/'sampled/epoch_0'/(k+'.npy')).read_bytes()

def test_repair_redirects_and_quarantines_without_reshuffling(tmp_path,monkeypatch):
 monkeypatch.setattr(p,'WORK',tmp_path/'work')
 base=tmp_path/'base';make_epoch(base/'epoch_0',[0,2,4])
 before=tmp_path/'before';make_epoch(before,[0,2])
 after=p.WORK/'repaired/task';make_epoch(after,[0,0]);np.save(after/'valid.npy',np.array([0,2],dtype=np.uint8))
 for k in ('inst_len','resp_len'):np.save(after/(k+'.npy'),np.array([0,1],dtype=np.uint64))
 entry=dict(name='task',path=str(before),offset=0,tokens=4,new_offset=100)
 result=p.assemble_epoch((0,[str(base)],[entry],[0]))
 assert result['rows']==2 and result['dropped']==1
 assert np.load(p.WORK/'sampled/epoch_0/inst_start.npy').tolist()==[100,4]

def test_partition_gzip_keeps_order_and_small_jobs(tmp_path,monkeypatch):
 monkeypatch.setattr(p,'WORK',tmp_path)
 name='component__train.jsonl.gz';source=tmp_path/'layer12/inputs/component/train.jsonl.gz';source.parent.mkdir(parents=True)
 with gzip.open(source,'wt') as f:
  for i in range(4001):f.write(json.dumps({'instruction':str(i),'response':'æøå 日本語'})+'\n')
 v,n,jobs=p.partition((12,dict(name='component',cap=4096),name,'frozen'))
 assert len(jobs)==3 and all(j['max_seq_len']==4096 for j in jobs)
 assert [json.loads(line)['instruction'] for j in jobs for line in Path(j['source']).read_text().splitlines()]==[str(i) for i in range(4001)]

def test_manifest_portability_and_inventory():
 m=json.loads((ROOT/'MTCv1.8/direct-source-manifest.json').read_text())
 assert '/work/' not in json.dumps(m)
 assert m['target']=='MTCv1.8 = DFM15' and m['epochs']==3
 assert len(m['sources'])==15389 and len(m['repairs'])==83
 assert sum(len(c['tasks']) for l in m['layers'].values() for c in l['components'])==22622
 assert len({e['name'] for e in m['repairs']})==83
 for source in m['sources'].values():assert len(source['revision'])==40 and len(source['sha256'])==64


def test_portable_repo_id_reaches_frozen_materializers(tmp_path,monkeypatch):
 monkeypatch.setattr(p,'WORK',tmp_path/'build')
 raw=tmp_path/'source.jsonl';raw.write_text(json.dumps({'messages':[{'role':'user','content':'question'},{'role':'assistant','content':'answer'}]})+'\n')
 for version in (13,14):
  name='example'+str(version);task=name+'__part-000000.jsonl'
  component=dict(name=name,repo_id='example/repository',files=['data/train.jsonl'],cap=4096,part_rows=5000 if version==13 else None,tasks=[task])
  p.materialize((version,component,{'input':str(raw)},{'example/repository':{'files':{'data/train.jsonl':'input'}}}))
  result=tmp_path/'build'/f'layer{version}'/'inputs-capped'/task
  assert json.loads(result.read_text())['messages'][1]['content']=='answer'


def test_backing_matches_signed_historical_format(tmp_path,monkeypatch):
 monkeypatch.setattr(p,'WORK',tmp_path/'work');p.WORK.mkdir()
 layer=tmp_path/'layer';layer.mkdir()
 np.save(layer/'tokens.npy',np.array([0,1,262143],dtype=np.uint32))
 p.assemble_tokens([layer],[],2)
 expected=tmp_path/'expected.npy';np.save(expected,np.array([0,1,262143],dtype=np.int32))
 assert (p.WORK/'sampled/tokens.npy').read_bytes()==expected.read_bytes()


def test_native_policy_corpus_validation(tmp_path):
 import pytest
 sys.path.insert(0,str(ROOT/'src'))
 make_epoch(tmp_path/'epoch_0',[0])
 np.save(tmp_path/'tokens.npy',np.array([1,2],dtype=np.int32))
 metadata=dict(tokenizer_info=dict(vocab_size=10),vocab_size=None,max_seq_len=4097,total_length=2,
  reasoning_policy=dict(mode='per_example_native_thinking_or_direct',scope='listed repaired sources; inherited rows unchanged',receipt='provenance/mtcv18-repairs.json'))
 path=tmp_path/'metadata.json';path.write_text(json.dumps(metadata))
 assert p.validate_corpus(tmp_path,expected_epochs=1)['rows']==1
 metadata['reasoning_policy']['mode']='incorrect';path.write_text(json.dumps(metadata))
 with pytest.raises(ValueError,match='reasoning policy'):p.validate_corpus(tmp_path,expected_epochs=1)


def test_verified_build_does_not_restart_dependencies(tmp_path,monkeypatch):
 import build_mtc_v18_direct as build
 from types import SimpleNamespace
 import pytest
 monkeypatch.setattr(build,'W',tmp_path)
 receipt=json.loads((ROOT/'provenance/mtcv18-direct-rebuild.json').read_text())
 (tmp_path/'verified.json').write_text(json.dumps(receipt))
 monkeypatch.setattr(build,'ensure_base',lambda _:pytest.fail('verified build restarted base'))
 build.build(SimpleNamespace())
 assert json.loads((tmp_path/'status.json').read_text())['status']=='matched'
 receipt['baseline']='incorrect';(tmp_path/'verified.json').write_text(json.dumps(receipt))
 with pytest.raises(ValueError,match='frozen recipe'):build.build(SimpleNamespace())
