"""Build MTC v1.5 (DFM11) directly, with CPU-parallel sources and tokenization."""
import argparse,fcntl,json,os,sys,shutil,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor,as_completed
sys.path.insert(0,str(Path(__file__).resolve().parent))
import build_mtc_v1_direct as base
import mtc_v15_sources as sources
from mtc_v15_workers import initialize,tokenize,join_task,write_json,digest
ROOT=base.REPO;VENDOR=ROOT/'MTCv1.5';WORK=ROOT/'builds/MTCv1.5-direct'
load=base.load

def setup(args,m):
 base.WORK=WORK;base.RUNTIME=WORK/'runtime'
 # Preserve original agreement data; create only a local input view.
 if not base.RUNTIME.exists():
  original=args.agreement_root
  if original is None:original=Path(load(ROOT/'builds/MTCv1/materialize-receipt.json')['agreement_root'])
  view=WORK/'agreements';view.mkdir(exist_ok=True)
  for family in ('dbc','lexdk'):
   dest=view/family;dest.mkdir(exist_ok=True)
   for p in (original/family).iterdir():sources.link(p,dest/p.name)
  hints=load(WORK/'cache-hints.json') if (WORK/'cache-hints.json').exists() else {}
  for k,s in m['sources'].items():
   if s['kind']=='agreement' and s['file'].startswith('dbc/repaired/'):
    p=original/s['file']
    if not p.exists() and hints.get(k):p=Path(hints[k])
    if not p.exists():raise ValueError('Missing agreement input '+s['file'])
    sources.link(p,view/s['file'])
  args.agreement_root=view
 else:args.agreement_root=None
 original=load(ROOT/'MTCv1/direct-source-manifest.json')
 adapters,token,template,signature=base.setup(args,original)
 templates={k:str(template) for k in adapters}
 for key in ('dfm9','dfm10','native10','dfm11'):
  adapters[key]=str(VENDOR/'code'/('native10.py' if key=='native10' else 'adapter'+key[3:]+'.py'))
  templates[key]=str(VENDOR/'code'/('template10.jinja' if key=='native10' else 'template'+key[3:]+'.jinja'))
 if digest(VENDOR/'expected_dfm11.json')!=m['expected_output_sha256']:raise ValueError('DFM11 baseline changed')
 if digest(VENDOR/'code/prefix.yaml')!=m['prefix_sha256']:raise ValueError('DFM11 sampling policy changed')
 for name,sha in m['code_sha256'].items():
  if digest(VENDOR/'code'/name)!=sha:raise ValueError('Frozen code changed: '+name)
 signature.update(direct_manifest=digest(VENDOR/'direct-source-manifest.json'),baseline=digest(VENDOR/'expected_dfm11.json'),extra_code=m['code_sha256'],v15_software={p.name:digest(p) for p in (Path(__file__),ROOT/'tools/mtc_v15_sources.py',ROOT/'tools/mtc_v15_workers.py')})
 receipt=WORK/'v15-run.json'
 if receipt.exists() and load(receipt)!=signature:raise ValueError('Direct v1.5 recipe/software changed')
 write_json(receipt,signature)
 return adapters,token,templates,signature

def plan(m,inputs,converted,extra,signature,workers):
 jobs=[];groups={};items=[];lookup={t['name']:t for t in m['tasks']};fingerprint=base.fingerprint(signature)
 for t in m['tasks']:
  if 'extra' in t:
   if t.get('members'):
    for i,rel in enumerate(t['members']):items.append((dict(t,name=t['name']+f'.member-{i:03d}'),extra[t['extra']]/rel,fingerprint))
   else:items.append((t,extra[t['extra']]/t['file'],fingerprint))
  else:
   p=inputs[t['source']] if 'source' in t else str(Path(converted[t['transform']])/t['file']);items.append((t,p,fingerprint))
 with ThreadPoolExecutor(max_workers=min(16,workers)) as pool:
  results=list(pool.map(base.partition_task,items))
 for name,parts in sorted(results):
  original=name.split('.member-')[0];t=lookup[original]
  for part in parts:
   for key in ('max_seq_len','preserve_first_user'):
    if key in t and t['adapter'] in ('native10','dfm11'):part[key]=t[key]
  groups.setdefault(original,[]).extend(p['output'] for p in parts);jobs.extend(parts)
 jobs.sort(key=lambda j:Path(j['source']).stat().st_size,reverse=True)
 write_json(WORK/'tokenization-plan.json',dict(jobs=jobs,groups=groups))
 return jobs,groups

def build(args, *, replay=None):
 WORK.mkdir(exist_ok=True)
 with (WORK/'runner.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  base.WORK=WORK
  try:
   m=load(VENDOR/'direct-source-manifest.json');expected=load(VENDOR/'expected_dfm11.json')
   if replay:
    replay.prepare(m,WORK)
   if len(expected['files'])!=41 or not expected['metadata']:raise ValueError('Baseline freeze incomplete')
   if (WORK/'verified.json').exists():
    prior=load(WORK/'verified.json')
    if prior.get('status')!='matched' or prior.get('verified_files')!=41 or prior['signature']['baseline']!=digest(VENDOR/'expected_dfm11.json') or prior['signature']['direct_manifest']!=digest(VENDOR/'direct-source-manifest.json'):raise ValueError('Verified receipt does not match frozen recipe')
    base.status_update('complete',status='matched');print('MTC v1.5 already verified');return
   base.status_update('setup');adapters,token,templates,signature=setup(args,m)
   base.status_update('acquire');inputs=base.acquire(m,args.workers)
   base.status_update('convert-inherited');converted=base.convert(m,inputs,args.workers)
   base.status_update('convert-additions')
   # Independent generations convert concurrently; per-source pools do the CPU work.
   with sources.source_pool(3) as pool:
    jobs={'dfm9':pool.submit(sources.prepare9,m['extra']['dfm9'],inputs,token,args.workers),'dfm10':pool.submit(sources.prepare10,m['extra']['dfm10'],inputs,args.workers),'dfm11':pool.submit(sources.prepare11,m['extra']['dfm11'],inputs)}
    extra={k:f.result() for k,f in jobs.items()}
   base.status_update('partition');jobs,groups=plan(m,inputs,converted,extra,signature,args.workers)
   base.status_update('tokenize',completed=0,total=len(jobs),workers=args.workers)
   with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize,initargs=(adapters,token,templates)) as pool:
    for i,f in enumerate(as_completed([pool.submit(tokenize,j) for j in jobs]),1):
     result=f.result()
     if i%25==0 or i==len(jobs):base.status_update('tokenize',completed=i,total=len(jobs),workers=args.workers,last=result);print(f'Tokenization {i}/{len(jobs)}',flush=True)
   base.status_update('assemble')
   with ThreadPoolExecutor(max_workers=min(16,args.workers)) as pool:list(pool.map(join_task,[(n,p,WORK/'tokenized'/n,base.fingerprint(signature)) for n,p in sorted(groups.items())]))
   if replay:
    replay.fill_slots(WORK/'tokenized')
    m['tasks'].extend(dict(name=name) for name in replay.slots)
   write_json(WORK/'tokenized/tokenizer_info.json',m['tokenizer_info'])
   if {p.name for p in (WORK/'tokenized').iterdir() if p.is_dir()}!={t['name'] for t in m['tasks']}:raise ValueError('Task inventory mismatch')
   sample=WORK/'sampled'
   if not (WORK/'sample-complete.json').exists():
    base.status_update('sample');base.command([sys.executable,VENDOR/'code/sampler.py',f'tokenized_path={WORK/"tokenized"}',f'output_path={sample}',f'prefix_config_path={VENDOR/"code/prefix.yaml"}','epochs=10','seed=0',f'concat_workers={min(32,args.workers)}'],WORK/'logs/sample.log');write_json(WORK/'sample-complete.json',signature)
   if replay:
    write_json(WORK/'replay.json',dict(signature=signature,slots=replay.slots))
    return
   base.status_update('compare')
   from scripts.mtc_portable import compare_file,metadata
   for i,(name,spec) in enumerate(expected['files'].items(),1):
    compare_file(sample/name,expected=spec);base.status_update('compare',completed=i,total=41,last=name);print('Matched',i,'/41',name,flush=True)
   if metadata(load(sample/'metadata.json'))!=expected['metadata']:raise ValueError('Metadata mismatch')
   sys.path.insert(0,str(ROOT/'src'));summary=base.legacy.validate_corpus(sample,expected_epochs=10);summary.pop('path',None)
   receipt=dict(status='matched',target=m['target'],verified_files=41,signature=signature,summary=summary,input_policy='pinned HF plus DBC/Lex.dk; no historical token arrays',tasks=len(groups))
   write_json(WORK/'verified.json',receipt);write_json(ROOT/'provenance/mtcv15-direct-rebuild.json',receipt);base.status_update('complete',status='matched')
  except BaseException as e:
   prior=load(WORK/'status.json') if (WORK/'status.json').exists() else {};base.status_update(prior.get('stage','setup'),status='blocked',error=str(e));raise

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('build','status'),default='build',nargs='?');p.add_argument('--agreement-root',type=Path);p.add_argument('--tokenizer');p.add_argument('--workers',type=int,default=128);args=p.parse_args()
 if args.action=='status':print(json.dumps(load(WORK/'status.json'),indent=2));return
 if args.workers<1:p.error('workers must be positive')
 python=base.legacy.ensure_env()
 if Path(sys.executable).resolve()!=Path(python).resolve():os.execve(str(python),[str(python),str(Path(__file__).resolve()),*sys.argv[1:]],{**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false','PYTHONHASHSEED':'2'})
 build(args)
if __name__=='__main__':main()
