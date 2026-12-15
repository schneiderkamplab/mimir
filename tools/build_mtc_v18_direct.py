"""Build MTC v1.8 directly from verified MTC v1.5 plus pinned HF additions.

One resumable command; fused historical shuffles, no full intermediate corpora.
"""
import argparse,json,os,sys,fcntl,subprocess,hashlib,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor,as_completed
sys.path.insert(0,str(Path(__file__).resolve().parent))
import build_mtc_v1_direct as common
import mtc_v18_pipeline as pipe
from mtc_v18_workers import initialize,tokenize,join_task
from mtc_direct_workers import write_json,digest,module
ROOT=common.REPO;V=ROOT/'MTCv1.8';W=ROOT/'builds/MTCv1.8-direct';BASE=ROOT/'builds/MTCv1.5-direct'
load=pipe.load

def status(stage,**kw):write_json(W/'status.json',dict(stage=stage,updated=time.time(),**kw))
def command(argv,log):
 log.parent.mkdir(parents=True,exist_ok=True)
 with log.open('a') as f:subprocess.run(list(map(str,argv)),cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)

def ensure_base(args):
 argv=[sys.executable,ROOT/'tools/build_mtc_v15_direct.py','build','--workers',str(args.workers)]
 if args.agreement_root:argv.extend(['--agreement-root',args.agreement_root])
 if args.tokenizer:argv.extend(['--tokenizer',args.tokenizer])
 command(argv,W/'logs/base.log')
 receipt=load(BASE/'verified.json')
 if receipt.get('status')!='matched' or receipt.get('verified_files')!=41:raise ValueError('MTC v1.5 base is not exactly verified')
 for p in (BASE/'sampled/tokens.npy',BASE/'tokenized/tokenizer_info.json'):
  if not p.exists():raise ValueError('Missing verified base cache')
 return BASE/'runtime/tokenizers/gemma4/resolved/tokenizer.json'

def build(args, *, replay=None):
 W.mkdir(exist_ok=True)
 with (W/'runner.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   m=load(V/'direct-source-manifest.json')
   for name,sha in m['code_sha256'].items():
    if digest(V/'code'/name)!=sha:raise ValueError('Frozen code changed: '+name)
   if (W/'verified.json').exists():
    prior=load(W/'verified.json')
    if prior.get('status')!='matched' or prior.get('verified_files')!=13 or prior['baseline']!=digest(V/'expected_dfm15.json') or prior['signature']['manifest']!=digest(V/'direct-source-manifest.json'):raise ValueError('Verified receipt does not match frozen recipe')
    status('complete',status='matched');print('MTC v1.8 already verified');return
   status('base');token=ensure_base(args) if replay is None else replay.base(args,BASE)
   signature=dict(manifest=digest(V/'direct-source-manifest.json'),base_receipt=digest(BASE/('verified.json' if replay is None else 'replay.json')),tokenizer=digest(token),software={p.name:digest(p) for p in (Path(__file__),ROOT/'tools/mtc_v18_pipeline.py',ROOT/'tools/mtc_v18_workers.py')})
   if (W/'run.json').exists() and load(W/'run.json')!=signature:raise ValueError('Recipe/software changed; preserve prior receipts before migration')
   write_json(W/'run.json',signature);fingerprint=common.fingerprint(signature)
   if (W/'verified.json').exists():print('MTC v1.8 already verified');return
   status('acquire');common.WORK=W
   hints=load(W/'cache-hints.json') if (W/'cache-hints.json').exists() else {};inputs={}
   with ThreadPoolExecutor(max_workers=min(32,args.workers)) as pool:
    futures=[pool.submit(common.acquire_one,(k,s,hints.get(k),None)) for k,s in m['sources'].items()]
    for i,f in enumerate(as_completed(futures),1):
     k,p=f.result();inputs[k]=p
     if i%100==0 or i==len(futures):status('acquire',completed=i,total=len(futures));print('Inputs',i,'/',len(futures),flush=True)
   status('materialize')
   material_jobs=[(int(v),c,inputs,l['packages']) for v,l in m['layers'].items() for c in l['components']]
   with pipe.pool(min(32,args.workers)) as pool:
    for i,f in enumerate(as_completed([pool.submit(pipe.materialize,j) for j in material_jobs]),1):
     name=f.result()
     if i%10==0 or i==len(material_jobs):status('materialize',completed=i,total=len(material_jobs),last=name)
   status('partition');jobs=[];groups={}
   partition_jobs=[(int(v),c,n,fingerprint) for v,l in m['layers'].items() for c in l['components'] for n in c['tasks']]
   with pipe.pool(min(32,args.workers)) as pool:
    for i,f in enumerate(as_completed([pool.submit(pipe.partition,j) for j in partition_jobs]),1):
     v,name,parts=f.result();groups[(v,name)]=[p['output'] for p in parts];jobs.extend(parts)
     if i%100==0 or i==len(partition_jobs):status('partition',completed=i,total=len(partition_jobs))
   jobs.sort(key=lambda j:Path(j['source']).stat().st_size,reverse=True)
   write_json(W/'tokenization-plan.json',dict(jobs=jobs))
   status('tokenize',completed=0,total=len(jobs),workers=args.workers)
   with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize,initargs=({'dfm11':str(V/'code/adapter.py')},token,{'dfm11':V/'code/template.jinja'})) as pool:
    for i,f in enumerate(as_completed([pool.submit(tokenize,j) for j in jobs]),1):
     result=f.result()
     if i%25==0 or i>len(jobs)-args.workers:status('tokenize',completed=i,total=len(jobs),workers=args.workers,last=result)
   status('assemble-tasks')
   with ThreadPoolExecutor(max_workers=min(16,args.workers)) as pool:list(pool.map(join_task,[(n,p,W/f'layer{v}/tokenized'/n,fingerprint) for (v,n),p in sorted(groups.items())]))
   # Only additions are sampled. Their three shuffles are composed directly below.
   layers=[BASE/'sampled']
   for v,l in m['layers'].items():
    w=W/f'layer{v}';tree=w/'sampling-tree';tree.mkdir(exist_ok=True)
    for c in l['components']:
     for i,n in enumerate(c['tasks']):pipe.link(w/'tokenized'/n,tree/(c['name']+f'__part-{i:06d}' if v=='14' else n))
    write_json(tree/'tokenizer_info.json',m['tokenizer_info']);write_json(w/'prefix.json',[dict(prefix=c['name']+'__',repeat=c['repeat'],long_context='drop') for c in l['components']])
    if not (w/'sample-complete.json').exists():
     status('sample-additions',layer=v)
     command([sys.executable,V/'code/sampler.py',f'tokenized_path={tree}',f'output_path={w/"sampled_additions"}',f'prefix_config_path={w/"prefix.json"}','epochs=3','seed=0',f'concat_workers={min(32,args.workers)}','skip_unmatched=true','default_long_context=drop','context_size=4097','min_resp_length=1'],w/'sample.log')
     write_json(w/'sample-complete.json',dict(signature=fingerprint))
    layers.append(w/'sampled_additions')
   import numpy as np
   status('repair-plan');targets={e['name']:e for e in m['repairs']};entries=[];offset=0
   for tree in (BASE/'tokenized',W/'layer12/tokenized'):
    for path in sorted(tree.iterdir()):
     if not path.is_dir():continue
     n=len(np.load(path/'tokens.npy',mmap_mode='r'))
     if path.name in targets:
      e=targets[path.name]
      if (offset,n)!=(e['offset'],e['tokens']):raise ValueError('Repair source offset/length differs: '+path.name)
      entries.append(dict(e,path=str(path.resolve())))
     offset+=n
   if len(entries)!=len(targets):raise ValueError('Missing repair source')
   repair_jobs=[];repair_groups={}
   for e in entries:
    n=len(np.load(Path(e['path'])/'inst_start.npy',mmap_mode='r'));parts=[]
    for i,start in enumerate(range(0,n,2000)):
     out=W/'repair-parts'/e['name']/f'{i:06d}';parts.append(str(out));repair_jobs.append((e,start,min(start+2000,n),str(out)))
    repair_groups[e['name']]=parts
   status('repair',completed=0,total=len(repair_jobs),workers=args.workers)
   with ProcessPoolExecutor(max_workers=args.workers,initializer=pipe.repair_init,initargs=(token,)) as pool:
    for i,f in enumerate(as_completed([pool.submit(pipe.repair_chunk,j) for j in repair_jobs]),1):
     f.result()
     if i%25==0 or i>len(repair_jobs)-args.workers:status('repair',completed=i,total=len(repair_jobs))
   with ThreadPoolExecutor(max_workers=min(16,args.workers)) as pool:entries=list(pool.map(pipe.join_repair,[(e,repair_groups[e['name']],fingerprint) for e in entries]))
   native=module(V/'code/native_reasoning.py','native18_template');text=(V/'code/template.jinja').read_text();old="thinking_text and loop.index0 > ns_turn.last_user_idx and message.get('tool_calls')";new="thinking_text and loop.index0 > ns_turn.last_user_idx and (message.get('tool_calls') or (enable_thinking is defined and enable_thinking))"
   if text.count(old)!=1:raise ValueError('Native template precondition changed')
   (W/'native-template.jinja').write_text(text.replace(old,new));write_json(W/'repairs.json',dict(mode='native_thinking_and_direct_v2',parts=entries))
   status('assemble-backing');offsets,entries=pipe.assemble_tokens(layers,entries,args.workers)
   status('assemble-epochs')
   with pipe.pool(min(3,args.workers)) as pool:reports=list(pool.map(pipe.assemble_epoch,[(i,[str(p) for p in layers],entries,offsets) for i in range(3)]))
   metadata=load(BASE/'sampled/metadata.json');metadata['total_length']=round(sum(r['tokens'] for r in reports)/3);metadata['tokenizer_info']['chat_template_path']='MTCv1.8/code/native-template.jinja';metadata['reasoning_policy']=dict(mode='per_example_native_thinking_or_direct',scope='listed repaired sources; inherited rows unchanged',receipt='provenance/mtcv18-repairs.json');write_json(W/'sampled/metadata.json',metadata)
   if replay:
    write_json(W/'replay.json',signature)
    return
   status('compare');expected=load(V/'expected_dfm15.json')
   if len(expected['files'])!=13 or not expected['metadata']:raise ValueError('Reference baseline incomplete')
   sys.path.insert(0,str(ROOT/'MTCv1'))
   from scripts.mtc_portable import compare_file,metadata as portable
   for i,(name,spec) in enumerate(expected['files'].items(),1):
    compare_file(W/'sampled'/name,expected=spec);status('compare',completed=i,total=13,last=name);print('Matched',i,'/13',name,flush=True)
   if portable(metadata)!=expected['metadata']:raise ValueError('Portable metadata differs')
   sys.path.insert(0,str(ROOT/'src'));summary=pipe.validate_corpus(W/'sampled',expected_epochs=3);summary.pop('path',None)
   receipt=dict(status='matched',target=m['target'],verified_files=13,summary=summary,signature=signature,baseline=digest(V/'expected_dfm15.json'),base_policy='verified Mimir MTC v1.5 cache; rebuild on cache miss',input_policy='pinned HF plus inherited DBC/Lex.dk')
   write_json(W/'verified.json',receipt);write_json(ROOT/'provenance/mtcv18-direct-rebuild.json',receipt);write_json(ROOT/'provenance/mtcv18-repairs.json',dict(mode='native_thinking_and_direct_v2',parts=[{k:v for k,v in e.items() if k!='path'} for e in entries]));status('complete',status='matched')
  except BaseException as e:
   previous=load(W/'status.json') if (W/'status.json').exists() else {};status(previous.get('stage','unknown'),status='blocked',error=str(e));raise

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('build','status'),default='build',nargs='?');p.add_argument('--agreement-root',type=Path);p.add_argument('--tokenizer');p.add_argument('--workers',type=int,default=128);args=p.parse_args()
 if args.action=='status':print(json.dumps(load(W/'status.json'),indent=2));return
 if args.workers<1:p.error('workers must be positive')
 python=common.legacy.ensure_env()
 if Path(sys.executable).resolve()!=Path(python).resolve():os.execve(str(python),[str(python),str(Path(__file__).resolve()),*sys.argv[1:]],{**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false','PYTHONHASHSEED':'2'})
 build(args)
if __name__=='__main__':main()
