"""Portable source transformations for the direct MTC v1.5 workflow."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from collections import Counter,OrderedDict
from itertools import zip_longest
import gzip,json,shutil,subprocess,sys,os,multiprocessing
from mtc_direct_workers import module,write_json,digest
ROOT=Path(__file__).resolve().parents[1];CODE=ROOT/'MTCv1.5/code';WORK=ROOT/'builds/MTCv1.5-direct'
def _initialize_root(path):
 global WORK
 WORK=Path(path)
def source_pool(workers):
 return ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),initializer=_initialize_root,initargs=(str(WORK),))

def link(src,dst):
 dst=Path(dst);dst.parent.mkdir(parents=True,exist_ok=True)
 if not dst.exists():dst.symlink_to(Path(src).resolve())
def stage(files,inputs,root):
 for rel,key in files.items():link(inputs[key],root/rel)
def run(argv,log):
 log.parent.mkdir(parents=True,exist_ok=True)
 with log.open('a') as f:subprocess.run(list(map(str,argv)),check=True,stdout=f,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONHASHSEED':'2'})
def swe_piece(job):
 source,token,code=job;output=Path(source).with_suffix('.converted.jsonl');receipt=output.with_suffix('.done')
 if receipt.exists():return str(output)
 from tokenizers import Tokenizer
 tok=Tokenizer.from_file(token)
 class Codec:
  def encode(self,text,add_special_tokens=False):return tok.encode(text,add_special_tokens=add_special_tokens).ids
  def decode(self,ids):return tok.decode(ids,skip_special_tokens=False)
 mod=module(Path(code),'swe_piece_converter');mod.convert_swe_windowed(Codec(),Path(source),output)
 receipt.write_text('complete');return str(output)

def convert9(item):
 name,pack,inputs,token=item;out=WORK/'extra/dfm9';raw=out/'raw';converted=out/'converted'
 if (out/(name+'.done.json')).exists():return
 stage(pack['files'],inputs,raw/name)
 if name in ('croco_munin_da_50k','multilingual_gsm_symbolic'):
  mod=module(CODE/'convert_dfm9_extension.py','extension_'+name)
  mod.DOWNLOADS=raw;mod.CONVERTED=converted
  # Acquisition already verified every file against the immutable source lock.
  (raw/name/'.complete').touch()
  getattr(mod,'convert_croco_munin' if name=='croco_munin_da_50k' else 'convert_gsm_symbolic_da')()
 elif name=='nemotron_swe':
  # Frozen converter uses only encode/decode; use exactly the resolved HF tokenizer.
  # Avoid an unused Transformers import and host-local from_pretrained call.
  path=out/'swe_converter.py';path.write_text((CODE/'convert_nemotron_swe_windowed.py').read_text().replace('from transformers import AutoTokenizer',''))
  mod=module(path,'swe_conversion')
  from tokenizers import Tokenizer
  tokenizer=Tokenizer.from_file(str(token))
  class Codec:
   def encode(self,text,add_special_tokens=False):return tokenizer.encode(text,add_special_tokens=add_special_tokens).ids
   def decode(self,ids):return tokenizer.decode(ids,skip_special_tokens=False)
  source=raw/name/'data/swe.jsonl';target=converted/'nemotron_swe_windowed/data/swe.jsonl';target.parent.mkdir(parents=True,exist_ok=True)
  split=out/'swe-input-parts';split.mkdir(exist_ok=True)
  if not (split/'complete.json').exists():
   paths=[];handle=None;size=0
   try:
    with source.open('rb') as inp:
     for line in inp:
      if handle is None or size>=64<<20:
       if handle:handle.close()
       dest=split/f'{len(paths):05d}.jsonl';paths.append(str(dest));handle=dest.open('wb');size=0
      handle.write(line);size+=len(line)
   finally:
    if handle:handle.close()
   write_json(split/'complete.json',paths)
  paths=json.loads((split/'complete.json').read_text())
  with source_pool(16) as pool:parts=list(pool.map(swe_piece,[(p,str(token),str(path)) for p in paths]))
  with target.open('wb') as f:
   for p in parts:
    with open(p,'rb') as inp:shutil.copyfileobj(inp,f,8<<20)

 else:
  mod=module(CODE/'convert_dfm9_new_sources.py','convert9_'+name);mod.FILTERED=raw;mod.CONVERTED=converted
  fn={'numinamath_1_5':'convert_numinamath','nemotron_terminal_corpus':'convert_nemotron_terminal','allenai_code_meta_reasoning':'convert_code_meta_reasoning','posttrain_natural_instructions':'convert_natural_instructions','posttrain_coedit':'convert_coedit','posttrain_asset':'convert_asset'}[name]
  getattr(mod,fn)()
 write_json(out/(name+'.done.json'),{'complete':True})
def ensure_agentless(out,token):
 target=out/'converted/nemotron_swe_windowed/data/agentless.parquet'
 receipt=out/'agentless.done.json'
 if receipt.exists() and target.exists():return
 from tokenizers import Tokenizer
 tok=Tokenizer.from_file(str(token))
 class Codec:
  def encode(self,text,add_special_tokens=False):return tok.encode(text,add_special_tokens=add_special_tokens).ids
 code=out/'swe_converter.py'
 code.write_text((CODE/'convert_nemotron_swe_windowed.py').read_text().replace('from transformers import AutoTokenizer',''))
 mod=module(code,'agentless_conversion');target.parent.mkdir(parents=True,exist_ok=True)
 temp=target.with_suffix('.partial')
 mod.convert_agentless(Codec(),out/'raw/nemotron_swe/data/agentless.jsonl',temp)
 temp.replace(target);write_json(receipt,{'sha256':digest(target)})

def prepare9(spec,inputs,token,workers):
 out=WORK/'extra/dfm9';out.mkdir(parents=True,exist_ok=True)
 with source_pool(min(8,workers)) as pool:list(pool.map(convert9,[(n,p,inputs,token) for n,p in spec['packages'].items()]))
 ensure_agentless(out,token)
 source=out/'converted/nemotron_swe_windowed/data/swe.jsonl';bounds=[0,*spec['offsets'],source.stat().st_size]
 shards=source.parent/'shards';shards.mkdir(exist_ok=True)
 if not (shards/'complete.json').exists():
  with source.open('rb') as inp:
   for i,(a,b) in enumerate(zip(bounds,bounds[1:])):
    if b<a:raise ValueError('SWE source shorter than frozen boundaries')
    with (shards/f'shard_{i:02d}.jsonl').open('wb') as f:
     inp.seek(a);left=b-a
     while left:
      block=inp.read(min(left,8<<20))
      if not block:raise ValueError('SWE split EOF')
      f.write(block);left-=len(block)
  write_json(shards/'complete.json',{'bytes':source.stat().st_size})
 return out/'converted'
def unpack10(job):
 repo,spec,inputs,*part=job;out=WORK/'extra/dfm10/unpacked'/repo.replace('/','--')
 if part:out=out/('chunk-'+str(part[0]))
 receipt=out/'receipt.json'
 if receipt.exists():return repo,json.loads(receipt.read_text())
 out.mkdir(parents=True,exist_ok=True);records={};handles=OrderedDict()
 payloads=[rel for rel in sorted(spec['files']) if rel.endswith('.jsonl.gz')]
 if not part and len(payloads)>=32:
  # Contiguous shard groups preserve publication order while decompressing in parallel.
  chunks=[payloads[i:i+max(1,(len(payloads)+7)//8)] for i in range(0,len(payloads),max(1,(len(payloads)+7)//8))]
  jobs=[(repo,dict(spec,files={rel:spec['files'][rel] for rel in [*chunk,'metadata/manifest.json']}),inputs,i) for i,chunk in enumerate(chunks)]
  with source_pool(8) as pool:pieces=[r for _,r in pool.map(unpack10,jobs)]
  names=sorted(set().union(*(r.keys() for r in pieces)))
  def join(name):
   import hashlib
   paths=[piece[name] for piece in pieces if name in piece];last=0
   target=out/(hashlib.sha256(name.encode()).hexdigest()+'.jsonl');temp=target.with_suffix('.partial')
   with temp.open('wb') as f:
    for p in paths:
     if p['first']<=last:raise ValueError('Cross-shard HF source order changed')
     last=p['last']
     with open(p['path'],'rb') as inp:shutil.copyfileobj(inp,f,8<<20)
   temp.replace(target)
   return name,dict(path=str(target),rows=sum(p['rows'] for p in paths),first=paths[0]['first'],last=last)
  with ThreadPoolExecutor(max_workers=8) as pool:records=dict(pool.map(join,names))
  manifest=json.loads(Path(inputs[spec['files']['metadata/manifest.json']]).read_text())
  if manifest.get('rows') is not None and sum(r['rows'] for r in records.values())!=manifest['rows']:raise ValueError('HF package row count mismatch')
  write_json(receipt,records);return repo,records
 manifest=json.loads(Path(inputs[spec['files']['metadata/manifest.json']]).read_text())
 try:
  for rel,key in sorted(spec['files'].items()):
   if not rel.endswith('.jsonl.gz'):continue
   with gzip.open(inputs[key],'rt') as inp:
    for line in inp:
     if not line.strip():continue
     row=json.loads(line);origin=row['source'];name=origin['source_file'];n=origin['source_row']
     if name not in records:
      import hashlib
      records[name]=dict(path=str(out/(hashlib.sha256(name.encode()).hexdigest()+'.jsonl')),rows=0,last=0)
      Path(records[name]['path']).write_text('')
     r=records[name]
     if not isinstance(n,int) or n<=r['last']:raise ValueError('HF row order changed')
     if not r['rows']:r['first']=n
     r['rows']+=1;r['last']=n
     value=dict(row.get('metadata') or {})
     for k in ('messages','condition','tools','target_message_index'):
      if k in row:value[k]=row[k]
     if name not in handles:
      if len(handles)>=32:handles.popitem(last=False)[1].close()
      handles[name]=open(r['path'],'a')
     handles.move_to_end(name);handles[name].write(json.dumps(value,ensure_ascii=False)+'\n')
 finally:
  for f in handles.values():f.close()
 if not part and manifest.get('rows') is not None and sum(r['rows'] for r in records.values())!=manifest['rows']:raise ValueError('HF package row count mismatch')
 write_json(receipt,records);return repo,records

def upstream10(spec,inputs):
 out=WORK/'extra/dfm10/upstream';raw=out/'raw';out.mkdir(parents=True,exist_ok=True)
 if (out/'complete.json').exists():return out
 for name,files in spec.items():stage(files,inputs,raw/name)
 a=module(CODE/'alexandra.py','v15_alex');med=module(CODE/'medical.py','v15_med')
 for name,task,fn in [('dacoref','alexandra_dacoref__train.jsonl',a.dacoref_rows),('nordjylland','alexandra_nordjylland_original__train.jsonl',a.nordjylland_rows)]:a.write_jsonl(out/task,fn(next((raw/name/'data').glob('*.parquet'))))
 med.convert_elrc(raw/'elrc/csv/en-da.csv',out/'elrc_medical_en_da__train.parquet');med.convert_nhs(raw/'nhs/silver/synthetic_clinical_notes.csv',out/'nhs_synthetic_clinical_notes__train.parquet')
 run([sys.executable,CODE/'synthetic_values_model_charter.py','--input-dir',raw/'charter','--sft-output-dir',out/'charter','--preference-output-dir',out/'preferences','--force'],WORK/'logs/charter.log')
 write_json(out/'complete.json',{'complete':True});return out

def _materialize10(job):
 t,record,inputs,upstream=job;name=t['task'];out=WORK/'extra/dfm10/payloads'/name
 if out.exists():return
 out.parent.mkdir(parents=True,exist_ok=True);p=t['input'];component=t['component']
 if p.get('source'):source=Path(inputs[p['source']]);link(source,out);return
 upstream_names={'data__all_sft_splits.parquet':'charter/all_sft_splits.parquet',**{n:n for n in ('alexandra_dacoref__train.jsonl','alexandra_nordjylland_original__train.jsonl','elrc_medical_en_da__train.parquet','nhs_synthetic_clinical_notes__train.parquet')}}
 if name in upstream_names:link(Path(upstream)/upstream_names[name],out);return
 if p.get('empty_task'):
  if out.suffix=='.parquet':
   import pyarrow as pa
   import pyarrow.parquet as pq
   table=pa.table({name:pa.array([],type=pa.string()) for name in ('condition','instruction','response')})
   temp=out.with_suffix('.partial');pq.write_table(table,temp,compression='zstd');temp.replace(out)
  else:out.write_text('')
  return
 if p['format']=='original' and 'dolci' not in component:
  link(record[p['file']],out);return
 rel=p.get('source_file')
 if 'dolci' in component and '.part-' in name:
  rel='dolci_instruct_sft_tool_use/data/train-00005-of-00006.jsonl'
 source=Path(record[rel]['path'])
 if name=='tidsskrift_open_article_summaries.jsonl':
  target=out.with_suffix('.selected.jsonl');rows=[]
  for line in source.open():
   row=json.loads(line)
   if row.get('row_origin')=='gold_author_abstract':row.pop('row_origin');row.pop('training_tokens',None);rows.append(row)
  if len(rows)!=9:raise ValueError('Expected nine author abstracts')
  target.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows));source=target
 if 'dolci' in component and '.part-' in name:
  # Partition on compact serialized bytes exactly as the published reconstruction.
  index=int(name.split('.part-')[1].split('.')[0]);current=0;size=0
  with source.open() as inp,out.open('wb') as f:
   for line in inp:
    raw=(json.dumps(json.loads(line),ensure_ascii=False,separators=(',',':'))+'\n').encode()
    if size and size+len(raw)>256*1024*1024:current+=1;size=0
    if current==index:f.write(raw)
    size+=len(raw)
  return
 mod=module(CODE/'materialize10.py','materialize10');mod.materialize(source,out,native=t['native'])

def materialize10(job):
 t=job[0];out=WORK/'extra/dfm10/payloads'/t['task'];receipt=WORK/'extra/dfm10/materialized'/(t['task']+'.json')
 if receipt.exists() and out.exists():
  saved=json.loads(receipt.read_text())
  if saved['size']==out.stat().st_size and saved['sha256']==digest(out):return
 if out.exists() or out.is_symlink():out.unlink()
 _materialize10(job)
 write_json(receipt,dict(size=out.stat().st_size,sha256=digest(out)))

def restore_order(p,r):
 if isinstance(p,dict):
  if not isinstance(r,dict) or p.keys()!=r.keys():raise ValueError('DOLCI mapping changed')
  return {k:restore_order(p[k],r[k]) for k in r}
 if isinstance(p,list):
  if not isinstance(r,list) or len(p)!=len(r):raise ValueError('DOLCI list changed')
  return [restore_order(a,b) for a,b in zip(p,r)]
 return p

def prepare10(spec,inputs,workers):
 out=WORK/'extra/dfm10';out.mkdir(parents=True,exist_ok=True)
 with source_pool(min(32,workers)) as pool:
  futures=[pool.submit(unpack10,(repo,p,inputs)) for repo,p in spec['packages'].items() if 'mimir-grounded-expanded' not in repo]
  upstream=upstream10(spec['upstream'],inputs)
  records=dict(f.result() for f in futures)
 for repo,p in spec['packages'].items():
  if 'mimir-grounded-expanded' in repo:records[repo]={Path(rel).name:inputs[k] for rel,k in p['files'].items()}
 with source_pool(min(32,workers)) as pool:list(pool.map(materialize10,[(t,records.get(t['input'].get('repo_id'),{}),inputs,upstream) for t in spec['tasks']]))
 if not (out/'dolci-complete.json').exists():
  raw=out/'dolci/raw';stage(spec['dolci'],inputs,raw)
  scripts=out/'dolci/scripts';scripts.mkdir(parents=True,exist_ok=True);(scripts/'__init__.py').write_text('')
  for name in ('repair_dolci_tool_use.py','prepare_dfm7_special_sources.py','build_dolci_tool_use_tokenizer_staging.py'):shutil.copyfile(CODE/name,scripts/name)
  repaired=out/'dolci/repaired';split=out/'dolci/split'
  run([sys.executable,scripts/'repair_dolci_tool_use.py','--input-root',raw,'--output-root',repaired,'--workers','7','--force'],WORK/'logs/dolci.log')
  run([sys.executable,scripts/'build_dolci_tool_use_tokenizer_staging.py','--input-root',repaired,'--output-root',split],WORK/'logs/dolci.log')
  for t in spec['tasks']:
   if t['component']!='dolci_tool_use_repaired':continue
   name=t['task'];p=out/'payloads'/name;r=split/'dolci_tool_use_repaired'/name.split('__',1)[1].replace('__','/');temp=p.with_suffix('.restored')
   with p.open() as a,r.open() as b,temp.open('w') as f:
    for x,y in zip_longest(a,b):
     if x is None or y is None:raise ValueError('DOLCI row counts differ')
     f.write(json.dumps(restore_order(json.loads(x),json.loads(y)),ensure_ascii=False,separators=(',',':'))+'\n')
   temp.replace(p)
   write_json(out/'materialized'/(name+'.json'),dict(size=p.stat().st_size,sha256=digest(p)))
  write_json(out/'dolci-complete.json',{'complete':True})
 return out/'payloads'

def rows(root):
 for p in sorted(root.glob('*.jsonl.gz')):
  with gzip.open(p,'rt') as f:
   for line in f:yield json.loads(line)
def prepare11(spec,inputs):
 out=WORK/'extra/dfm11';raw=out/'packages';staging=out/'converted';staging.mkdir(parents=True,exist_ok=True)
 if (out/'complete.json').exists():return staging
 for name,files in spec['packages'].items():
  stage(files,inputs,raw/name)
  if not name.startswith('dfm11-fineinstructions'):link(raw/name,staging/name)
 mod=module(CODE/'fineinstructions.py','fineinstructions15');en=raw/'dfm11-fineinstructions-en'
 styles={str(r['pair_id']):r['continuation_style'] for r in rows(en/'metadata/chat_selection')};candidates={}
 for pair in rows(en/'pairs'):
  pid=str(pair['id'])
  if styles[pid]=='legacy':candidates.setdefault(pair['document_provenance']['source_id'],[]).append(pid)
 quotas=mod.balanced_quotas(Counter({s:len(v) for s,v in candidates.items()}),100000)
 selected={pid for s,ids in candidates.items() for pid in sorted(ids,key=lambda p:mod.rank_value(spec['seed'],s,p))[:quotas[s]]}
 if len(selected)!=100000:raise ValueError('FineInstructions selection count')
 for language in ('en','da'):
  counts=Counter();handles={}
  try:
   for chat in rows(raw/f'dfm11-fineinstructions-{language}'/'chats'):
    pid=str(chat['pair_id'])
    if language=='en':
     style=styles[pid]
     if style=='legacy' and pid not in selected:continue
     name='dfm11-fineinstructions-en-'+('controlled' if style=='controlled' else 'legacy-balanced')
    else:name='dfm11-fineinstructions-da'
    key=(name,counts[name]//50000)
    if key not in handles:
     path=staging/name/'data'/f'train-{key[1]:05d}.jsonl.gz';path.parent.mkdir(parents=True,exist_ok=True);handles[key]=gzip.open(path,'wt')
    handles[key].write(json.dumps(chat,ensure_ascii=False)+'\n');counts[name]+=1
  finally:
   for f in handles.values():f.close()
  if sum(counts.values())!=({'en':416022,'da':503740}[language]):raise ValueError('FineInstructions output count')
 write_json(out/'complete.json',{'complete':True});return staging
