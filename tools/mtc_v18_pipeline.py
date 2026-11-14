"""Direct MTC v1.8 additions, per-row native repair and fused epoch assembly."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
import multiprocessing,json,gzip,shutil,sys,os,hashlib
from collections import Counter
import numpy as np
from mtc_direct_workers import write_json,digest,module
from mtc_v18_workers import join_task
ROOT=Path(__file__).resolve().parents[1];V=ROOT/'MTCv1.8';WORK=ROOT/'builds/MTCv1.8-direct'
FIELDS=('inst_start','inst_len','resp_start','resp_len')
def load(p):return json.loads(Path(p).read_text())
def init_root(root):
 global WORK
 WORK=Path(root)
def pool(n):return ProcessPoolExecutor(max_workers=n,mp_context=multiprocessing.get_context('spawn'),initializer=init_root,initargs=(str(WORK),))
def link(src,dst):
 dst=Path(dst);dst.parent.mkdir(parents=True,exist_ok=True)
 if not dst.exists():
  try:dst.symlink_to(Path(src).resolve())
  except FileExistsError:
   if dst.resolve()!=Path(src).resolve():raise ValueError('Conflicting source link')
def materialize(job):
 v,c,inputs,packages=job;w=WORK/f'layer{v}'
 for rel,key in packages[c['repo_id']]['files'].items():link(inputs[key],w/'downloads'/(c['repo_id'].split('/')[-1] if v==12 else c['repo_id'].replace('/','--'))/rel)
 if v==12:
  m=module(V/'code/materialize12.py','mat12');m.WORK=w;m.materialize_component(c)
 else:
  m=module(V/'code/materialize13.py','mat13');m.work=lambda _:w;m.load=load;m.materialize_one(v,dict(c,hf_repo_id=c['repo_id']))
 return c['name']

def partition(job):
 v,c,name,signature=job;w=WORK/f'layer{v}'
 source=w/'inputs'/c['name']/name.split('__',1)[1] if v==12 else w/('inputs-capped' if c['cap'] else 'inputs-full')/name
 key=hashlib.sha256((str(v)+'/'+name).encode()).hexdigest()[:24];dest=WORK/'splits'/key;receipt=dest/'complete.json'
 if not receipt.exists():
  if dest.exists():shutil.rmtree(dest)
  dest.mkdir(parents=True);parts=[];f=None;count=0
  # All materialized inputs here are JSON lines, including copy-mode gzip shards.
  opener=gzip.open if source.name.endswith('.gz') else open
  try:
   with opener(source,'rt') as inp:
    for line in inp:
     if not line.strip():continue
     if count%2000==0:
      if f:f.close()
      p=dest/f'{len(parts):06d}.jsonl';parts.append(str(p));f=p.open('w')
     f.write(line);count+=1
  finally:
   if f:f.close()
  if not parts:
   p=dest/'000000.jsonl';p.write_text('');parts=[str(p)]
  write_json(receipt,dict(source_sha256=digest(source),rows=count,parts=parts))
 result=[]
 for i,p in enumerate(load(receipt)['parts']):
  result.append(dict(task=name,adapter='dfm11',part=i,source=p,output=str(WORK/'parts'/key/f'{i:06d}'),fingerprint=signature,max_seq_len=c['cap'],preserve_first_user=False,drop_overlength=4096 if v>12 else None))
 return v,name,result

def repair_init(token):
 global TOKENIZER,REPAIR
 from tokenizers import Tokenizer
 TOKENIZER=Tokenizer.from_file(str(token));REPAIR=module(V/'code/native_reasoning.py','native_reasoning18')
def repair_chunk(job):
 entry,start,stop,target=job;out=Path(target);receipt=out/'receipt.json'
 if receipt.exists():return load(receipt)
 if out.exists():shutil.rmtree(out)
 out.mkdir(parents=True);source=Path(entry['path']);tokens=np.load(source/'tokens.npy',mmap_mode='r');a={k:np.load(source/(k+'.npy'),mmap_mode='r') for k in FIELDS}
 n=stop-start;indices={k:np.zeros(n,dtype=np.uint64) for k in FIELDS};valid=np.zeros(n,dtype=np.uint8);offset=0;counts=Counter()
 with (out/'tokens.raw').open('wb') as f,gzip.open(out/'quarantine.jsonl.gz','wt') as quarantine:
  for j,i in enumerate(range(start,stop)):
   old={p:TOKENIZER.decode(tokens[int(a[p+'_start'][i]):int(a[p+'_start'][i]+a[p+'_len'][i])].tolist(),skip_special_tokens=False) for p in ('inst','resp')}
   try:fixed=REPAIR.repair_row(old['inst'],old['resp'],TOKENIZER,norwegian=entry['norwegian'],terminal=entry['name'].startswith('nemotron_terminal_corpus_native__'))
   except ValueError as exc:
    counts['quarantined']+=1;counts['reject:'+str(exc)]+=1
    indices['inst_start'][j]=indices['resp_start'][j]=offset
    quarantine.write(json.dumps(dict(source_row=i,reason=str(exc)),ensure_ascii=False)+'\n')
   else:
    counts[fixed['action']]+=1;counts['thinking' if fixed['enable_thinking'] else 'direct']+=1;valid[j]=2 if fixed['enable_thinking'] else 1
    for p in ('inst','resp'):
     values=np.asarray(fixed[p],dtype=tokens.dtype);indices[p+'_start'][j]=offset;indices[p+'_len'][j]=len(values);values.tofile(f);offset+=len(values)
 for k,a in indices.items():np.save(out/(k+'.npy'),a)
 np.save(out/'valid.npy',valid)
 with (out/'tokens.npy').open('wb') as f:
  np.lib.format.write_array_header_1_0(f,dict(descr=np.lib.format.dtype_to_descr(tokens.dtype),fortran_order=False,shape=(offset,)))
  with (out/'tokens.raw').open('rb') as src:shutil.copyfileobj(src,f,8<<20)
 (out/'tokens.raw').unlink();result=dict(path=str(out),rows=n,counts=dict(counts));write_json(receipt,result);return result

def join_repair(job):
 entry,parts,signature=job;out=WORK/'repaired'/entry['name'];done=out/'repair-complete.json'
 if done.exists():return load(done)
 # Always join into a directory: single-part symlinks would mutate a worker receipt.
 join_task((entry['name'],parts,out,signature))
 valid=np.concatenate([np.load(Path(p)/'valid.npy') for p in parts]);np.save(out/'valid.npy',valid)
 counts=Counter()
 for p in parts:counts.update(load(Path(p)/'receipt.json')['counts'])
 result=dict(entry,new_tokens=len(np.load(out/'tokens.npy',mmap_mode='r')),rows=len(valid),counts=dict(counts))
 write_json(done,result);return result

def compose_order(lengths,epoch):
 order=np.arange(lengths[0],dtype=np.uint64);total=lengths[0]
 for n in lengths[1:]:
  perm=np.random.default_rng(epoch).permutation(total+n);mask=perm<total
  next_order=np.empty(total+n,dtype=np.uint64);next_order[mask]=order[perm[mask]];next_order[~mask]=perm[~mask]
  order=next_order;total+=n
 return order

def assemble_epoch(job):
 epoch,layers,entries,token_offsets=job;out=WORK/'sampled'/f'epoch_{epoch}';out.mkdir(parents=True,exist_ok=True);done=out/'complete.json'
 if done.exists():return load(done)
 arrays=[{k:np.load(Path(p)/f'epoch_{epoch}'/(k+'.npy'),mmap_mode='r') for k in FIELDS} for p in layers]
 lengths=[len(a['inst_len']) for a in arrays];order=compose_order(lengths,epoch);bounds=np.cumsum([0,*lengths],dtype=np.uint64)
 maps=[]
 for entry in entries:
  before={k:np.load(Path(entry['path'])/(k+'.npy'),mmap_mode='r') for k in FIELDS};after={k:np.load(WORK/'repaired'/entry['name']/(k+'.npy'),mmap_mode='r') for k in FIELDS};valid=np.load(WORK/'repaired'/entry['name']/'valid.npy',mmap_mode='r')
  maps.append((entry,before,after,valid))
 handles={k:(out/(k+'.raw')).open('wb') for k in FIELDS};written=total_tokens=dropped=0
 try:
  for start in range(0,len(order),1000000):
   ids=order[start:start+1000000];a={k:np.empty(len(ids),dtype=np.uint64) for k in FIELDS}
   for layer,(src,offset) in enumerate(zip(arrays,token_offsets)):
    mask=(ids>=bounds[layer])&(ids<bounds[layer+1]);local=ids[mask]-bounds[layer]
    for k in FIELDS:a[k][mask]=src[k][local]+(offset if k.endswith('_start') else 0)
   keep=np.ones(len(ids),dtype=bool)
   for entry,before,after,valid in maps:
    mask=(a['inst_start']>=entry['offset'])&(a['inst_start']<entry['offset']+entry['tokens'])
    if not mask.any():continue
    rows=np.searchsorted(before['inst_start'],a['inst_start'][mask]-entry['offset'])
    if np.any(rows>=len(before['inst_start'])) or not np.array_equal(before['inst_start'][rows]+entry['offset'],a['inst_start'][mask]):raise ValueError('Repair source row mapping failed')
    if not np.array_equal(before['resp_start'][rows]+entry['offset'],a['resp_start'][mask]):raise ValueError('Repair target mapping failed')
    for k in FIELDS:a[k][mask]=after[k][rows]+(entry['new_offset'] if k.endswith('_start') else 0)
    keep[mask]=valid[rows]>0
    if np.any((a['inst_len'][mask]+a['resp_len'][mask])[valid[rows]>0]>4097):raise ValueError('Repair exceeds context')
   dropped+=int((~keep).sum());written+=int(keep.sum())
   for k in FIELDS:
    values=a[k][keep];values.tofile(handles[k])
    if k.endswith('_len'):total_tokens+=int(values.sum())
 finally:
  for f in handles.values():f.close()
 for k in FIELDS:
  with (out/(k+'.npy')).open('wb') as f:
   np.lib.format.write_array_header_1_0(f,dict(descr='<u8',fortran_order=False,shape=(written,)))
   with (out/(k+'.raw')).open('rb') as inp:shutil.copyfileobj(inp,f,8<<20)
  (out/(k+'.raw')).unlink()
 result=dict(epoch=epoch,rows=written,tokens=total_tokens,dropped=dropped);write_json(done,result);return result

def copy_piece(job):
 source,output,offset,start,stop=job;a=np.load(source,mmap_mode='r');b=np.load(output,mmap_mode='r+');b[offset+start:offset+stop]=a[start:stop]
def assemble_tokens(layers,entries,workers):
 out=WORK/'sampled';out.mkdir(exist_ok=True);done=out/'token-copy.json'
 paths=[Path(p)/'tokens.npy' for p in layers]+[WORK/'repaired'/e['name']/'tokens.npy' for e in entries];lengths=[len(np.load(p,mmap_mode='r')) for p in paths]
 offsets=np.cumsum([0,*lengths[:-1]]).tolist()
 for e,offset in zip(entries,offsets[len(layers):]):e['new_offset']=offset
 if not done.exists():
  target=out/'tokens.npy';array=np.lib.format.open_memmap(target,mode='w+',dtype=np.int32,shape=(sum(lengths),));del array
  jobs=[(str(p),str(target),offset,i,min(i+64000000,n)) for p,offset,n in zip(paths,offsets,lengths) for i in range(0,n,64000000)]
  with ThreadPoolExecutor(max_workers=min(32,workers)) as executor:list(executor.map(copy_piece,jobs))
  np.load(target,mmap_mode='r+').flush()
  write_json(done,dict(tokens=sum(lengths)))
 return offsets[:len(layers)],entries


def validate_corpus(corpus, expected_epochs=None):
    from mimir.corpus.validation import validate_arrays
    from types import SimpleNamespace
    corpus = Path(corpus)
    metadata = load(corpus / 'metadata.json')
    unknown = set(metadata) - {'tokenizer_info', 'vocab_size', 'max_seq_len', 'total_length', 'reasoning_policy'}
    if unknown:
        raise ValueError(f'Unexpected corpus metadata fields: {sorted(unknown)}')
    if metadata.get('vocab_size') is not None:
        raise ValueError('vocab_size must live inside tokenizer_info, not the metadata root')
    tokenizer_info = metadata.get('tokenizer_info')
    if not isinstance(tokenizer_info, dict) or 'vocab_size' not in tokenizer_info:
        raise ValueError('Corpus metadata lacks a tokenizer_info vocab_size')
    if not isinstance(metadata.get('max_seq_len'), int) or metadata['max_seq_len'] < 2:
        raise ValueError('Corpus metadata lacks a usable max_seq_len')
    if not isinstance(metadata.get('total_length'), int) or metadata['total_length'] < 1:
        raise ValueError('Corpus metadata lacks a usable total_length')
    policy = metadata.get('reasoning_policy')
    if policy != dict(mode='per_example_native_thinking_or_direct',
                      scope='listed repaired sources; inherited rows unchanged',
                      receipt='provenance/mtcv18-repairs.json'):
        raise ValueError('Unexpected native reasoning policy')
    import numpy as np
    tokens = np.load(corpus / 'tokens.npy', mmap_mode='r')
    if tokens.ndim != 1 or tokens.dtype.kind not in 'iu':
        raise ValueError('tokens.npy must be an integer vector')
    vocab = tokenizer_info['vocab_size']
    window = 1 << 18
    span = max(tokens.shape[0] - window, 0)
    for offset in np.linspace(0, span, num=64).astype(np.int64):
        if int(tokens[offset:offset + window].max(initial=0)) >= vocab:
            raise ValueError('Sampled token ids exceed the declared vocabulary')
    epochs = sorted(int(p.name.split('_')[1]) for p in corpus.glob('epoch_*') if p.is_dir())
    if epochs != list(range(len(epochs))):
        raise ValueError(f'Epoch directories are not contiguous: {epochs}')
    if expected_epochs is not None and len(epochs) != expected_epochs:
        raise ValueError(f'Expected {expected_epochs} epochs, found {len(epochs)}')
    rows = 0
    for epoch in epochs:
        arrays = {name: np.load(corpus / f'epoch_{epoch}' / f'{name}.npy', mmap_mode='r')
                  for name in FIELDS}
        if any(a.dtype not in (np.dtype("int64"), np.dtype("uint64")) for a in arrays.values()):
            raise ValueError(f'epoch_{epoch}: index arrays must be int64 or uint64')
        rows += len(arrays['inst_start'])
        validate_arrays(tokens, SimpleNamespace(**arrays))
    return dict(path=str(corpus), epochs=len(epochs), rows=rows,
                tokens=tokens.shape[0], max_seq_len=metadata['max_seq_len'],
                total_length=metadata['total_length'])
