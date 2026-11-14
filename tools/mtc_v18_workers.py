"""CPU workers for direct MTC construction; no historical token arrays as inputs."""
from contextlib import ExitStack
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import jinja2
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

DTYPES=dict(tokens='<u4',inst_start='<u8',inst_len='<u8',resp_start='<u8',resp_len='<u8')
GENERIC=('instruction','prompt','question','input','text','source','document','article',
         'response','completion','answer','target','output','summary','translation','label','condition','task')


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,sort_keys=True,indent=2)+'\n');temp.replace(path)


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m


def initialize(adapters,tokenizer,template):
    global MODULES,TOKENIZER,TEMPLATES
    os.environ['TOKENIZERS_PARALLELISM']='false'
    import pyarrow as pa
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    MODULES={key:module(path,'direct_adapter_'+key) for key,path in adapters.items()}
    TOKENIZER=Tokenizer.from_file(str(tokenizer))
    TEMPLATES={key:jinja2.Environment().from_string(Path(path).read_text()) for key,path in template.items()}


def parquet_examples(adapter,path,row_groups=None,columns=None):
    pf=pq.ParquetFile(path);names=set(pf.schema_arrow.names)
    if columns is None:
        if {'condition','instruction','response'}<=names:columns=['condition','instruction','response']
        elif 'messages' in names:columns=['messages']+(['tools'] if 'tools' in names else [])+(['target_message_index'] if 'target_message_index' in names else [])
        else:columns=[c for c in GENERIC if c in names] or None
    for batch in pf.iter_batches(batch_size=128,row_groups=row_groups,columns=columns,use_threads=False):
        names=set(batch.schema.names)
        for row in batch.to_pylist():
            if {'condition','instruction','response'}<=names:
                yield adapter.hrm_row_to_messages(str(row.get('condition') or 'direct'),
                    str(row.get('instruction') or ''),str(row.get('response') or ''))
            elif 'messages' in names:
                if isinstance(row.get('messages'),list):
                    tools=row.get('tools');kwargs={'target_message_index':row['target_message_index']} if row.get('target_message_index') is not None else {}
                    yield from adapter.examples_from_messages(row['messages'],tools if isinstance(tools,list) else None,**kwargs)
            else:
                example=adapter.generic_row_to_messages(row)
                if example is not None:yield example


def tokenize(job):
    source=Path(job['source']);output=Path(job['output'])
    signature={k:v for k,v in job.items() if k!='output'}
    receipt=output/'receipt.json'
    if receipt.exists() and json.loads(receipt.read_text())['job']==signature:
        arrays={k:np.load(output/(k+'.npy'),mmap_mode='r') for k in DTYPES}
        if all(a.ndim==1 and a.dtype==np.dtype(DTYPES[k]) for k,a in arrays.items()) and len({len(a) for k,a in arrays.items() if k!='tokens'})==1:
            return dict(task=job['task'],part=job['part'],cached=True,rows=len(arrays['inst_len']))
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.token-',dir=output.parent))
    counts=dict.fromkeys(DTYPES,0);skipped=0;adapter=MODULES[job['adapter']]
    examples=parquet_examples(adapter,source,job.get('row_groups'),job.get('columns')) if source.suffix=='.parquet' else adapter.read_examples(source)
    before=source.stat()
    try:
        with ExitStack() as stack:
            streams={k:stack.enter_context((stage/(k+'.raw')).open('wb',buffering=1<<20)) for k in DTYPES}
            for example in examples:
                kwargs={k:job[k] for k in ('max_seq_len','preserve_first_user') if k in job}
                pair=adapter.tokenize_example(TOKENIZER,TEMPLATES[job['adapter']],example,False,**kwargs)
                if pair is None:skipped+=1;continue
                inst,resp=pair
                if job.get('drop_overlength') and len(inst)+len(resp)>job['drop_overlength']:skipped+=1;continue
                values=dict(tokens=inst+resp,inst_start=[counts['tokens']],inst_len=[len(inst)],
                    resp_start=[counts['tokens']+len(inst)],resp_len=[len(resp)])
                for k,data in values.items():
                    streams[k].write(np.asarray(data,dtype=DTYPES[k]).tobytes());counts[k]+=len(data)
        for k,dtype in DTYPES.items():
            with (stage/(k+'.npy')).open('wb') as target:
                np.lib.format.write_array_header_1_0(target,dict(descr=dtype,fortran_order=False,shape=(counts[k],)))
                with (stage/(k+'.raw')).open('rb') as raw:shutil.copyfileobj(raw,target,8<<20)
            (stage/(k+'.raw')).unlink()
        after=source.stat()
        if (before.st_size,before.st_mtime_ns,before.st_ctime_ns)!=(after.st_size,after.st_mtime_ns,after.st_ctime_ns):raise ValueError('Source changed during tokenization')
        write_json(stage/'metadata.json',dict(source_size=before.st_size))
        write_json(stage/'receipt.json',dict(job=signature,counts=counts,skipped=skipped))
        if output.exists():shutil.rmtree(output)
        stage.rename(output)
        return dict(task=job['task'],part=job['part'],rows=counts['inst_len'],skipped=skipped,cached=False)
    finally:
        if stage.exists():shutil.rmtree(stage)


def join_task(job):
    name,parts,output,fingerprint=job;parts=[Path(p) for p in parts];output=Path(output)
    marker=output/'joined.json'
    if marker.exists() and json.loads(marker.read_text()).get('fingerprint')==fingerprint:
        return name
    output.parent.mkdir(parents=True,exist_ok=True)
    if len(parts)==1:
        if output.is_symlink():output.unlink()
        elif output.exists():shutil.rmtree(output)
        output.symlink_to(parts[0].resolve())
        # The part receipt is sufficient for resume; don't mutate its payload.
        return name
    stage=Path(tempfile.mkdtemp(prefix='.join-',dir=output.parent))
    try:
        lengths=[(len(np.load(p/'tokens.npy',mmap_mode='r')),len(np.load(p/'inst_len.npy',mmap_mode='r'))) for p in parts]
        nt,nr=map(sum,zip(*lengths))
        arrays={k:np.lib.format.open_memmap(stage/(k+'.npy'),mode='w+',dtype=dtype,
                    shape=(nt if k=='tokens' else nr,)) for k,dtype in DTYPES.items()}
        toff=roff=0
        for part,(tokens,rows) in zip(parts,lengths):
            for k,dest in arrays.items():
                src=np.load(part/(k+'.npy'),mmap_mode='r');start=toff if k=='tokens' else roff
                for offset in range(0,len(src),1<<20):
                    values=src[offset:offset+(1<<20)]
                    dest[start+offset:start+offset+len(values)]=values+toff if k in ('inst_start','resp_start') else values
            toff+=tokens;roff+=rows
        for a in arrays.values():a.flush()
        arrays.clear()
        write_json(stage/'metadata.json',dict(parts=len(parts)))
        write_json(stage/'joined.json',dict(fingerprint=fingerprint,rows=nr,tokens=nt))
        if output.exists():shutil.rmtree(output)
        stage.rename(output);return name
    finally:
        if stage.exists():shutil.rmtree(stage)
