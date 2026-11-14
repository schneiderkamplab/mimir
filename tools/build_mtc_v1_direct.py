"""Build MTC v1 directly: pinned inputs -> retained Gemma tasks -> one sample.

One resumable command; no BPE arrays, intermediate epochs or reference corpus.
Final verification uses the frozen 29-file DFM8 SHA256 baseline, serially.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'tools'))
sys.path.insert(0,str(REPO))
import build_mtc_v1 as legacy
from mtc_owned_inputs import own_input, CACHE as OWNED_INPUT_CACHE
from mtc_direct_workers import write_json,digest,module,initialize,tokenize,join_task

VENDOR=REPO/'MTCv1'
WORK=REPO/'builds/MTCv1-direct'
RUNTIME=WORK/'runtime'
MANIFEST=VENDOR/'direct-source-manifest.json'


def load(p):return json.loads(Path(p).read_text())
def fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
def stamp(path):
    p=Path(path);s=p.stat();return dict(path=str(p.resolve()),size=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,inode=s.st_ino)


def status_update(stage,**kwargs):
    write_json(WORK/'status.json',dict(stage=stage,updated=time.time(),**kwargs))


def command(argv,log):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a') as out:
        subprocess.run([str(x) for x in argv],cwd=RUNTIME,check=True,stdout=out,stderr=subprocess.STDOUT,
            env={**os.environ,'CUDA_VISIBLE_DEVICES':'','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONHASHSEED':'2'})


def setup(args,manifest):
    if not RUNTIME.exists():
        agreements=args.agreement_root
        if agreements is None:
            previous=REPO/'builds/MTCv1/materialize-receipt.json'
            if previous.exists():agreements=load(previous).get('agreement_root')
        if agreements is None or not all((Path(agreements)/name).is_dir() for name in ('dbc','lexdk')):
            raise ValueError('Full MTC v1 requires --agreement-root containing dbc/ and lexdk/')
        old=legacy.TREE;legacy.TREE=RUNTIME
        try:legacy.materialize(None,Path(agreements),include_data=False)
        finally:legacy.TREE=old
    receipt=load(RUNTIME/'materialize-receipt.json')
    if args.agreement_root and str(Path(args.agreement_root).resolve())!=receipt['agreement_root']:
        raise ValueError('Agreement root changed on resume')
    # Load only the Gemma tokenizer. The bundled BPE is never used by this workflow.
    if args.tokenizer:
        source=Path(args.tokenizer)
        if source.is_dir():
            selected=dict(kind='local',sha256=digest(source/'tokenizer.json'))
        else:
            from huggingface_hub import HfApi
            repo,_,revision=args.tokenizer.partition('@')
            revision=revision or (manifest['tokenizer']['tokenizer_revision'] if repo==manifest['tokenizer']['tokenizer_repo'] else 'main')
            selected=dict(kind='hf',repo=repo,revision=HfApi().model_info(repo,revision=revision).sha)
    else:
        selected=dict(kind='hf',repo=manifest['tokenizer']['tokenizer_repo'],revision=manifest['tokenizer']['tokenizer_revision'])
    selection=RUNTIME/'tokenizer-source.json'
    if selection.exists():
        if args.tokenizer and load(selection)!=selected:raise ValueError('Tokenizer changed on resume')
    else:
        if selected['kind']=='local':
            dest=RUNTIME/'tokenizers/gemma4/input/tokenizer.json';dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/'tokenizer.json',dest)
        write_json(selection,selected)
    sys.path.insert(0,str(RUNTIME))
    from scripts.mtc_portable import resolve_tokenizer
    token=resolve_tokenizer(RUNTIME,manifest['tokenizer'])
    code=WORK/'code';code.mkdir(exist_ok=True)
    adapters={}
    for name,revision in manifest['adapters'].items():
        path=code/(name+'.py')
        data=subprocess.check_output(['git','show',revision+':scripts/tokenize_chat_template.py'],cwd=RUNTIME)
        if path.exists() and path.read_bytes()!=data:raise ValueError('Frozen renderer changed')
        path.write_bytes(data);adapters[name]=str(path)
    template=code/'template.jinja'
    template.write_bytes(subprocess.check_output(['git','show',manifest['template_revision']+':chat_templates/gemma4_native_chat.jinja'],cwd=RUNTIME/'data_io'))
    prefix=code/'prefix.yaml';prefix.write_bytes(subprocess.check_output(['git','show',manifest['template_revision']+':prefix_config_dfm8.yaml'],cwd=RUNTIME/'data_io'))
    if digest(prefix)!=manifest['prefix_sha256']:raise ValueError('Sampling policy changed')
    software={str(p.relative_to(REPO)):digest(p) for p in (Path(__file__),REPO/'tools/mtc_direct_workers.py',REPO/'tools/mtc_owned_inputs.py')}
    signature=dict(manifest=digest(MANIFEST),vendor_manifest=digest(VENDOR/'vendor_manifest.json'),
                   software=software,tokenizer=digest(token),template=digest(template))
    run_receipt=WORK/'run.json'
    if run_receipt.exists() and load(run_receipt)['signature']!=signature:raise ValueError('Recipe/software changed in existing direct build')
    write_json(run_receipt,dict(signature=signature,workers=args.workers,agreement_root=receipt['agreement_root']))
    return adapters,token,template,signature


def acquire_one(item):
    key,source,hint,agreement_root=item
    receipt=WORK/'acquired'/f'{key}.json'
    destination=WORK/'inputs'/key/source['file']
    if receipt.exists() and destination.exists():
        saved=load(receipt)
        if saved['source']==source and saved['stamp']==stamp(destination) and (source['kind']=='agreement' or destination.resolve().is_relative_to(OWNED_INPUT_CACHE.resolve())):return key,str(destination)
    owned_candidate=OWNED_INPUT_CACHE/source['sha256'][:2]/source['sha256']
    if source['kind']=='agreement':path=Path(agreement_root)/source['file']
    elif owned_candidate.is_file():path=owned_candidate
    elif hint and Path(hint).is_file():path=Path(hint)
    else:
        from huggingface_hub import hf_hub_download
        path=Path(hf_hub_download(source['repo'],source['file'],repo_type='dataset',revision=source['revision']))
    if source['kind']=='agreement':
        if path.stat().st_size!=source['size'] or digest(path)!=source['sha256']:raise ValueError(f'Pinned input mismatch: {key}')
    else:path=own_input(path,source)
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.is_symlink():destination.unlink()
    if not destination.exists():destination.symlink_to(path.resolve())
    write_json(receipt,dict(source=source,stamp=stamp(destination)))
    return key,str(destination)


def acquire(manifest,workers):
    hints=load(WORK/'cache-hints.json') if (WORK/'cache-hints.json').exists() else {}
    agreements=load(WORK/'run.json')['agreement_root'];result={}
    items=[(k,v,hints.get(k),agreements) for k,v in manifest['sources'].items()]
    with ThreadPoolExecutor(max_workers=min(32,workers)) as pool:
        futures=[pool.submit(acquire_one,item) for item in items]
        for future in as_completed(futures):
            key,path=future.result();result[key]=path
            if len(result)%100==0 or len(result)==len(items):
                status_update('acquire',completed=len(result),total=len(items));print(f'Inputs {len(result)}/{len(items)}',flush=True)
    return result


def transform_one(job):
    key,spec,inputs=job;out=WORK/'converted'/key;receipt=out/'complete.json'
    expected=spec.get('outputs') or {spec.get('output_rel','tool_calling.jsonl'):spec.get('sha256')}
    if receipt.exists() and load(receipt).get('spec')==spec:
        if all((out/p).is_file() and stamp(out/p)==load(receipt)['stamps'][p] for p in expected):return key,str(out)
    temp=out.with_name(out.name+'.partial')
    if temp.exists():shutil.rmtree(temp)
    temp.mkdir(parents=True)
    inputroot=WORK/'transform-inputs'/key;inputroot.mkdir(parents=True,exist_ok=True)
    for rel,source in spec.get('inputs',{}).items():
        dst=inputroot/rel;dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():dst.symlink_to(Path(inputs[source]).resolve())
    kind=spec['kind'];py=sys.executable
    if kind=='convert':
        src=inputroot/spec['input_rel'];src.parent.mkdir(parents=True,exist_ok=True)
        if not src.exists():src.symlink_to(Path(inputs[spec['source']]).resolve())
        converter=module(RUNTIME/'scripts/convert_filtered_sources.py','direct_converter')
        from argparse import Namespace
        converter.convert_file(src,inputroot,temp,Namespace(force=False,copy_ready=True,
            batch_size=spec['batch_size'],dynaword_chars=spec['dynaword_chars'],require_convert_meta=True))
    elif kind=='clean-agentic':
        source=Path(inputs[spec['source']]);kept=dropped=0
        with source.open('rb') as inp,(temp/'tool_calling.jsonl').open('wb') as target:
            for line in inp:
                if b'\x00' in line:dropped+=1
                else:target.write(line);kept+=int(bool(line.strip()))
        if (kept,dropped)!=(8443,1):raise ValueError('Agentic repair precondition changed')
    elif kind=='special7':
        converter=WORK/'code/special7.py'
        converter.write_bytes(subprocess.check_output(['git','show','cd88c93:scripts/prepare_dfm7_special_sources.py'],cwd=RUNTIME))
        command([py,converter,'--download-root',inputroot,'--output-root',temp,'--skip-kaenguruen'],WORK/'logs/special7.log')
        mod=module(converter,'direct_special7')
        import pyarrow.parquet as pq
        src=next(inputroot.glob('kaenguruen/data/*.parquet'))
        target=temp/'kaenguruen/train.jsonl';target.parent.mkdir(exist_ok=True)
        with target.open('w') as f:
            for batch in pq.ParquetFile(src).iter_batches():
                for row in batch.to_pylist():f.write(json.dumps(mod.kaenguruen_training_row(dict(row)),ensure_ascii=False)+'\n')
    else:
        script='convert_dfm8_giannor_tv2r.py' if kind=='giannor_tv2r_instruction' else 'convert_dfm8_skolegpt.py'
        converter=WORK/'code'/script
        converter.write_bytes(subprocess.check_output(['git','show','cd88c93:scripts/'+script],cwd=RUNTIME))
        command([py,converter,'--download-root',inputroot,'--output-root',temp/kind],WORK/'logs'/f'{kind}.log')
    for rel,wanted in expected.items():
        if not (temp/rel).is_file() or (wanted and digest(temp/rel)!=wanted):raise ValueError(f'Converted payload differs: {key}/{rel}')
    if out.exists():shutil.rmtree(out)
    temp.rename(out)
    write_json(receipt,dict(spec=spec,stamps={p:stamp(out/p) for p in expected}))
    return key,str(out)


def convert(manifest,inputs,workers):
    outputs={};jobs=[(k,s,inputs) for k,s in manifest['transforms'].items()]
    with ProcessPoolExecutor(max_workers=min(16,workers)) as pool:
        for future in as_completed([pool.submit(transform_one,j) for j in jobs]):
            key,path=future.result();outputs[key]=path
            status_update('convert',completed=len(outputs),total=len(jobs));print(f'Conversions {len(outputs)}/{len(jobs)}',flush=True)
    return outputs


def partition_task(item):
    task,source,run_fingerprint=item
    import pyarrow.parquet as pq
    source=Path(source);key=hashlib.sha256(task['name'].encode()).hexdigest()[:24]
    parts=[]
    if source.suffix=='.parquet':
        pf=pq.ParquetFile(source);groups=task.get('row_groups',list(range(pf.num_row_groups)))
        current=[];rows=0
        for group in groups:
            current.append(group);rows+=pf.metadata.row_group(group).num_rows
            if rows>=100000:parts.append(dict(source=str(source),row_groups=current,columns=task.get('columns')));current=[];rows=0
        if current or not parts:parts.append(dict(source=str(source),row_groups=current,columns=task.get('columns')))
    elif source.suffix=='.jsonl' and source.stat().st_size>64<<20:
        split=WORK/'splits'/key;marker=split/'split_manifest.json'
        if not marker.exists():
            temp=split.with_name(split.name+'.partial');temp.parent.mkdir(parents=True,exist_ok=True)
            command([sys.executable,RUNTIME/'scripts/split_jsonl_objects.py',source,'--output-dir',temp,
                     '--shards',str(min(128,max(2,source.stat().st_size//(16<<20)))),'--force'],WORK/'logs'/f'split-{key}.log')
            if split.exists():shutil.rmtree(split)
            temp.rename(split)
        parts=[dict(source=str(split/s['path'])) for s in load(marker)['shards']]
    else:parts=[dict(source=str(source))]
    jobs=[]
    for i,part in enumerate(parts):
        jobs.append(dict(task=task['name'],adapter=task['adapter'],part=i,**part,
            output=str(WORK/'parts'/key/f'{i:05d}'),fingerprint=run_fingerprint,
            source_stamp=stamp(part['source'])))
    return task['name'],jobs


def plan_tokens(manifest,inputs,converted,signature,workers):
    jobs=[];groups={};items=[]
    for t in manifest['tasks']:
        source=inputs[t['source']] if 'source' in t else str(Path(converted[t['transform']])/t['file'])
        items.append((t,source,fingerprint(signature)))
    with ThreadPoolExecutor(max_workers=min(16,workers)) as pool:
        for future in as_completed([pool.submit(partition_task,item) for item in items]):
            name,parts=future.result();groups[name]=[p['output'] for p in parts];jobs.extend(parts)
    jobs.sort(key=lambda j:Path(j['source']).stat().st_size/max(1,len(groups[j['task']])),reverse=True)
    write_json(WORK/'tokenization-plan.json',dict(jobs=jobs,groups=groups))
    return jobs,groups


def build(args):
    WORK.mkdir(parents=True,exist_ok=True)
    with (WORK/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=load(MANIFEST)
        if digest(VENDOR/'config/data/expected_dfm8.json')!=manifest['expected_output_sha256']:raise ValueError('Frozen baseline changed')
        if (WORK/'verified.json').exists():
            print('Direct build already verified; see '+str(WORK/'verified.json'));return
        try:
            status_update('setup');adapters,token,template,signature=setup(args,manifest)
            status_update('acquire');inputs=acquire(manifest,args.workers)
            status_update('convert');converted=convert(manifest,inputs,args.workers)
            status_update('partition');jobs,groups=plan_tokens(manifest,inputs,converted,signature,args.workers)
            status_update('tokenize',completed=0,total=len(jobs),workers=args.workers)
            with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize,
                    initargs=(adapters,token,template)) as pool:
                for i,future in enumerate(as_completed([pool.submit(tokenize,j) for j in jobs]),1):
                    result=future.result()
                    if i%25==0 or i==len(jobs):
                        status_update('tokenize',completed=i,total=len(jobs),last=result,workers=args.workers)
                        print(f'Tokenization {i}/{len(jobs)}: {result["task"]}',flush=True)
            status_update('assemble')
            with ThreadPoolExecutor(max_workers=min(16,args.workers)) as pool:
                list(pool.map(join_task,[(name,parts,WORK/'tokenized'/name,fingerprint(signature)) for name,parts in sorted(groups.items())]))
            write_json(WORK/'tokenized/tokenizer_info.json',manifest['tokenizer_info'])
            if {p.name for p in (WORK/'tokenized').iterdir() if p.is_dir()}!={t['name'] for t in manifest['tasks']}:raise ValueError('Final task inventory mismatch')
            sample=WORK/'sampled'
            if not (WORK/'sample-complete.json').exists():
                status_update('sample')
                command([sys.executable,RUNTIME/'data_io/sample_tokenized.py',f'tokenized_path={WORK/"tokenized"}',
                    f'output_path={sample}',f'prefix_config_path={WORK/"code/prefix.yaml"}',
                    'epochs=7','seed=0',f'concat_workers={min(32,args.workers)}'],WORK/'logs/sample.log')
                write_json(WORK/'sample-complete.json',dict(signature=signature))
            status_update('compare')
            from scripts.mtc_portable import compare_file,metadata
            expected=load(VENDOR/'config/data/expected_dfm8.json')
            for i,(name,spec) in enumerate(expected['files'].items(),1):
                print(f'Comparing {name} ({i}/29)',flush=True)
                compare_file(sample/name,expected=spec)
                status_update('compare',completed=i,total=29,last=name)
            if metadata(load(sample/'metadata.json'))!=expected['metadata']:raise ValueError('Final sampled metadata differs')
            sys.path.insert(0,str(REPO/'src'))
            summary=legacy.validate_corpus(sample,expected_epochs=7);summary.pop('path',None)
            record=dict(status='matched',target='MTCv1 = DFM8',verified_files=29,summary=summary,
                evidence='frozen full-file SHA256 baseline',signature=signature,
                sources=len(inputs),tasks=len(groups),workers=args.workers,
                input_policy='pinned HF inputs plus DBC/Lex.dk; no historical token arrays')
            write_json(WORK/'verified.json',record);write_json(REPO/'provenance/mtcv1-direct-rebuild.json',record)
            status_update('complete',status='matched');print('MTC v1 direct build matched all 29 files',flush=True)
        except BaseException as exc:
            previous=load(WORK/'status.json') if (WORK/'status.json').exists() else {}
            status_update(previous.get('stage','unknown'),status='blocked',error=str(exc));raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('build','status'),nargs='?',default='build')
    p.add_argument('--agreement-root',type=Path)
    p.add_argument('--tokenizer',help='Gemma directory or HF repo[@revision]; default is pinned HF tokenizer')
    p.add_argument('--workers',type=int,default=min(128,max(1,len(os.sched_getaffinity(0))-16)))
    args=p.parse_args()
    if args.action=='status':print(json.dumps(load(WORK/'status.json'),indent=2));return
    if args.workers<1:p.error('--workers must be positive')
    python=legacy.ensure_env()
    if Path(sys.executable).resolve()!=Path(python).resolve():
        os.execve(str(python),[str(python),str(Path(__file__).resolve()),*sys.argv[1:]],
            {**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONHASHSEED':'2','TOKENIZERS_PARALLELISM':'false'})
    build(args)

if __name__=='__main__':main()
