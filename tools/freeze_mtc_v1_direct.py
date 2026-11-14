"""Freeze the direct MTC source DAG from the successfully verified local lineage.

This is a development-time recipe compiler. The resulting manifest contains
only HF identities, agreement-relative inputs and deterministic transforms.
The build itself does not need the lineage or historical token arrays.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / 'MTCv1'
PROVEN = ROOT / 'builds/MTCv1'
QUEUE = PROVEN / 'data/rebuild_hf_dfm/serial-queue'


def load(p): return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8<<20), b''): h.update(block)
    return h.hexdigest()


def freeze():
    assert load(QUEUE/'dfm8/verified.json')['status']=='matched'
    cfg={v:load(PROVEN/f'config/data/dfm{v}_hf_rebuild.json') for v in (6,7,8)}
    origins=[]
    acq=load(PROVEN/'data/rebuild_hf_dfm/dfm1-acquisition/dfm1-hf-inputs.json')
    for s in acq['hf_sources']:
        origins.append((Path(s['download_path']),s['repo_id'],s['resolved_revision']))
    for s in load(PROVEN/'data/rebuild_hf_dfm/dfm5-acquisition/manifest.json')['entries']:
        origins.append((Path(s['download_path']),s['repo_id'],s['revision']))
    for s in load(PROVEN/'data/rebuild_hf_dfm/later-acquisition/manifest.json')['entries']:
        origins.append((Path(s['download_path']),s['repo_id'],s['resolved_revision']))
    spec4=load(VENDOR/'config/data/historical_rebuild_packages.json')['4']
    origins.append((QUEUE/'dfm4/hf-additions-download',spec4['repo_id'],spec4['revision']))
    sources={};local={};hints={};transforms={};tasks=[]
    def add_source(path, digest=None):
        path=Path(path).resolve()
        for directory,repo,revision in origins:
            if path.is_relative_to(directory.resolve()):
                desc=dict(kind='hf',repo=repo,revision=revision,file=path.relative_to(directory.resolve()).as_posix())
                break
        else:
            agreements=load(PROVEN/'materialize-receipt.json')['agreement_root']
            base=Path(agreements).resolve()
            if not path.is_relative_to(base):raise ValueError(f'Unmapped input: {path}')
            rel=path.relative_to(base).as_posix()
            assert rel.split('/')[0] in ('dbc','lexdk')
            desc=dict(kind='agreement',file=rel)
        key=hashlib.sha256(json.dumps(desc,sort_keys=True).encode()).hexdigest()[:24]
        if key not in sources:
            sources[key]=desc|dict(size=path.stat().st_size)
            local[key]=path;hints[key]=str(path)
        if digest:
            assert sources[key].get('sha256',digest)==digest
            sources[key]['sha256']=digest
        return key
    known={x['task']:x['sha256'] for x in load(QUEUE/'dfm6/inputs-verified.json')['tasks']}
    retained=set(cfg[7]['base']['tasks'])
    for t in cfg[6]['tasks']:
        if t['task'] not in retained:continue
        path=Path(t['path']);path=path if path.is_absolute() else PROVEN/path
        if t['mode']=='hf':
            source=add_source(path,known[t['task']]);producer=dict(source=source)
            if t['task']=='nemotron_agentic__data__tool_calling.jsonl':
                transforms['clean-agentic']=dict(kind='clean-agentic',source=source)
                producer=dict(transform='clean-agentic',file='tool_calling.jsonl')
        elif path.is_relative_to(QUEUE/'dfm4/summary'):
            producer=dict(source=add_source(path,known[t['task']]))
        else:
            meta=load(str(path)+'.convert_meta.json');rel=meta['source_relpath']
            raw=QUEUE/'dfm1/filtered'/rel
            source=add_source(raw)
            key='convert-'+source
            transforms[key]=dict(kind='convert',source=source,input_rel=rel,
                output_rel=path.relative_to(QUEUE/'dfm1/converted').as_posix(),
                batch_size=meta['batch_size'],dynaword_chars=meta['dynaword_chars'],
                sha256=known[t['task']])
            producer=dict(transform=key,file=transforms[key]['output_rel'])
        tasks.append(dict(name=t['task'],adapter='dfm6',**producer))
    input7={k:add_source(v['path'],v['sha256']) for k,v in cfg[7]['inputs'].items()}
    stage7={v['friendly']+'/'+v['rel']:input7[k] for k,v in cfg[7]['inputs'].items()}
    converted7=[t for t in cfg[7]['tasks'] if t['mode']=='converted']
    transforms['special7']=dict(kind='special7',inputs=stage7,outputs={t['output']:sha(QUEUE/'dfm7/special_sources'/t['output']) for t in converted7})
    for t in cfg[7]['tasks']:
        name=t['task'].removeprefix('dfm7_special_sources__')
        if t['mode']=='hf':producer=dict(source=input7[t['input']])
        elif t['mode']=='shard':
            producer=dict(source=input7[cfg[7]['sharding']['input']],
                row_groups=[int(Path(t['shard']).stem.split('-')[-1])],columns=['messages'])
        else:producer=dict(transform='special7',file=t['output'])
        tasks.append(dict(name=name,adapter='dfm7',**producer))
    friendly={x['repo']:x['friendly'] for x in load(VENDOR/'later_acquisition_pins.json')['snapshots']}
    input8={};stage8={}
    for repo,item in cfg[8]['inputs'].items():
        for rel,digest in item['files'].items():
            path=PROVEN/'data/rebuild_hf_dfm/later-acquisition/downloads'/(repo.replace('/','--')+'--'+item['revision'][:12])/rel
            key=add_source(path,digest);input8[(repo,rel)]=key
            if repo in friendly:stage8[friendly[repo]+'/'+rel]=key
    for group in cfg[8]['conversion_groups']:
        selected=[t for t in cfg[8]['tasks'] if t.get('group')==group]
        transforms[group]=dict(kind=group,inputs=stage8,outputs={t['output']:sha(QUEUE/'dfm8/special_sources'/t['output']) for t in selected})
    sys.path.insert(0,str(PROVEN))
    from scripts.rebuild_dfm8 import stripped_name,task_repo_rel
    for t in cfg[8]['tasks']:
        if t['mode']=='hf':
            _,rel=task_repo_rel(t['task']);producer=dict(source=input8[(t['input'],rel)])
        else:producer=dict(transform=t['group'],file=t['output'])
        tasks.append(dict(name=stripped_name(t['task']),adapter='dfm8',**producer))
    expected=set(cfg[8]['base']['tasks'])|{stripped_name(t['task']) for t in cfg[8]['tasks']}
    assert len(tasks)==len(expected)==10720 and {t['name'] for t in tasks}==expected
    pending=[k for k in sources if 'sha256' not in sources[k]]
    with ThreadPoolExecutor(max_workers=16) as pool:
        for key,digest in zip(pending,pool.map(lambda k:sha(local[k]),pending)):
            sources[key]['sha256']=digest
    manifest=dict(schema=1,target='MTCv1 = DFM8',sources=sources,transforms=transforms,
        tasks=sorted(tasks,key=lambda t:t['name']),
        adapters={f'dfm{v}':cfg[v]['adapter_revision'] for v in (6,7,8)},
        template_revision=cfg[8]['template_revision'],
        prefix_sha256=cfg[8]['prefix_config_sha256'],
        expected_output_sha256=sha(VENDOR/'config/data/expected_dfm8.json'),
        tokenizer_info=cfg[8]['tokenizer_info'],tokenizer={k:v for k,v in cfg[8].items() if k.startswith('tokenizer_') and k!='tokenizer_info'},
        epochs=7,seed=0)
    (VENDOR/'direct-source-manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    direct=ROOT/'builds/MTCv1-direct';direct.mkdir(exist_ok=True)
    (direct/'cache-hints.json').write_text(json.dumps(hints,indent=2,sort_keys=True)+'\n')
    print(f'Frozen {len(tasks)} tasks, {len(sources)} raw inputs, {len(transforms)} transforms',flush=True)

if __name__=='__main__':freeze()
