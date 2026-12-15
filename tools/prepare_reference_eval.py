"""Append pinned Kolibri evaluation to the native queue, ahead of pending training."""
import argparse,copy,hashlib,itertools,json,math,sys,time
from pathlib import Path
from mimir.scheduling.store import Store
from mimir.scheduling.idle import refresh_backup

ROOT=Path(__file__).resolve().parents[1]

def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')

def shard_tasks(tasks,maximum=1000):
    result=[]
    for original in tasks:
        ids=original.get('sample_ids',[])
        n=math.ceil(len(ids)/maximum) if ids else 1
        for i in range(n):
            task=copy.deepcopy(original)
            if n>1:
                task['id']=original['id']+f'_shard{i}'
                task['aggregate_task']=original.get('aggregate_task',original['id'])
                task['sample_ids']=ids[i::n]
            result.append(task)
    return result

def prepare(output,database,model,server_python,euroeval_python,cuda_home):
    output,model=Path(output).absolute(),Path(model).absolute()
    store=Store(database)
    if any(r['id'].startswith('kolibri1.') for r in store.rows()):raise ValueError('Kolibri already registered')
    handoff=json.loads((output/'training-handoff.json').read_text())
    existing=store.rows();active_train=[r['id'] for r in existing if r['kind']=='train' and r['state']=='running']
    base={'model':str(model),'gpus':'0','port':20100,'max_model_len':65536,
          'reference_model':True,'python':str(Path(server_python).absolute()),
          'cuda_home':str(Path(cuda_home).absolute()),'dtype':'bfloat16','kv_cache_dtype':'fp8',
          'reasoning_parser':'kolibri1','chat_template_kwargs':{'enable_thinking':False,'reasoning_effort':'none'},
          'max_num_seqs':32,'max_num_batched_tokens':8192}
    write(output/'server.json',base)
    suites=ROOT/'src/mimir/evaluation/suites'
    en=shard_tasks(json.loads((suites/'comparison-inspect-v1.json').read_text())['tasks'])
    de=json.loads((suites/'kolibri-german-euroeval-v1.json').read_text())['tasks']
    others=shard_tasks(json.loads((suites/'comparison-danish-v1.json').read_text())['tasks'])
    others+=json.loads((suites/'comparison-euroeval-v1.json').read_text())['tasks']
    first=[]
    for a,b in itertools.zip_longest(en,de):
        if a:first.append(('en',a))
        if b:first.append(('de',b))
    selected=first+[('da',t) for t in others]
    smoke=copy.deepcopy(next(t for t in en if t['id'].startswith('boolq_5shot')))
    smoke['sample_ids']=smoke['sample_ids'][:1]
    smoke.setdefault('generation',{})['model_args']={'responses_api':False}
    write(output/'smoke.json',{'schema':1,'tasks':[smoke]})
    jobs=[]
    def add(identity,kind,config,deps=()):
        jobs.append({'id':identity,'kind':kind,'config':config,'depends':list(deps),'max_attempts':2 if kind=='inference' else 3})
    preflight='kolibri1.preflight'
    add(preflight,'inference',{'priority':1000,'resources':['gpu:0'],'command':[sys.executable,str(ROOT/'tools/qualify_reference_server.py'),str(output/'server.json'),str(output/'preflight'),'--suite',str(output/'smoke.json')],'cwd':str(ROOT),'timeout':1800},[(x,'terminal') for x in active_train])
    first_ids=[];all_ids=[];groups={}
    for i,(lang,task) in enumerate(selected):
        backend=task['backend'];identity=f'kolibri1.{lang}.{backend}.{task["id"]}'
        if backend=='inspect':task.setdefault('generation',{})['model_args']={'responses_api':False}
        if task.get('task')=='mimir.evaluation.tasks.piqa:piqa':
            task.setdefault('task_args',{})['dataset_path']=str(ROOT/'.runtime/datasets/piqa-dan.json')
        path=output/'suites'/f'{lang}.{backend}.{task["id"]}.json'
        write(path,{'schema':1,'language':lang,'tasks':[task]})
        result=output/'results'/lang/backend/task['id'];gpu=str(i%8)
        controls={'max_connections':4}
        if backend=='euroeval':controls['euroeval_python']=str(Path(euroeval_python).absolute())
        cfg={'priority':100 if lang in ('en','de') else 50,'allow_gpu_reassignment':True,'resources':[f'gpu:{gpu}'],
             'server':base|{'gpus':gpu,'port':20100+int(gpu)},'controls':controls,
             'evaluation':{'suite':str(path),'model':str(model),'output':str(result)}}
        deps=[(preflight,'success')]
        if lang=='da':deps += [(x,'terminal') for x in first_ids]
        add(identity,'eval',cfg,deps);all_ids.append(identity)
        if lang in ('en','de'):first_ids.append(identity)
        if backend=='inspect':
            group=groups.setdefault(lang,{'inputs':[],'expected':{},'dependencies':[]})
            group['inputs'].append(str(result/f'{task["id"]}.samples.jsonl'));group['dependencies'].append((identity,'success'))
            key=task.get('aggregate_task',task['id']);expected=group['expected'].setdefault(key,{'samples':0,'passes':task['passes']})
            expected['samples']+=len(task.get('sample_ids',[])) or task['samples']
    for lang,g in groups.items():add(f'kolibri1.{lang}.merge','merge',{'priority':100,'inputs':g['inputs'],'expected':g['expected'],'output':str(output/f'{lang}.metrics.json')},g['dependencies'])
    store.backup(output/f'queue-before-insertion-{int(time.time())}.sqlite')
    for j in jobs:store.add(j['id'],j['kind'],j['config'],j['depends'],j['max_attempts'],held=True)
    with store.transaction() as db:
        # Existing training cannot overtake this evaluation; user-held jobs stay held.
        for name in handoff['temporarily_held']:
            for dep in all_ids:db.execute('insert or ignore into dependencies values(?,?,?)',(name,dep,'terminal'))
            db.execute("update jobs set held=0 where id=? and state='pending'",(name,))
        db.executemany('update jobs set held=0 where id=?',[(j['id'],) for j in jobs])
    write(output/'scheduled-plan.json',{'jobs':jobs,'database':str(store.path),'first_group':first_ids,'eval_jobs':all_ids,'active_training_predecessors':active_train})
    refresh_backup(store);store.backup(output/'queue.released.sqlite')
    return {'jobs':len(jobs),'english':len(en),'german':len(de),'other':len(others),'predecessors':active_train}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ['output','database','model','server_python','euroeval_python','cuda_home']:p.add_argument(arg)
    print(prepare(**vars(p.parse_args())))
