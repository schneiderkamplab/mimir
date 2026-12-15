from mimir.scheduling import idle


def test_external_process_blocks_even_when_utilization_zero(monkeypatch):
    def query(fields, section):
        return [['0','uuid','7500','0']] if section == 'gpu' else [['uuid','123']]
    monkeypatch.setattr(idle,'query',query)
    assert not idle.available(['0'])[0]
    assert idle.available(['0'],{123})[0]
    assert not idle.available(['1'])[0]


def test_idle_memory_and_utilization_guard(monkeypatch):
    row=['0','uuid','0','0']
    monkeypatch.setattr(idle,'query',lambda fields, section: [row] if section=='gpu' else [])
    assert idle.available(['0'])[0]
    row[2]='2000'
    assert not idle.available(['0'])[0]
    row[2]='0';row[3]='90'
    assert not idle.available(['0'])[0]


def test_gpu_workers_claim_only_their_tasks(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from mimir.scheduling.store import Store
    store=Store(tmp_path/'queue.sqlite')
    for gpu in range(8):
        store.add(f'eval{gpu}','eval',{'server':{'gpus':str(gpu)},'resources':[f'gpu:{gpu}']})
    store.add('train','train',{})
    def claim(gpu):
        return store.claim(predicate=lambda j: j['kind']=='eval' and j['config']['server']['gpus']==str(gpu))
    with ThreadPoolExecutor(8) as executor:
        jobs=list(executor.map(claim,range(8)))
    assert {j['id'] for j in jobs}=={f'eval{g}' for g in range(8)}
    assert next(r for r in store.rows() if r['id']=='train')['attempt']==0


def test_monitor_reports_wait_reason(tmp_path):
    import json
    import time
    from mimir.scheduling.store import Store
    from mimir.scheduling.monitor import render
    store=Store(tmp_path/'queue.sqlite')
    (tmp_path/'idle-status.json').write_text(json.dumps({'state':'waiting_for_gpus','time':time.time(),'reason':'external PIDs'}))
    assert 'waiting_for_gpus' in render(store).caption


def test_repeated_backups_replace_only_after_success(tmp_path,monkeypatch):
    import pytest
    from mimir.scheduling.store import Store
    store=Store(tmp_path/'queue.sqlite')
    store.add('first','train',{},held=True)
    assert idle.refresh_backup(store)
    store.add('second','train',{},held=True)
    assert idle.refresh_backup(store)
    backup=tmp_path/'queue.backup.sqlite'
    assert len(Store(backup).rows())==2
    before=backup.read_bytes()
    def fail(path):
        path.write_text('partial')
        raise OSError('full disk')
    monkeypatch.setattr(store,'backup',fail)
    with pytest.warns(RuntimeWarning,match='previous snapshot retained'):
        assert not idle.refresh_backup(store)
    assert backup.read_bytes()==before
    assert not list(tmp_path.glob('*.partial'))


def test_worker_crash_does_not_exit_coordinator(tmp_path,monkeypatch):
    import pytest
    from mimir.scheduling.store import Store
    store=Store(tmp_path/'queue.sqlite')
    store.add('eval','eval',{})
    store.add('train','train',{},[('eval','terminal')])
    monkeypatch.setattr(idle,'available',lambda *a:(True,'idle'))
    monkeypatch.setattr(idle.time,'sleep',lambda *a:None)
    launched=[]
    class CrashedWorker:
        def __init__(self,*a,**kw):
            launched.append(True)
            j=store.claim(predicate=lambda j:j['kind']=='eval')
            store.finish(j['owner'],False,{'error':'worker crashed'})
        def wait(self):return 1
    monkeypatch.setattr(idle.subprocess,'Popen',CrashedWorker)
    def run_job(store,*args,**kwargs):
        j=store.claim(predicate=kwargs['predicate'])
        if not j:return False
        store.finish(j['owner'],True,{})
        return True
    monkeypatch.setattr(idle,'run_one',run_job)
    with pytest.warns(RuntimeWarning,match='recovering dead owners'):
        idle.run(store.path,['0'],poll=.001,quiet_polls=1)
    assert launched and store.rows()[1]['state']=='succeeded'


def test_idle_gpu_steals_ready_work_with_atomic_snapshot(tmp_path):
    import json
    from mimir.scheduling.store import Store
    store=Store(tmp_path/'queue.sqlite')
    for i in range(2):
        store.add(f'eval{i}','eval',{'allow_gpu_reassignment':True,
            'server':{'gpus':'0','port':18100},'resources':['gpu:0','judge']})
    job=store.claim(predicate=lambda j:idle.eligible_on_gpu(j,'3'),configure=lambda c:idle.assign_gpu(c,'3'))
    assert job['config']['server']=={'gpus':'3','port':18103}
    with store.connect() as db:
        snapshot=json.loads(db.execute('select config from attempts where token=?',(job['owner'],)).fetchone()[0])
        assert snapshot==job['config']
        assert {r[0] for r in db.execute('select name from resources')}=={'gpu:3','judge'}
    assert store.claim(predicate=lambda j:idle.eligible_on_gpu(j,'4'),configure=lambda c:idle.assign_gpu(c,'4')) is None
    assert json.loads(store.rows()[1]['config'])['server']['gpus']=='0'
    assert not idle.eligible_on_gpu({'kind':'eval','config':{'server':{'gpus':'0'}}},'3')
    assert not idle.eligible_on_gpu({'kind':'eval','config':{'allow_gpu_reassignment':True,'server':{'gpus':'0,1'}}},'3')
