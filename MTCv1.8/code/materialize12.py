import json,gzip,os
from pathlib import Path
from mtc_direct_workers import digest as sha,write_json as save
def materialize_component(c):
    stage=WORK/'inputs'/c['name'];stage.mkdir(parents=True,exist_ok=True)
    receipt=WORK/'materialized'/ (c['name']+'.json');receipt.parent.mkdir(parents=True,exist_ok=True)
    if receipt.exists():
        for n,h in json.loads(receipt.read_text()).items():
            if sha(stage/n)!=h:raise ValueError('Staged source changed')
        return
    sources=[WORK/'downloads'/c['repo_id'].split('/')[-1]/f for f in c['files']]
    expected=[Path(p).name.split('__',1)[1] for p in c['tokenized_parts']]
    if c['mode']=='copy':
        for src,n in zip(sources,expected):
            p=stage/n
            if not p.exists():p.symlink_to(src.resolve())
    else:
        # HF chat shards are shuffled. Restore the producer provenance pair order,
        # emitting clean then corrupted, using published chat values unchanged.
        import sqlite3
        import tempfile
        fd,temporary=tempfile.mkstemp(prefix=c['name']+'-',suffix='.sqlite')
        os.close(fd);dbpath=Path(temporary)
        db=sqlite3.connect(dbpath);db.execute('PRAGMA journal_mode=OFF');db.execute('PRAGMA synchronous=OFF')
        db.execute('CREATE TABLE rows(pair TEXT, variant TEXT, payload TEXT, PRIMARY KEY(pair,variant)) WITHOUT ROWID')
        for src in sources:
            with gzip.open(src,'rt',encoding='utf-8') as f:
                for line in f:
                    row=json.loads(line);meta=row['metadata']
                    if meta['split']!='train':raise ValueError('Heldout row in train input')
                    db.execute('INSERT INTO rows VALUES (?,?,?)',(meta['pair_id'],meta['variant'],line))
        db.commit();handles=None;count=0
        provenance=WORK/'downloads'/c['repo_id'].split('/')[-1]/'provenance/train.pairs.jsonl.gz'
        try:
            with gzip.open(provenance,'rt',encoding='utf-8') as pairs:
                for line in pairs:
                    pair=json.loads(line)
                    for variant in ('clean','corrupted'):
                        found=db.execute('SELECT payload FROM rows WHERE pair=? AND variant=?',(pair['pair_id'],variant)).fetchone()
                        if found is None:raise ValueError('Missing published pair variant '+variant)
                        if count%50000==0:
                            if handles:handles.close()
                            index=count//50000
                            if index>=len(expected):raise ValueError('Too many DaLA rows')
                            handles=gzip.open(stage/expected[index],'wt',encoding='utf-8',compresslevel=1)
                        handles.write(found[0]);count+=1
        finally:
            if handles:handles.close()
            db.close()
            dbpath.unlink()
        if count!=c['rows']:raise ValueError(f'DaLA row count {count} != {c["rows"]}')
    if {p.name for p in stage.iterdir()}!=set(expected):raise ValueError('Source shard inventory mismatch')
    save(receipt,{n:sha(stage/n) for n in expected})
