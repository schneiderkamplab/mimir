import json,gzip,os
from pathlib import Path
from mtc_direct_workers import digest as sha,write_json as save
def rows(path):
 if path.suffix=='.parquet':
  import pyarrow.parquet as pq
  for batch in pq.ParquetFile(path).iter_batches(batch_size=256):yield from batch.to_pylist()
 else:
  opener=gzip.open if path.name.endswith('.gz') else open
  with opener(path,'rt',encoding='utf-8') as f:
   for line in f:
    if line.strip():yield json.loads(line)

def materialize_one(v,c):
 w=work(v);receipt=w/'materialized'/(c['name']+'.json');receipt.parent.mkdir(parents=True,exist_ok=True)
 folder=w/('inputs-capped' if c['cap'] else 'inputs-full');folder.mkdir(exist_ok=True)
 if receipt.exists():
  for n,h in load(receipt)['files'].items():
   if sha(folder/n)!=h:raise ValueError('Materialized input changed')
  return
 files=[w/'downloads'/c['hf_repo_id'].replace('/','--')/f for f in c['files']]
 handles=None;count=0;index=-1;parts={};nfiles=len(files)
 try:
  for file_i,src in enumerate(files):
   for row in rows(src):
    if 'messages_json' in row:
     row=dict(row,messages=json.loads(row['messages_json']),tools=json.loads(row.get('tools_json') or '[]'))
     row['target_message_index']=max(i for i,m in enumerate(row['messages']) if m['role']=='assistant')
    if 'dala' in c['name']:
     if row.get('split')!='train':raise ValueError('Heldout DaLA row')
     if v==13:
      desired='recovery' if '_recovery_' in c['name'] else 'baseline'
      if row.get('publication_pool','baseline')!=desired:continue
    if c['name']=='setur_fo_instruct':
     row={'messages':[{'role':'user','content':row['instruction']},{'role':'assistant','content':row['output']}],'target_message_index':1}
    new=(file_i if v==14 else count//c['part_rows'])
    if c['name'] in ('setur_fo_instruct','hendrycks_math_worked'):new=0
    if new!=index:
     if handles:handles.close()
     index=new
     if index>=len(c['tasks']):raise ValueError('More source shards than reference '+c['name'])
     path=folder/c['tasks'][index];opener=gzip.open if path.name.endswith('.gz') else open
     handles=opener(path,'wt',encoding='utf-8');parts[path.name]=path
    handles.write(json.dumps(row,ensure_ascii=False)+'\n');count+=1
 finally:
  if handles:handles.close()
 if set(parts)!=set(c['tasks']):raise ValueError('Missing source shards '+c['name'])
 save(receipt,{'rows':count,'files':{n:sha(p) for n,p in parts.items()}})
