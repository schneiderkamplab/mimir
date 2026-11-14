"""Freeze portable DFM15 additions and repair policy for MTC v1.8."""
from pathlib import Path
import sys,json,ast,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
from mtc_direct_workers import digest,write_json
ROOT=Path(__file__).resolve().parents[1];V=ROOT/'MTCv1.8';W=ROOT/'builds/MTCv1.8-direct'
def load(p):return json.loads(Path(p).read_text())
def main():
 h=Path(sys.argv[1]);q=h/'data/rebuild_hf_dfm/serial-queue';code=V/'code';code.mkdir(parents=True,exist_ok=True)
 m=dict(target='MTCv1.8 = DFM15',epochs=3,sources={},layers={},code_origins={},repairs=[]);hints={}
 def vend(name,source):
  data=source.read_bytes();(code/name).write_bytes(data);m['code_origins'][name]=dict(file=str(source.relative_to(h)),sha256=digest(source))
 for name in ('adapter.py','sampler.py'):vend(name,q/'dfm12/code'/name)
 vend('native_reasoning.py',h/'dfm14/native_reasoning.py')
 vend('template.jinja',q/'dfm12/template.jinja')
 text=(code/'template.jinja').read_text();old="thinking_text and loop.index0 > ns_turn.last_user_idx and message.get('tool_calls')";new="thinking_text and loop.index0 > ns_turn.last_user_idx and (message.get('tool_calls') or (enable_thinking is defined and enable_thinking))"
 if text.count(old)!=1:raise ValueError('Native template precondition changed')
 (code/'native-template.jinja').write_text(text.replace(old,new))
 original=(h/'dfm12/build_training.py').read_text();tree=ast.parse(original)
 function=next(ast.get_source_segment(original,n) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='merge_epoch')
 (code/'reference_merge.py').write_text('import numpy as np\nFIELDS=("inst_start","inst_len","resp_start","resp_len")\nCHUNK=1000000\n'+function+'\n')
 m['code_origins']['reference_merge.py']=dict(file='dfm12/build_training.py',sha256=digest(h/'dfm12/build_training.py'),extracted_functions=['merge_epoch'])
 # Freeze only the audited materialization functions; no scheduler imports or sibling code dependencies.
 for v,names,filename in [(12,['materialize_component'],'materialize12.py'),(13,['rows','materialize_one'],'materialize13.py')]:
  source=h/('scripts/rebuild_dfm12_hf.py' if v==12 else 'scripts/rebuild_dfm13_15_hf.py');tree=ast.parse(source.read_text())
  functions='\n\n'.join(ast.get_source_segment(source.read_text(),n) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names)
  header='import json,gzip,os\nfrom pathlib import Path\nfrom mtc_direct_workers import digest as sha,write_json as save\n'
  (code/filename).write_text(header+functions+'\n');m['code_origins'][filename]=dict(file=str(source.relative_to(h)),sha256=digest(source),extracted_functions=names)
 for v in (12,13,14):
  c=load(h/f'config/data/dfm{v}_hf_rebuild.json');assert load(q/f'dfm{v}/verified.json')['status']=='matched'
  components=[];packages={}
  for repo,p in c['packages'].items():
   files={}
   for rel,spec in p['files'].items():
    d=dict(kind='hf',repo=repo,revision=p['revision'],file=rel);key=hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()[:24]
    m['sources'][key]=dict(d,size=spec['bytes'],sha256=spec['sha256']);files[rel]=key
    hints[key]=str(q/f'dfm{v}/downloads'/(repo.split('/')[-1] if v==12 else repo.replace('/','--'))/rel)
   packages[repo]=dict(revision=p['revision'],files=files)
  for component in c['components']:
   d={k:component[k] for k in ('name','files','repeat','rows') if k in component}
   d['repo_id']=component.get('repo_id',component['hf_repo_id'])
   d['tasks']=[Path(p).name for p in component['tokenized_parts']]
   d['tokenized_parts']=d['tasks']
   if v==12:d['mode']=component['mode'];d['cap']=4096
   else:d.update(cap=component['cap'],part_rows=component['part_rows'],tasks=component['tasks'])
   components.append(d)
  m['layers'][str(v)]=dict(components=components,packages=packages)
 c=load(h/'config/data/dfm15_hf_rebuild.json');assert load(q/'dfm15/verified.json')['status']=='matched'
 m['repairs']=[{k:v for k,v in e.items() if k!='path'} for e in c['repair_inventory_reference']['parts']]
 m['tokenizer_info']={k:v for k,v in c['tokenizer_info'].items() if k not in ('tokenizer_path','tokenizer_path_base')}
 m['code_sha256']={p.name:digest(p) for p in code.iterdir() if p.is_file()}
 write_json(V/'direct-source-manifest.json',m);write_json(W/'cache-hints.json',hints)
 print('Frozen',len(m['sources']),'inputs;',sum(len(c['tasks']) for l in m['layers'].values() for c in l['components']),'addition tasks;',len(m['repairs']),'repair targets',flush=True)
if __name__=='__main__':main()
