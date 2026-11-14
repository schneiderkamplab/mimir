"""Compile portable MTC v1.5 inputs and frozen code from verified DFM11 lineage."""
import json,hashlib,subprocess,sys,shutil
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from mtc_direct_workers import digest,write_json
ROOT=Path(__file__).resolve().parents[1]
V=ROOT/'MTCv1.5';WORK=ROOT/'builds/MTCv1.5-direct'
def load(p):return json.loads(Path(p).read_text())
def main():
 h=Path(sys.argv[1]).resolve();q=h/'data/rebuild_hf_dfm/serial-queue';a10=h/'data/rebuild_hf_dfm/dfm10-hf-v2'
 assert load(q/'dfm11/verified.json')['status']=='matched'
 cfg={v:load(h/f'config/data/dfm{v}_hf_rebuild.json') for v in (9,11)};cfg[10]=load(q/'dfm10-hf-v2/hf_recipe.json')
 m=load(ROOT/'MTCv1/direct-source-manifest.json');hints=load(ROOT/'builds/MTCv1-direct/cache-hints.json')
 final={p.name for p in (q/'dfm11/union').iterdir() if p.is_dir()}
 # Historical metadata entries in base lists are not tasks.
 owners={p.name: str(p.resolve()) for p in (q/'dfm11/union').iterdir() if p.is_dir()}
 by_name={t['name']:t for t in m['tasks']}
 base=[]
 for name,path in owners.items():
  if any('/'+part+'/' in path for part in ('dfm9','dfm10-hf-v2','dfm11')):continue
  original=Path(path).name
  if original not in by_name and name in by_name:original=name
  if original not in by_name:raise ValueError('Unknown inherited task '+name+' -> '+original)
  base.append(dict(by_name[original],name=name))
 m['tasks']=base
 m.update(target='MTCv1.5 = DFM11',epochs=10,seed=0)
 for key in ('expected_output_sha256','prefix_sha256','template_revision'):m.pop(key,None)
 m['extra']={};origins={};code=V/'code';code.mkdir(parents=True,exist_ok=True)
 def pin(name,rel,revision=None,repo=h):
  data=subprocess.check_output(['git','show',f'{revision}:{rel}'],cwd=repo) if revision else (repo/rel).read_bytes()
  (code/name).write_bytes(data);origins[name]=dict(project='data_io' if repo.name=='data_io' else 'HRM-Text',file=rel,revision=subprocess.check_output(['git','rev-parse',revision],cwd=repo,text=True).strip() if revision else 'verified-rebuild-working-tree',sha256=hashlib.sha256(data).hexdigest());return name
 def source(repo,revision,rel,size,sha,path):
  desc=dict(kind='hf',repo=repo,revision=revision,file=rel)
  key=hashlib.sha256(json.dumps(desc,sort_keys=True).encode()).hexdigest()[:24]
  m['sources'][key]=dict(desc,size=size,sha256=sha);hints[key]=str(path);return key
 def package(repo,revision,files,root):
  return {rel:source(repo,revision,rel,x.get('bytes',x.get('size')),x['sha256'],root/rel) for rel,x in files.items()}
 # Retain code by value: no sibling code is imported at build time.
 for v in (9,10,11):
  rev=cfg[v]['adapter_revision'];pin(f'adapter{v}.py','scripts/tokenize_chat_template.py',rev)
  pin(f'template{v}.jinja','chat_templates/gemma4_native_chat.jinja',cfg[v]['template_revision'],h/'data_io')
 pin('native10.py','scripts/tokenize_chat_template.py',cfg[10]['native_adapter_revision'])
 pin('prefix.yaml','prefix_config_dfm11.yaml',cfg[11]['data_io_revision'],h/'data_io')
 pin('sampler.py','sample_tokenized.py',cfg[11]['data_io_revision'],h/'data_io')
 # DFM9 conversion, preserving the windowed SWE source's ordered member boundaries.
 packs={}
 for repo,spec in cfg[9]['acquisitions'].items():
  root=q/'dfm9/acquisitions'/(repo.replace('/','--')+'--'+spec['revision'][:12])
  packs[spec['friendly']]=dict(kind=spec['kind'],files=package(repo,spec['revision'],spec['files'],root))
 for name in ('convert_dfm9_new_sources.py','convert_nemotron_swe_windowed.py','convert_dfm9_extension.py'):
  pin(name,'scripts/'+name,cfg[9]['converter_revision'])
 # Constants only; no imports of the historical scheduler.
 import ast
 tree=ast.parse((h/'scripts/rebuild_dfm9.py').read_text())
 offsets=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SWE_SHARD_OFFSETS' for t in n.targets))
 selected=[t for t in cfg[9]['tasks'] if t['task'] in final and '/dfm9/' in owners[t['task']]]
 m['extra']['dfm9']=dict(packages=packs,tasks=selected,offsets=offsets)
 for t in selected:m['tasks'].append(dict(name=t['task'],adapter='dfm9',extra='dfm9',file=t.get('output'),members=t.get('members')))
 # Public DFM10 exports: independently unpack from pinned gzip payloads.
 receipts=load(a10/'acquisition-progress.json')['repositories'];packages={}
 needed={t['hf_provenance'].get('repo_id') for t in cfg[10]['tasks'] if t['task'] in final}
 for r in receipts:
  repo=r['repo_id']
  if repo not in needed:continue
  files={x['file']:x for x in r['files']};p=Path(r['download_path'])
  files['metadata/manifest.json']=dict(bytes=(p/'metadata/manifest.json').stat().st_size,sha256=r['manifest_sha256'])
  packages[repo]=dict(revision=r['revision'],files=package(repo,r['revision'],files,p))
 pin('materialize_dfm10_hf.py','scripts/materialize_dfm10_hf.py')
 # Strip only host helper imports; keep transformation functions byte-for-byte.
 s=(code/'materialize_dfm10_hf.py').read_text();s=s[:s.index('\ndef run(')]
 s='\n'.join(line for line in s.splitlines() if not line.startswith(('ROOT =','sys.path.insert','from scripts.')))+'\n'
 (code/'materialize10.py').write_text(s);(code/'materialize_dfm10_hf.py').unlink()
 # Five upstream-only inputs, all pinned by the successful reconstruction.
 upstream={}
 for r in load(a10/'upstream/acquisition-receipt.json'):
  upstream[r['name']]=package(r['repo_id'],r['revision'],{x['path']:x for x in r['downloaded']},a10/'upstream'/r['name'])
 for name in ('alexandra','medical','synthetic_values_model_charter'):
  pin(name+'.py','scripts/prepare_dfm10_'+name+'.py','ccbb215')
 ten=[]
 for original in cfg[10]['tasks']:
  if original['task'] not in final or '/dfm10-hf-v2/' not in owners[original['task']]:continue
  t={k:original[k] for k in ('task','component','native')};p=original['hf_provenance']
  t['input']={k:v for k,v in p.items() if k in ('repo_id','revision','source_file','format','empty_task','agreement_exception')}
  if p.get('agreement_exception'):
   # Agreement derivatives are the explicitly permitted private DBC input.
   path=Path(p['path']);rel='dbc/repaired/'+path.name
   key=hashlib.sha256(rel.encode()).hexdigest()[:24]
   m['sources'][key]=dict(kind='agreement',file=rel,size=path.stat().st_size,sha256=p['sha256']);hints[key]=str(path);t['input']['source']=key
  if p.get('repo_id') and p['format']=='original':
   if 'dolci' not in t['component']:t['input']['file']=Path(p['path']).name
  ten.append(t)
  m['tasks'].append(dict(name=t['task'],adapter='native10' if t['native'] or t['component'] in ('deepdive','dolci_tool_use_repaired','nemotron_swe_repaired') else 'dfm10',extra='dfm10',file=t['task'],max_seq_len=4096 if t['native'] or t['component'] in ('deepdive','dolci_tool_use_repaired') else None,preserve_first_user=t['native']))
 for name in ('repair_dolci_tool_use.py','prepare_dfm7_special_sources.py','build_dolci_tool_use_tokenizer_staging.py'):
  pin(name,'scripts/'+name,'ccbb215')
 # DOLCI raw inputs already occur in the inherited MTC source DAG.
 dolci={}
 for x in load(h/'config/data/dfm7_hf_rebuild.json')['inputs'].values():
  if x.get('friendly') in ('dolci_instruct_sft_tool_use','dolci_instruct_sft_tool_use_sa'):
   path=Path(x['path']);matches=[k for k,s in m['sources'].items() if s.get('sha256')==x['sha256']]
   assert len(matches)==1;dolci[x['friendly']+'/'+x['rel']]=matches[0]
 m['extra']['dfm10']=dict(packages=packages,upstream=upstream,tasks=ten,dolci=dolci)
 # DFM11 public repairs plus deterministic FineInstructions balancing.
 packs={}
 for repo,r in cfg[11]['acquisitions'].items():
  root=q/'dfm11/acquisitions'/(repo.replace('/','--')+'--'+r['revision'][:12])
  if not root.exists():root=q/'dfm11/exports_dfm11'/repo.split('/')[-1]
  packs[repo.split('/')[-1]]=package(repo,r['revision'],r['files'],root)
 pin('fineinstructions.py','scripts/prepare_dfm11_fineinstructions_english.py',cfg[11]['builder_revision'])
 import yaml
 fine=yaml.safe_load((h/'config/data/dfm11_fineinstructions_english.yaml').read_text())
 m['extra']['dfm11']=dict(packages=packs,seed=fine['seed'])
 for t in cfg[11]['tasks']:m['tasks'].append(dict(name=t['task'],adapter='dfm11',extra='dfm11',file=t['family']+'/'+t['rel'],max_seq_len=4096,preserve_first_user=False))
 print('Inventory',len(m['tasks']),len(final),'missing', sorted(final-{t['name'] for t in m['tasks']})[:10],flush=True)
 assert len(m['tasks'])==len(final)==16023 and {t['name'] for t in m['tasks']}==final
 m['tokenizer_info']={k:v for k,v in cfg[11]['tokenizer_info'].items() if k!='tokenizer_path'}
 # Remove development-only references from retained DFM9 descriptors.
 for t in m['extra']['dfm9']['tasks']:t.pop('reference',None)
 m['expected_output_sha256']=digest(V/'expected_dfm11.json')
 m['prefix_sha256']=digest(code/'prefix.yaml')
 m['code_origins']=origins
 m['tasks'].sort(key=lambda t:t['name']);m['code_sha256']={p.name:digest(p) for p in code.iterdir() if p.is_file()}
 write_json(V/'direct-source-manifest.json',m);write_json(WORK/'cache-hints.json',hints)
 print('Frozen',len(m['tasks']),'tasks;',len(m['sources']),'inputs')
if __name__=='__main__':main()
