"""Reproducible portability migration, applied after the historical patches."""
from pathlib import Path
import json
import shutil


def apply(scripts):
    scripts = Path(scripts)
    helper = Path(__file__).resolve().parents[1] / 'MTCv1/scripts/mtc_portable.py'
    if helper.resolve() != (scripts / helper.name).resolve():
        shutil.copyfile(helper, scripts / helper.name)
    for name in ('queue_dfm_hf_rebuild.py', 'rebuild_dfm5_acquire.py'):
        p = scripts / name
        s = p.read_text().replace('return json.loads(path.read_text())',
            'from scripts.mtc_portable import load as portable_load\n    return portable_load(path)')
        p.write_text(s)
    p = scripts / 'queue_dfm_hf_rebuild.py'
    s = p.read_text()
    start = s.index('def compare(queue, version=1):')
    end = s.index('\ndef ', start + 5)
    s = s[:start] + "def compare(queue, version=1):\n    from scripts.mtc_portable import compare_sample\n    compare_sample(ROOT, queue, version, SAMPLE_EPOCHS.get(version, 4))\n\n" + s[end:]
    p.write_text(s)
    p = scripts / 'replay_dfm_serial.py'
    s = p.read_text().replace("def write_json(path, value):\n", "def write_json(path, value):\n    from scripts.mtc_portable import metadata\n    value = metadata(value)\n")
    p.write_text(s)
    p = scripts / 'rebuild_dfm5.py'
    p.write_text(p.read_text().replace("p.resolve().parent == ROOT / 'data/tokenized_original_sapient'", "p.resolve().parent == (ROOT / 'data/tokenized_original_sapient').resolve()"))
    s = p.read_text().replace("if load(queue / f'dfm{version}/verified.json').get('status') != 'matched':", "if not status_ok(queue / f'dfm{version}/verified.json'):")
    p.write_text(s)
    for version in (6, 7, 8):
        p = scripts / f'rebuild_dfm{version}.py'; s = p.read_text()
        start = s.index('def recover_lock(work):')
        end = s.index('\ndef ', start + 5)
        s = s[:start] + '''def recover_lock(work):
    # Frozen inventories are authoritative in both reference and no-reference modes.
    if not status_ok(work.parent / 'dfmPREVIOUS/verified.json'):
        raise ValueError('Predecessor must be verified')
    cfg = load(CONFIG)
    missing = [t['path'] for t in cfg['tasks']
               if t.get('path') and not Path(t['path']).exists()]
    if missing:
        raise ValueError(f'Frozen lock references absent paths: {missing[:3]}')
    write_json(work / 'recovery-inventory.json', dict(
        tasks=[t['task'] for t in cfg['tasks']], missing=[],
        scope='adopted frozen inventory; historical trees are comparison-only'))

'''.replace('PREVIOUS', str(version-1)) + s[end:]
        start = s.index("    tokenizer = Path(hf_hub_download(cfg['tokenizer_repo']")
        end = s.index('\n    definition = load(tokenizer)',start)
        s=s[:start]+"    from scripts.mtc_portable import resolve_tokenizer\n    tokenizer = resolve_tokenizer(ROOT, cfg)"+s[end:]
        s=s.replace("if info.read_bytes() != (BASE / 'tokenizer_info.json').read_bytes():", "if load(info) != load(BASE / 'tokenizer_info.json'):")
        p.write_text(s)
    p=scripts/'tokenize_hrm_hf.py';s=p.read_text().replace('info = dict(tokenizer_path=str(args.tokenizer_path), template_mode="Hrm",','info = dict(template_mode="Hrm",');p.write_text(s)
    p=scripts/'tokenize_chat_template.py';s=p.read_text();s='\n'.join(l for l in s.split('\n') if '"tokenizer_path": os.path.relpath' not in l and '"tokenizer_path_base":' not in l);p.write_text(s)


def patch_sampler(tree):
    p=Path(tree)/'data_io/sample_tokenized.py';s=p.read_text()
    old='        tokenizer_info = json.load(f)'
    if "tokenizer_info.pop('tokenizer_path'" not in s:
        s=s.replace(old,old+"\n    tokenizer_info.pop('tokenizer_path', None)\n    tokenizer_info.pop('tokenizer_path_base', None)")
    p.write_text(s)


def portable_json(value, old_root):
    if isinstance(value, dict):
        return {k: portable_json(v, old_root) for k,v in value.items()
                if k not in ('tokenizer_path','tokenizer_path_base')}
    if isinstance(value,list):
        return [portable_json(v,old_root) for v in value]
    if isinstance(value,str):
        return value.replace(str(old_root), '${MTC_ROOT}')
    return value
