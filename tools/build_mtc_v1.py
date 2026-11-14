"""Build MTC v1 (the full DFM8 corpus) from scratch inside this repository.

MTC v1 corresponds to the complete DFM8 training corpus. Mimir v1 is the DFM8
XL EMA step_1650000 checkpoint (verified mapping, 2026-10-20), and the DFM8
union is the DFM7 union plus 69 additions, so the corpus spans the whole
DFM1-8 lineage. This driver reconstructs that lineage entirely from Hugging
Face packages plus the two agreement-based datasets (DBC, Lex.dk), using the
machinery vendored under MTCv1/ (verified serial rebuild recipes, era pins
resolvable through the vendored git bundles). It never reads HRM-Text data as
an input: HRM-Text trees appear only as read-only comparison references, and
the two agreement datasets come from a caller-supplied directory.

Actions:
  build        the whole pipeline: materialize + acquire + rebuild + receipt
  materialize  create builds/MTCv1 from the vendored bundles and tree
  acquire      download DFM1, DFM5, and DFM6/7/8 pinned acquisitions from HF
  rebuild      run the serial queue generations 1..8 (enable + run each)
  validate     check the rebuilt DFM8 sample against the V1 contract
  receipt      validate and write the provenance record
  status       print queue rows and verification receipts
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
VENDOR = REPO / 'MTCv1'
BUILDS = REPO / 'builds'
TREE = BUILDS / 'MTCv1'
QUEUE = TREE / 'data/rebuild_hf_dfm/serial-queue'
REBUILD_ROOT = TREE / 'data/rebuild_hf_dfm'
LATER = REBUILD_ROOT / 'later-acquisition'
EPOCHS = {1: 4, 2: 4, 3: 4, 4: 5, 5: 5, 6: 5, 7: 6, 8: 7}
BUILD_ROOT_MARKER = '${MTC_ROOT}'
# Task-name prefixes whose content exists only through the DBC/Lex.dk
# agreement datasets (docs/mimir-training-corpus-collections.json).
AGREEMENT_PREFIXES = ('dbc__', 'dbc_repaired__', 'lexdk__')
# Read-only comparison references composed into builds/MTCv1/data (the queue
# writes only under data/rebuild_hf_dfm).
REFERENCE_PATHS = [
    'tokenized_mixed', 'tokenized_original_sapient', 'filtered_sources',
    'sampled_dfm', 'sampled_dfm5',
    'tokenized_dfm5', 'tokenized_dfm6', 'tokenized_dfm6_direct_jinja',
    'tokenized_dfm7', 'tokenized_dfm7_jinja', 'dfm7_special_sources',
    'tokenized_dfm8', 'tokenized_dfm8_jinja', 'dfm8_special_sources',
    'tokenized_dfm3_common_pile_tasks',
    'tokenized_dfm4_paragraph_reorder_common_existing',
    'tokenized_dfm4_paragraph_reorder_dynaword_windows',
    'tokenized_dfm4_summarization',
    'converted_sources', 'converted_sources_dfm2_dynaword_tasks',
    'converted_sources_dfm3_common_pile_tasks',
    'converted_sources_dfm4_paragraph_reorder_dynaword_windows',
    'converted_sources_dfm4_summarization',
]
for version in (2, 3, 4, 6, 7, 8):
    REFERENCE_PATHS.append(f'sampled_dfm{version}')
ERA_REVISIONS = {
    'hrm': 'cd88c93830c9ff965c520621afb8993b8ee79ac5',
    'data_io': '0483afe9776c6b318a0005580cff4495578a2d67',
}
FIELDS = ('inst_start', 'inst_len', 'resp_start', 'resp_len')
CONDA_ROOT = Path(os.environ.get('MTC_CONDA_ROOT', '/home/ucloud/miniforge3'))
MTC_ENV_PYTHON = CONDA_ROOT / 'envs/mtc/bin/python'
MTC_PYTHON_VERSION = '3.13'
MTC_REQUIRED_VERSIONS = {'datasets': '4.8.5', 'numpy': '2.4.6', 'pyarrow': '24.0.0',
                         'tokenizers': '0.22.2', 'huggingface_hub': '1.19.0',
                         'jinja2': '3.1.6', 'yaml': '6.0.3'}


def load_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def run(argv, cwd=None, env=None):
    merged = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
              'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    if env:
        merged.update(env)
    return subprocess.run([str(a) for a in argv], cwd=cwd, check=True,
                          stdout=sys.stderr, env=merged)


def check_vendor(include_data=False):
    manifest = load_json(VENDOR / 'vendor_manifest.json')
    for rel, expected in manifest['files'].items():
        if rel.startswith('data/') and not include_data:
            continue
        path = VENDOR / rel
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f'Vendored artifact changed: {rel}')
    return manifest


def env_healthy():
    if not MTC_ENV_PYTHON.exists():
        return False
    check = ('import importlib\n'
             + ''.join(f'assert importlib.import_module("{m}").__version__ == "{v}", "{m}"\n'
                       for m, v in MTC_REQUIRED_VERSIONS.items()))
    proc = subprocess.run([MTC_ENV_PYTHON, '-c', check], capture_output=True, text=True)
    return proc.returncode == 0


def ensure_env():
    """Create the dedicated `mtc` conda environment from scratch if needed."""
    if env_healthy():
        return MTC_ENV_PYTHON
    conda = shutil.which('conda') or CONDA_ROOT / 'bin/conda'
    if not Path(conda).exists():
        raise ValueError(f'conda not found (set MTC_CONDA_ROOT): {conda}')
    run([conda, 'create', '-n', 'mtc', '-y', f'python={MTC_PYTHON_VERSION}'])
    run([MTC_ENV_PYTHON, '-m', 'pip', 'install', '-q', '-r',
         VENDOR / 'requirements.txt'])
    if not env_healthy():
        raise ValueError('mtc environment failed the pinned-version check')
    lock = subprocess.run([MTC_ENV_PYTHON, '-m', 'pip', 'freeze'],
                          capture_output=True, text=True, check=True).stdout
    (VENDOR / 'requirements.lock.txt').write_text(lock)
    return MTC_ENV_PYTHON


def materialize(reference_root, agreement_root, *, include_data=True):
    """Materialize the build tree: bundles -> git objects + vendored work tree.

    Both roots are optional. Without agreement sources the corpus is built
    without the DBC/Lex.dk families (recorded in agreement-status.json).
    Without a reference root the build runs self-contained: comparisons
    against the historical production trees are skipped and the frozen
    generation locks are adopted instead of re-derived.
    """
    check_vendor(include_data=include_data)
    if TREE.exists():
        raise ValueError(f'Build tree already exists: {TREE}')
    agreements = {'dbc': False, 'lexdk': False}
    if agreement_root is not None:
        for name in ('dbc', 'lexdk'):
            if (Path(agreement_root) / name).is_dir():
                agreements[name] = True
    if reference_root is not None and not any(agreements.values()):
        raise ValueError('Reference comparisons require the agreement sources '
                         '(the historical corpus contains them); pass '
                         '--agreement-root or drop --reference-root')
    TREE.mkdir(parents=True)
    run(['git', 'init', '-q', '.'], cwd=TREE)
    run(['git', 'fetch', '-q', str(VENDOR / 'hrm-text.bundle'),
         'refs/*:refs/mtc/hrm/*'], cwd=TREE)
    proc = subprocess.run(['git', 'rev-parse', '-q', '--verify',
                           f"{ERA_REVISIONS['hrm']}^{{commit}}"], cwd=TREE,
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise ValueError(f"Era revision does not resolve: hrm {ERA_REVISIONS['hrm']}")
    run(['git', 'clone', '-q', str(VENDOR / 'data_io.bundle'), 'data_io'], cwd=TREE)
    run(['git', 'checkout', '-q', ERA_REVISIONS['data_io']], cwd=TREE / 'data_io')
    proc = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=TREE / 'data_io',
                          capture_output=True, text=True)
    if proc.stdout.strip() != ERA_REVISIONS['data_io']:
        raise ValueError(f"Era revision does not resolve: data_io "
                         f"{ERA_REVISIONS['data_io']}")
    for item in ('scripts', 'config'):
        shutil.copytree(VENDOR / item, TREE / item)
    data = TREE / 'data'
    data.mkdir()
    for name in (('dfm7_special_sources', 'dfm8_special_sources') if include_data else ()):
        (data / name).symlink_to((VENDOR / 'data' / name).resolve())
    if any(agreements.values()):
        (data / 'downloads' / 'datasets').mkdir(parents=True, exist_ok=True)
        for name in ('dbc', 'lexdk'):
            if agreements[name]:
                (data / 'downloads' / 'datasets' / name).symlink_to(
                    (Path(agreement_root) / name).resolve())
    write_json(TREE / 'agreement-status.json', agreements)
    if reference_root is not None:
        # The special-source trees are already linked from the vendor copy
        # above; the remaining reference paths come from the HRM data tree.
        for rel in REFERENCE_PATHS:
            if rel in ('dfm7_special_sources', 'dfm8_special_sources'):
                continue
            source = Path(reference_root) / 'data' / rel
            if not source.exists():
                print(f'reference absent, skipping: {rel}', flush=True)
                continue
            (data / rel).parent.mkdir(parents=True, exist_ok=True)
            (data / rel).symlink_to(source.resolve())
    rebase_configs(agreements)
    from tools.mtc_portability import patch_sampler
    patch_sampler(TREE)
    write_json(TREE / 'materialize-receipt.json', dict(
        created=time.time(), hrm_revision=ERA_REVISIONS['hrm'],
        data_io_revision=ERA_REVISIONS['data_io'],
        reference_root=str(Path(reference_root).resolve()) if reference_root else None,
        agreement_root=str(Path(agreement_root).resolve()) if agreement_root else None,
        agreements=agreements,
        vendor_manifest_sha256=digest(VENDOR / 'vendor_manifest.json')))
    print(f'Materialized {TREE} (agreements: '
          f'{", ".join(n for n, ok in agreements.items() if ok) or "none"})', flush=True)


def rebase_configs(agreements):
    """Rewrite the frozen generation locks into the build tree.

    Absolute HRM-Text paths become build-tree paths. When agreement sources
    are excluded, the agreement-only task families are removed from the
    dfm6/dfm7/dfm8 locks so the downstream unions stay consistent with the
    shrunken dfm1 output.
    """
    reduced = not all(agreements.values())
    drop = [p for p, name in (('dbc__', 'dbc'), ('dbc_repaired__', 'dbc'),
                              ('lexdk__', 'lexdk')) if not agreements[name]]
    for name in ('dfm6_hf_rebuild.json', 'dfm7_hf_rebuild.json',
                 'dfm8_hf_rebuild.json'):
        path = TREE / 'config' / 'data' / name
        text = path.read_text().replace(BUILD_ROOT_MARKER, str(TREE))
        # Acquisition uses logical source names, not historical name-revision folders.
        lock = load_json(VENDOR / 'dfm1_input_lock.json')
        for source in lock['hf_sources']:
            revision = source.get('resolved_revision')
            if revision:
                prefix = 'dfm1-acquisition/downloads/' + source['name']
                text = text.replace(prefix + '-' + revision + '/', prefix + '/')
        if drop:
            cfg = json.loads(text)
            cfg['tasks'] = [t for t in cfg['tasks']
                            if not t['task'].startswith(tuple(drop))]
            if 'base' in cfg and 'tasks' in cfg.get('base', {}):
                cfg['base']['tasks'] = [t for t in cfg['base']['tasks']
                                        if not t.startswith(tuple(drop))]
            text = json.dumps(cfg, indent=2, sort_keys=True) + '\n'
        path.write_text(text)
    if reduced:
        excluded = ', '.join(drop)
        print(f'Reduced mode: task families excluded from the dfm6/dfm7/dfm8 '
              f'locks: {excluded}', flush=True)


def acquire_later(python):
    """Download the DFM6/DFM7/DFM8 pinned inputs into later-acquisition.

    Pins, allow patterns, and the snapshot friendly->repo mapping come from
    the vendored later_acquisition_pins.json (derived from the frozen
    generation locks at vendor time). Downloads land in the exact layout the
    vendored rebuild_dfm8.acquire() expects.
    """
    pins = load_json(VENDOR / 'later_acquisition_pins.json')
    LATER.mkdir(parents=True, exist_ok=True)
    (LATER / 'downloads').mkdir(exist_ok=True)
    manifest_path = LATER / 'manifest.json'
    manifest = load_json(manifest_path) if manifest_path.exists() else {'entries': []}
    by_repo = {e['repo_id']: e for e in manifest['entries']}
    script = f'''
import json, sys
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
api = HfApi()
for item in json.loads(sys.stdin.read()):
    info = api.dataset_info(item['repo'], revision=item['revision'], files_metadata=False)
    if info.sha != item['revision']:
        raise SystemExit(f'pin drift: {{item["repo"]}}')
    destination = Path({str(LATER / "downloads")!r}) / (item['repo'].replace('/', '--') + '--' + item['revision'][:12])
    if not (destination / '.mtcv1-complete').exists():
        snapshot_download(repo_id=item['repo'], repo_type='dataset',
                          revision=item['revision'], local_dir=destination,
                          allow_patterns=item['allow_patterns'],
                          cache_dir={str(LATER / "hf-cache")!r}, max_workers=4)
        (destination / '.mtcv1-complete').write_text('ok')
    print(json.dumps(dict(repo=item['repo'], revision=info.sha,
                          download_path=str(destination))), flush=True)
'''
    proc = subprocess.run([python, '-c', script], input=json.dumps(pins['pins']),
                          capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise ValueError(f'later-acquisition download failed: {proc.stderr[-2000:]}')
    for line in proc.stdout.splitlines():
        entry = json.loads(line)
        by_repo[entry['repo']] = dict(
            repo_id=entry['repo'], requested_revision=entry['revision'],
            resolved_revision=entry['revision'], status='downloaded',
            download_path=entry['download_path'], origins=['mtcv1-prefetch'],
            allow_patterns=None, revision_basis='registry_pin')
    manifest['entries'] = [by_repo[r] for r in sorted(by_repo)]
    write_json(manifest_path, manifest)
    wanted = {}
    for version in (7, 8):
        cfg = load_json(VENDOR / 'config' / 'data' / f'dfm{version}_hf_rebuild.json')
        if version == 7:
            for item in cfg['inputs'].values():
                wanted.setdefault(item['repo_id'], {})[item['rel']] = item['sha256']
        else:
            for repo, item in cfg['inputs'].items():
                wanted.setdefault(repo, {}).update(item['files'])
    for repo, files in sorted(wanted.items()):
        root = Path(by_repo[repo]['download_path'])
        for rel, sha in sorted(files.items()):
            if digest(root / rel) != sha:
                raise ValueError(f'{repo}/{rel}: payload differs from the lock')
    snapshots = TREE / 'data' / 'downloads' / 'datasets'
    snapshots.mkdir(parents=True, exist_ok=True)
    for item in pins['snapshots']:
        target = snapshots / item['friendly']
        if target.exists():
            continue
        target.symlink_to(Path(by_repo[item['repo']]['download_path']).resolve())
    print(f'later-acquisition: {len(manifest["entries"])} repos, '
          f'{sum(len(f) for f in wanted.values())} locked files verified', flush=True)


def acquire_dfm1(python):
    destination = REBUILD_ROOT / 'dfm1-acquisition'
    manifest_path = destination / 'dfm1-hf-inputs.json'

    def complete():
        if not manifest_path.exists():
            return False
        manifest = load_json(manifest_path)
        return manifest.get('status') == 'inputs_downloaded' and all(
            s.get('status') == 'downloaded'
            for s in manifest.get('hf_sources', []))

    if complete():
        print('dfm1-acquisition already complete', flush=True)
        return
    print('dfm1-acquisition incomplete; re-acquiring', flush=True)
    for attempt in range(1, 4):
        run([python, '-m', 'scripts.prepare_dfm_hf_replay',
             '--input-lock', str(VENDOR / 'dfm1_input_lock.json'),
             '--output', destination, '--download'], cwd=TREE)
        if complete():
            return
        print(f'dfm1-acquisition attempt {attempt} incomplete; '
              'retrying after backoff', flush=True)
        time.sleep(120)
    raise ValueError('dfm1-acquisition did not complete after 3 attempts')


def acquire_dfm5(python):
    destination = REBUILD_ROOT / 'dfm5-acquisition'
    manifest = destination / 'manifest.json'
    if manifest.exists():
        print('dfm5-acquisition already present', flush=True)
        return
    run([python, str(TREE / 'scripts/rebuild_dfm5_acquire.py'), '--root', destination],
        cwd=TREE)


def configure_tokenizers(source=None):
    """Resolve HF defaults; a single override selects Gemma by directory or HF ID."""
    from huggingface_hub import HfApi, hf_hub_download
    locks = load_json(VENDOR / 'tokenizer-lock.json')
    bpe = locks['bpe']
    fetched = Path(hf_hub_download(bpe['repo'], 'tokenizer.json',
        revision=bpe['revision'], local_dir=TREE / 'tokenizers/bpe/input'))
    if digest(fetched) != bpe['sha256']:
        raise ValueError('Pinned HF BPE tokenizer changed')
    definition = load_json(fetched)
    for key, value in bpe['compatibility_patch'].items():
        if key == 'model':
            definition[key].update(value)
        else:
            definition[key] = value
    semantic = hashlib.sha256(json.dumps(definition, sort_keys=True,
                                        ensure_ascii=False).encode()).hexdigest()
    if semantic != bpe['semantic_sha256']:
        raise ValueError('BPE compatibility definition differs from historical MTC')
    target = TREE / 'data_io/trained_tokenizers/bpe/tokenizer.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, definition)
    write_json(TREE / 'tokenizers/bpe/identity.json', dict(
        repo=bpe['repo'], revision=bpe['revision'], source_sha256=bpe['sha256'],
        semantic_sha256=semantic, sha256=digest(target)))
    selection_path = TREE / 'tokenizer-source.json'
    previous = load_json(selection_path) if selection_path.exists() else None
    if source is None and previous:
        selection = previous
    elif source is not None and Path(source).is_dir():
        supplied = Path(source) / 'tokenizer.json'
        if not supplied.is_file():
            raise ValueError('Tokenizer directory must contain tokenizer.json')
        selection = dict(kind='local', sha256=digest(supplied))
    else:
        repo, sep, revision = (source or locks['gemma4']['repo']).partition('@')
        if repo == locks['gemma4']['repo'] and not sep:
            revision = locks['gemma4']['revision']
        else:
            revision = HfApi().model_info(repo, revision=revision or 'main').sha
        selection = dict(kind='hf', repo=repo, revision=revision)
    if previous and previous != selection:
        raise ValueError('Tokenizer selection changed in an existing build')
    if selection['kind'] == 'local' and source is not None:
        destination = TREE / 'tokenizers/gemma4/input/tokenizer.json'
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(source) / 'tokenizer.json', destination)
    write_json(selection_path, selection)
    sys.path.insert(0, str(TREE))
    try:
        from scripts.mtc_portable import resolve_tokenizer
        resolve_tokenizer(TREE, load_json(TREE / 'config/data/dfm6_hf_rebuild.json'))
    finally:
        sys.path.pop(0)
    print('HF-default tokenizers resolved and historical identities verified', flush=True)


def acquire(python):
    acquire_dfm1(python)
    acquire_later(python)
    acquire_dfm5(python)


def queue_command(python, action, *extra):
    return [python, '-m', 'scripts.queue_dfm_hf_rebuild', action,
            '--queue', QUEUE, *extra]


def verified(version):
    path = QUEUE / f'dfm{version}/verified.json'
    return load_json(path).get('status') if path.exists() else None


def rebuild(python, until=8):
    if not (QUEUE / 'plan.json').exists():
        run(queue_command(python, 'init', '--acquisition',
                          REBUILD_ROOT / 'dfm1-acquisition'), cwd=TREE)
    for version in range(1, until + 1):
        state = verified(version)
        if state in ('matched', 'self-contained'):
            print(f'DFM{version} already {state}', flush=True)
            continue
        if version > 1:
            run(queue_command(python, f'enable-dfm{version}'), cwd=TREE)
        run(queue_command(python, 'run'), cwd=TREE)
        if verified(version) not in ('matched', 'self-contained'):
            plan = load_json(QUEUE / 'plan.json')
            row = next(r for r in plan['rows'] if r['version'] == version)
            raise ValueError(f'DFM{version} did not reach a terminal state: '
                             f'{row.get("error")}')
        expected = QUEUE / f'dfm{version}/expected-output.json'
        if expected.exists() and verified(version) == 'matched':
            target = VENDOR / 'config/data' / f'expected_dfm{version}.json'
            if target.exists() and load_json(target) != load_json(expected):
                raise ValueError('Refusing to replace a different expected-output baseline')
            shutil.copyfile(expected, target)
            shutil.copyfile(expected, TREE / 'config/data' / target.name)
            manifest = load_json(VENDOR / 'vendor_manifest.json')
            manifest['files'][target.relative_to(VENDOR).as_posix()] = digest(target)
            write_json(VENDOR / 'vendor_manifest.json', manifest)
        print(f'DFM{version} {verified(version)}', flush=True)


def validate_corpus(corpus, expected_epochs=None):
    from mimir.corpus.validation import validate_arrays
    from types import SimpleNamespace
    corpus = Path(corpus)
    metadata = load_json(corpus / 'metadata.json')
    unknown = set(metadata) - {'tokenizer_info', 'vocab_size', 'max_seq_len', 'total_length'}
    if unknown:
        raise ValueError(f'Unexpected corpus metadata fields: {sorted(unknown)}')
    if metadata.get('vocab_size') is not None:
        raise ValueError('vocab_size must live inside tokenizer_info, not the metadata root')
    tokenizer_info = metadata.get('tokenizer_info')
    if not isinstance(tokenizer_info, dict) or 'vocab_size' not in tokenizer_info:
        raise ValueError('Corpus metadata lacks a tokenizer_info vocab_size')
    if not isinstance(metadata.get('max_seq_len'), int) or metadata['max_seq_len'] < 2:
        raise ValueError('Corpus metadata lacks a usable max_seq_len')
    if not isinstance(metadata.get('total_length'), int) or metadata['total_length'] < 1:
        raise ValueError('Corpus metadata lacks a usable total_length')
    import numpy as np
    tokens = np.load(corpus / 'tokens.npy', mmap_mode='r')
    if tokens.ndim != 1 or tokens.dtype.kind not in 'iu':
        raise ValueError('tokens.npy must be an integer vector')
    vocab = tokenizer_info['vocab_size']
    window = 1 << 18
    span = max(tokens.shape[0] - window, 0)
    for offset in np.linspace(0, span, num=64).astype(np.int64):
        if int(tokens[offset:offset + window].max(initial=0)) >= vocab:
            raise ValueError('Sampled token ids exceed the declared vocabulary')
    epochs = sorted(int(p.name.split('_')[1]) for p in corpus.glob('epoch_*') if p.is_dir())
    if epochs != list(range(len(epochs))):
        raise ValueError(f'Epoch directories are not contiguous: {epochs}')
    if expected_epochs is not None and len(epochs) != expected_epochs:
        raise ValueError(f'Expected {expected_epochs} epochs, found {len(epochs)}')
    rows = 0
    for epoch in epochs:
        arrays = {name: np.load(corpus / f'epoch_{epoch}' / f'{name}.npy', mmap_mode='r')
                  for name in FIELDS}
        if any(a.dtype != np.int64 for a in arrays.values()):
            raise ValueError(f'epoch_{epoch}: index arrays must be int64')
        rows += len(arrays['inst_start'])
        validate_arrays(tokens, SimpleNamespace(**arrays))
    return dict(path=str(corpus), epochs=len(epochs), rows=rows,
                tokens=tokens.shape[0], max_seq_len=metadata['max_seq_len'],
                total_length=metadata['total_length'])


def git_revision(path):
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'],
                                   cwd=path, text=True).strip()


def receipt(python, output=None):
    summary = validate_corpus(QUEUE / 'dfm8/sampled', expected_epochs=EPOCHS[8])
    summary.pop('path', None)
    receipts = {version: load_json(QUEUE / f'dfm{version}/verified.json')
                for version in range(1, 9)}
    record = dict(
        corpus='MTCv1', mapping='MTCv1 = full DFM8; Mimir v1 = DFM8 XL EMA step_1650000',
        built=time.time(), summary=summary, generation_receipts=receipts,
        materialize={k: v for k, v in load_json(TREE / 'materialize-receipt.json').items()
                     if k not in ('reference_root', 'agreement_root')},
        tokenizers={name: load_json(path) for name, path in (
            ('bpe', TREE / 'tokenizers/bpe/identity.json'),
            ('gemma4', TREE / 'tokenizers/gemma4/resolved/identity.json')) if path.exists()},
        vendor_manifest_sha256=digest(VENDOR / 'vendor_manifest.json'),
        driver_revision=git_revision(REPO), pipeline_revisions=ERA_REVISIONS)
    target = Path(output) if output else REPO / 'provenance/mtcv1-rebuild.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, record)
    print(f'Corpus validated: {summary}', flush=True)
    print(f'Receipt written: {target}', flush=True)


def status():
    if not (QUEUE / 'plan.json').exists():
        print('queue not initialized')
        return
    for row in load_json(QUEUE / 'plan.json')['rows'][:8]:
        state = verified(row['version']) or '-'
        print(f"DFM{row['version']}: {row['status']} {row['phase']} verified={state} "
              f"{row.get('error', '')}")


def build(args):
    """One-command pipeline; every stage is idempotent and resumable."""
    if TREE.exists():
        check_vendor()
        print(f'Reusing materialized tree: {TREE}', flush=True)
    else:
        materialize(args.reference_root, args.agreement_root)
    configure_tokenizers(getattr(args, 'tokenizer', None))
    acquire(args.python)
    rebuild(args.python, until=args.until)
    receipt(args.python, output=args.receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('build', 'env', 'materialize', 'acquire',
                                           'rebuild', 'validate', 'receipt',
                                           'status'))
    parser.add_argument('--reference-root', type=Path, default=None,
                        help='optional HRM-Text tree for read-only comparison; '
                             'omit for a self-contained build')
    parser.add_argument('--agreement-root', type=Path, default=None,
                        help='optional directory holding dbc/ and lexdk/ '
                             'downloads; omit to build without them')
    parser.add_argument('--python', default=None,
                        help='defaults to the dedicated mtc conda environment')
    parser.add_argument('--tokenizer', help='Gemma tokenizer directory or HF repo[@revision]; defaults to frozen HF pin')
    parser.add_argument('--until', type=int, default=8)
    parser.add_argument('--receipt', type=Path)
    args = parser.parse_args()
    if args.action == 'env':
        print(ensure_env())
        return
    if args.action in ('acquire', 'rebuild', 'build') and args.python is None:
        args.python = ensure_env()
    if args.action == 'build':
        build(args)
    elif args.action == 'materialize':
        materialize(args.reference_root, args.agreement_root)
    elif args.action == 'acquire':
        acquire(args.python)
    elif args.action == 'rebuild':
        configure_tokenizers(args.tokenizer)
        rebuild(args.python, until=args.until)
    elif args.action == 'validate':
        print(validate_corpus(QUEUE / 'dfm8/sampled', expected_epochs=EPOCHS[8]))
    elif args.action == 'receipt':
        receipt(args.python, output=args.receipt)
    else:
        status()


if __name__ == '__main__':
    main()
