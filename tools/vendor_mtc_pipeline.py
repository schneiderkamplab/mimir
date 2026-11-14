"""Vendor the MTC v1 pipeline (DFM1-8 lineage reconstruction) into Mimir.

Copies the verified HF-only serial rebuild machinery from the HRM-Text
checkout into MTCv1/ so the MTC v1 corpus can be rebuilt from scratch in
this repository with no runtime dependence on HRM-Text:

- working-tree scripts and config locks (the versions that ran and matched),
- git bundles for the HRM-Text main repository and the data_io submodule so
  the recipes' pinned era revisions (45a297f, a6549a8, 038e9a5, cd88c93,
  data_io 0483afe) resolve via `git show` inside the vendored tree,
- derived build inputs: the DFM1 input lock (sources re-stamped as
  `resolved`), the later-acquisition pins (repo/revision/allow-pattern rows
  plus the friendly->repo snapshot map, extracted from the frozen generation
  locks and the historical acquisition manifest), and an agreement manifest
  with sha256 digests of every DBC/Lex.dk input file,
- a sha256 manifest of every vendored artifact.

The HRM-Text checkout is read once by this script; afterwards Mimir is
self-contained. Run from the Mimir repository root.
"""
from pathlib import Path
import argparse
import ast
import hashlib
import json
import shutil
import subprocess

SCRIPTS = [
    'queue_dfm_hf_rebuild.py',
    'replay_dfm_serial.py',
    'prepare_dfm_hf_replay.py',
    'repair_dfm1_hf_replay.py',
    'rebuild_dfm4_additions.py',
    'rebuild_dfm5.py',
    'rebuild_dfm5_acquire.py',
    'rebuild_dfm6.py',
    'rebuild_dfm7.py',
    'rebuild_dfm8.py',
    'acquire_dfm3_rebuild.py',
    'build_dfm6_chat_source_tree.py',
    'build_dfm7_chat_source_tree.py',
    'build_filtered_source_tree.py',
    'build_tokenized_dfm2_tree.py',
    'build_tokenized_dfm3_tree.py',
    'build_tokenized_dfm4_tree.py',
    'build_tokenized_dfm5_tree.py',
    'build_tokenized_dfm7_tree.py',
    'build_tokenized_dfm8_tree.py',
    'join_tokenized_shards.py',
    'prepare_dfm7_special_sources.py',
    'shard_dfm7_large_parquets.py',
    'split_jsonl_objects.py',
    'tokenize_chat_template.py',
    'convert_dfm8_giannor_tv2r.py',
    'convert_dfm8_skolegpt.py',
    'generate_dfm4_tasks.py',
    'publish_dfm4_historical.py',
    'publish_verified_dfm_transforms.py',
    'convert_filtered_sources.py',
    'download_training_datasets.py',
    'generate_dfm2_dynaword_tasks.py',
    'generate_dfm3_common_pile_tasks.py',
    'tokenize_hrm_hf.py',
    'tokenize_historical_chat.py',
    'fetch_historical_dfm_package.py',
    'fetch_dfm4_historical.py',
    'prefetch_dfm_hf_additions.py',
]

CONFIGS = [
    'dfm5_hf_rebuild.json',
    'dfm6_hf_rebuild.json',
    'dfm7_hf_rebuild.json',
    'dfm8_hf_rebuild.json',
    'hf_rebuild_runtime.json',
    'historical_rebuild_packages.json',
]

ERA_REVISIONS = {
    'hrm-text': ['45a297f6b37d3d45f91b63c8d81a58e96450fc1f',
                 'a6549a836180ad7522b983865e6b48b1ef2bea53',
                 '038e9a50baf9623277e8da623992f3bbe0597266',
                 'cd88c93830c9ff965c520621afb8993b8ee79ac5'],
    'data_io': ['0483afe9776c6b318a0005580cff4495578a2d67'],
}


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def run(argv, cwd):
    return subprocess.run(argv, cwd=cwd, check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hrm-text-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('MTCv1'))
    args = parser.parse_args()
    hrm = args.hrm_text_root.resolve()
    out = args.output.resolve()
    manifest = {'source_root': str(hrm), 'files': {}, 'bundles': {},
                'era_revisions': ERA_REVISIONS}

    out.mkdir(parents=True, exist_ok=True)
    for name in SCRIPTS:
        source = hrm / 'scripts' / name
        if not source.is_file():
            raise SystemExit(f'missing script: {source}')
        target = out / 'scripts' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    import mtc_selfcontained
    applied = mtc_selfcontained.apply(out / 'scripts')
    print(f'applied {applied} self-contained patches')
    import mtc_portability
    mtc_portability.apply(out / 'scripts')
    for name in SCRIPTS:
        manifest['files'][f'scripts/{name}'] = digest(out / 'scripts' / name)
    (out / 'scripts' / '__init__.py').touch()
    manifest['files']['scripts/__init__.py'] = digest(out / 'scripts' / '__init__.py')

    for name in CONFIGS:
        source = hrm / 'config' / 'data' / name
        if not source.is_file():
            raise SystemExit(f'missing config: {source}')
        target = out / 'config' / 'data' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        manifest['files'][f'config/data/{name}'] = digest(target)

    # Frozen special-source trees: dfm7 shards are build inputs for the shard
    # tasks, and both trees back the conversion comparisons (row-for-row
    # jsonl equality) inside the vendored recipes.
    for name in ('dfm7_special_sources', 'dfm8_special_sources'):
        source = hrm / 'data' / name
        if not source.is_dir():
            raise SystemExit(f'missing special-source tree: {source}')
        target_root = out / 'data' / name
        if target_root.exists():
            shutil.rmtree(target_root)
        shutil.copytree(source, target_root, symlinks=True)
        count = 0
        for path in sorted(target_root.rglob('*')):
            if path.is_file() and not path.is_symlink():
                manifest['files'][f'data/{name}/' + path.relative_to(target_root).as_posix()] \
                    = digest(path)
                count += 1
        print(f'vendored {name}: {count} files')

    def put(rel, value):
        target = out / rel
        target.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
        manifest['files'][rel] = digest(target)

    # DFM1 input lock: the historical acquisition manifest with every HF
    # source re-stamped as resolved, so `prepare_dfm_hf_replay --input-lock
    # --download` re-fetches the same pinned revisions fresh.
    dfm1_path = hrm / 'data/rebuild_hf_dfm/dfm1-acquisition/dfm1-hf-inputs.json'
    dfm1 = json.loads(dfm1_path.read_text())
    stamped = sum(1 for s in dfm1['hf_sources'] if s['status'] != 'resolved')
    for source in dfm1['hf_sources']:
        source['status'] = 'resolved'
    put('dfm1_input_lock.json', dict(
        derivation=dict(source=str(dfm1_path), source_sha256=digest(dfm1_path),
                        re_stamped_sources=stamped), **dfm1))

    # DFM3 regenerate fallback lock (only needed with --regenerate-transforms;
    # the driver copies `sources` to the dfm3 work tree in that mode).
    dfm3_path = hrm / 'data/rebuild_hf_dfm/serial-queue/dfm3/hf-input-lock.json'
    put('dfm3_input_lock.json', dict(
        derivation=dict(source=str(dfm3_path), source_sha256=digest(dfm3_path)),
        sources=json.loads(dfm3_path.read_text())))

    # Later-acquisition pins: repo/revision/allow-pattern rows for the DFM6/7/8
    # inputs, cross-checked against the frozen locks, plus the snapshot
    # friendly->repo map extracted from the frozen recipes.
    configs = {version: json.loads((out / 'config/data' / f'dfm{version}_hf_rebuild.json')
                                   .read_text()) for version in (6, 7, 8)}
    needed = {}
    for task in configs[6]['tasks']:
        if task.get('mode') == 'hf' and task.get('source', '').startswith('allenai/RLVR-'):
            needed.setdefault(task['source'], task['revision'])
    for version in (7, 8):
        for item in configs[version].get('inputs', {}).values():
            needed.setdefault(item['repo_id'], item['revision'])
    later_path = hrm / 'data/rebuild_hf_dfm/later-acquisition/manifest.json'
    rows = {e['repo_id']: e for e in json.loads(later_path.read_text())['entries']}
    missing = sorted(repo for repo in needed if repo not in rows)
    if missing:
        raise SystemExit(f'needed repos absent from the later-acquisition manifest: {missing}')
    drift = [(repo, needed[repo], rows[repo].get('resolved_revision'))
             for repo in sorted(needed) if rows[repo].get('resolved_revision') != needed[repo]]
    if drift:
        raise SystemExit(f'pin drift against the later-acquisition manifest: {drift}')
    pins = [dict(repo=repo, revision=rows[repo]['resolved_revision'],
                 allow_patterns=rows[repo].get('allow_patterns')) for repo in sorted(needed)]

    def module_dict(path, name):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == name for t in node.targets):
                return ast.literal_eval(node.value)
        raise SystemExit(f'{name} not found in {path}')

    snapshots = {}
    for script in ('rebuild_dfm7.py', 'rebuild_dfm8.py'):
        for friendly, repo in module_dict(out / 'scripts' / script,
                                          'FRIENDLY_TO_REPO').items():
            if snapshots.setdefault(friendly, repo) != repo:
                raise SystemExit(f'friendly maps to two repos: {friendly}')
            if repo not in needed:
                raise SystemExit(f'snapshot repo without a pin: {repo}')
    put('later_acquisition_pins.json', dict(
        pins=pins,
        snapshots=[dict(friendly=f, repo=r) for f, r in sorted(snapshots.items())],
        derivation=dict(source=str(later_path), source_sha256=digest(later_path))))

    # Agreement manifest: sha256 of every DBC/Lex.dk input file.
    agreement = {}
    for name in ('dbc', 'lexdk'):
        root = hrm / 'data/downloads/datasets' / name
        files = {path.relative_to(root).as_posix(): dict(size=path.stat().st_size,
                                                         sha256=digest(path))
                 for path in sorted(root.rglob('*')) if path.is_file()}
        if not files:
            raise SystemExit(f'agreement source has no files: {root}')
        agreement[name] = files
    put('agreement_manifest.json', dict(sources=agreement))

    # Pinned interpreter requirements (versions that produced the verified
    # rebuilds) plus the full transitive freeze of a freshly created mtc env.
    for name in ('requirements.txt', 'requirements.lock.txt'):
        source = Path(__file__).resolve().parents[1] / 'MTCv1' / name
        if source.is_file():
            manifest['files'][name] = digest(source)

    for kind, revisions in ERA_REVISIONS.items():
        repo = hrm if kind == 'hrm-text' else hrm / 'data_io'
        bundle = out / f'{kind}.bundle'
        run(['git', 'bundle', 'create', str(bundle.resolve()), '--all'], cwd=repo)
        verify = run(['git', 'bundle', 'verify', str(bundle.resolve())], cwd=repo)
        manifest['bundles'][kind] = {
            'path': bundle.name, 'sha256': digest(bundle),
            'verify': 'git bundle verify passed; see bundle SHA256 and pinned revisions'}

    tokenizer_lock = Path(__file__).resolve().parents[1] / 'MTCv1/tokenizer-lock.json'
    if tokenizer_lock.resolve() != (out / 'tokenizer-lock.json').resolve():
        shutil.copyfile(tokenizer_lock, out / 'tokenizer-lock.json')
    manifest['files']['tokenizer-lock.json'] = digest(out / 'tokenizer-lock.json')
    for path in list((out / 'config').rglob('*.json')) + list(out.glob('*lock.json')) + list(out.glob('*pins.json')):
        value = mtc_portability.portable_json(json.loads(path.read_text()), hrm)
        path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    for path in (out / 'scripts').glob('*.py'):
        manifest['files'][path.relative_to(out).as_posix()] = digest(path)
    for rel in manifest['files']:
        manifest['files'][rel] = digest(out / rel)
    manifest['source_root'] = 'historical HRM-Text repository (see pinned revisions)'
    manifest_path = out / 'vendor_manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    print(f'vendored {len(manifest["files"])} files, '
          f'{len(manifest["bundles"])} bundles -> {manifest_path}')


if __name__ == '__main__':
    main()
