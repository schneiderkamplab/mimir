"""Portable MTC metadata and explicit, identity-checked tokenizer resolution."""
import hashlib
import json
from pathlib import Path


def metadata(value):
    """Remove execution locations, retaining every semantic tokenizer setting."""
    if isinstance(value, dict):
        is_info = isinstance(value.get('vocab_size'), int) and len(value) < 50
        return {k: metadata(v) for k, v in value.items()
                if not (is_info and k in ('tokenizer_path', 'tokenizer_path_base'))}
    if isinstance(value, list):
        return [metadata(v) for v in value]
    return value


def load(path):
    return metadata(json.loads(Path(path).read_text()))


def resolve_tokenizer(root, cfg):
    """Use a copied local tokenizer or an immutable HF revision; verify semantics."""
    selection_path = root / 'tokenizer-source.json'
    selection = json.loads(selection_path.read_text()) if selection_path.exists() else {}
    if selection.get('kind') == 'local':
        path = root / 'tokenizers/gemma4/input/tokenizer.json'
    else:
        from huggingface_hub import hf_hub_download
        repo = selection.get('repo', cfg['tokenizer_repo'])
        revision = selection.get('revision', cfg['tokenizer_revision'])
        path = Path(hf_hub_download(repo, 'tokenizer.json', revision=revision,
                                   local_dir=root / 'tokenizers/gemma4/input'))
    definition = json.loads(path.read_text())
    # Reproduce the historical BOS postprocessor, as the old recipes did.
    definition['post_processor'] = cfg['tokenizer_post_processor']
    semantic = hashlib.sha256(json.dumps(definition, sort_keys=True,
                                        ensure_ascii=False).encode()).hexdigest()
    if semantic != cfg['tokenizer_semantic_sha256']:
        raise ValueError('Selected tokenizer differs from the frozen MTC v1 tokenizer')
    target = root / 'tokenizers/gemma4/resolved/tokenizer.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(definition, sort_keys=True, ensure_ascii=False))
    identity = dict(semantic_sha256=semantic,
                    sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    (target.parent / 'identity.json').write_text(json.dumps(identity, indent=2)+'\n')
    return target


def compare_file(actual, reference=None, expected=None):
    """Compare complete file bytes (including NPY headers), recording SHA256."""
    h = hashlib.sha256()
    if reference is not None and actual.stat().st_size != reference.stat().st_size:
        raise ValueError(f'File size mismatch: {actual.name}')
    other = reference.open('rb') if reference is not None else None
    try:
        with actual.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                if other is not None and block != other.read(len(block)):
                    raise ValueError(f'File bytes mismatch: {actual.name}')
                h.update(block)
    finally:
        if other is not None:
            other.close()
    result = dict(size=actual.stat().st_size, sha256=h.hexdigest())
    if expected is not None and result != expected:
        raise ValueError(f'Frozen output digest mismatch: {actual.name}')
    return result


def compare_sample(root, queue, version, epochs):
    (queue / f'dfm{version}/verified.json').unlink(missing_ok=True)
    sample = queue / f'dfm{version}/sampled'
    reference = root / ('data/sampled_dfm' if version == 1 else f'data/sampled_dfm{version}')
    baseline_path = root / f'config/data/expected_dfm{version}.json'
    baseline = load(baseline_path) if baseline_path.exists() else None
    expected_epochs = [f'epoch_{i}' for i in range(epochs)]
    if sorted(p.name for p in sample.glob('epoch_*') if p.is_dir()) != expected_epochs:
        raise ValueError('Rebuilt epoch inventory mismatch')
    if reference.exists() and sorted(p.name for p in reference.glob('epoch_*') if p.is_dir()) != expected_epochs:
        raise ValueError('Reference epoch inventory mismatch')
    if not reference.exists() and baseline is None:
        if version == 8:
            raise ValueError('DFM8 exact verification requires a reference or frozen expected-output manifest')
        result = dict(version=version, status='self-contained',
                      scope='intermediate built without reference; not an exact-match claim')
    else:
        names = ['tokens.npy'] + [f'{epoch}/{field}.npy' for epoch in expected_epochs
                for field in ('inst_start', 'inst_len', 'resp_start', 'resp_len')]
        if baseline is not None and set(baseline['files']) != set(names):
            raise ValueError('Frozen expected-output inventory differs')
        records = {}
        for name in names:
            print(f'Comparing bytes {name}', flush=True)
            records[name] = compare_file(sample / name,
                reference / name if reference.exists() else None,
                baseline['files'][name] if baseline is not None else None)
        actual_metadata = load(sample / 'metadata.json')
        expected_metadata = load(reference / 'metadata.json') if reference.exists() else baseline['metadata']
        if actual_metadata != expected_metadata:
            raise ValueError('Sample metadata mismatch')
        if baseline is not None and actual_metadata != baseline['metadata']:
            raise ValueError('Frozen metadata mismatch')
        proof = dict(version=version, files=records, metadata=actual_metadata,
                     policy='exact file bytes; metadata excludes tokenizer execution paths')
        (queue / f'dfm{version}/expected-output.json').write_text(json.dumps(proof,indent=2)+'\n')
        result = dict(version=version, status='matched', verified_files=len(names),
            input_policy='HF-only plus lexdk/DBC',
            scope='exact token and epoch-index file bytes; portable metadata',
            evidence='reference comparison' if reference.exists() else 'frozen SHA256 manifest')
    (queue / f'dfm{version}/verified.json').write_text(json.dumps(result,indent=2)+'\n')
