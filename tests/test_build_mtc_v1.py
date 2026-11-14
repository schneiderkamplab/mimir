import importlib.util
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    'build_mtc_v1', Path(__file__).parents[1] / 'tools/build_mtc_v1.py')
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

REPO = Path(__file__).parents[1]


def make_corpus(corpus, epochs=2, rows=6, length=9, vocab=32):
    corpus = Path(corpus)
    corpus.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    tokens = rng.integers(1, vocab, size=rows * epochs * length, dtype=np.int32)
    np.save(corpus / 'tokens.npy', tokens)
    (corpus / 'metadata.json').write_text(json.dumps(
        {'tokenizer_info': {'vocab_size': vocab}, 'max_seq_len': length,
         'total_length': rows * epochs * (length - 1)}))
    for epoch in range(epochs):
        target = corpus / f'epoch_{epoch}'
        target.mkdir(parents=True)
        np.save(target / 'inst_start.npy', np.arange(rows, dtype=np.int64) * length)
        np.save(target / 'inst_len.npy', np.full(rows, 3, dtype=np.int64))
        np.save(target / 'resp_start.npy', np.arange(rows, dtype=np.int64) * length + 3)
        np.save(target / 'resp_len.npy', np.full(rows, 6, dtype=np.int64))
    return corpus


def test_validate_corpus_accepts_a_well_formed_corpus(tmp_path):
    summary = tool.validate_corpus(make_corpus(tmp_path / 'corpus'), expected_epochs=2)
    assert summary['epochs'] == 2 and summary['rows'] == 12
    assert summary['tokens'] == 108 and summary['max_seq_len'] == 9


def test_validate_corpus_rejects_broken_layouts(tmp_path):
    corpus = make_corpus(tmp_path / 'corpus')
    metadata = json.loads((corpus / 'metadata.json').read_text())
    metadata['vocab_size'] = 32
    (corpus / 'metadata.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='vocab_size'):
        tool.validate_corpus(corpus)
    metadata.pop('vocab_size')
    metadata['unexpected'] = 1
    (corpus / 'metadata.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='Unexpected corpus metadata'):
        tool.validate_corpus(corpus)
    metadata.pop('unexpected')
    metadata['total_length'] = 0
    (corpus / 'metadata.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='total_length'):
        tool.validate_corpus(corpus)
    metadata['total_length'] = 108
    (corpus / 'metadata.json').write_text(json.dumps(metadata))
    np.save(corpus / 'epoch_0' / 'inst_start.npy',
            np.arange(6, dtype=np.int64) * 9 - 4)
    with pytest.raises(ValueError, match='Negative offsets'):
        tool.validate_corpus(corpus)
    np.save(corpus / 'epoch_0' / 'inst_start.npy', np.arange(6, dtype=np.int64) * 9)
    (corpus / 'epoch_2').mkdir()
    with pytest.raises(ValueError, match='Expected 2 epochs'):
        tool.validate_corpus(corpus, expected_epochs=2)


def test_vendored_artifacts_match_the_manifest():
    manifest = tool.check_vendor()
    assert manifest['era_revisions']['hrm-text'][-1] == tool.ERA_REVISIONS['hrm']
    pins = json.loads((tool.VENDOR / 'later_acquisition_pins.json').read_text())
    assert len(pins['pins']) == 28 and len(pins['snapshots']) == 20
    assert all(p['repo'].count('/') == 1 and len(p['revision']) == 40
               for p in pins['pins'])
    lock = json.loads((tool.VENDOR / 'dfm1_input_lock.json').read_text())
    assert len(lock['hf_sources']) == 45
    assert {s['status'] for s in lock['hf_sources']} == {'resolved'}
    assert lock['local_agreement_sources'] == ['dbc', 'lexdk']
    agreement = json.loads((tool.VENDOR / 'agreement_manifest.json').read_text())
    assert len(agreement['sources']['dbc']) == 24
    assert len(agreement['sources']['lexdk']) == 1
    for files in agreement['sources'].values():
        assert all(row['sha256'] and row['size'] > 0 for row in files.values())


@pytest.mark.skipif(not (tool.VENDOR / "data/dfm7_special_sources").exists(), reason="Historical staged materializer requires optional converted cache; direct builds do not")
def test_materialize_composes_the_overlay(tmp_path, monkeypatch):
    tree = tmp_path / 'tree'
    monkeypatch.setattr(tool, 'TREE', tree)
    reference = tmp_path / 'reference'
    for name in ('tokenized_mixed', 'sampled_dfm8'):
        (reference / 'data' / name).mkdir(parents=True)
    (reference / 'data' / 'sampled_dfm8' / 'metadata.json').write_text('{}')
    agreement = tmp_path / 'agreement'
    for name in ('dbc', 'lexdk'):
        (agreement / name).mkdir(parents=True)
        (agreement / name / 'input.parquet').write_bytes(b'x')
    tool.materialize(reference, agreement)
    resolved = subprocess.run(['git', 'rev-parse', '-q', '--verify',
                               f"{tool.ERA_REVISIONS['hrm']}^{{commit}}"], cwd=tree,
                              capture_output=True, text=True)
    assert resolved.returncode == 0
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=tree / 'data_io',
                          capture_output=True, text=True)
    assert head.stdout.strip() == tool.ERA_REVISIONS['data_io']
    assert (tree / 'data_io' / 'prefix_config_dfm8.yaml').is_file()
    assert (tree / 'scripts/queue_dfm_hf_rebuild.py').is_file()
    assert (tree / 'data/downloads/datasets/dbc').is_symlink()
    assert (tree / 'data/downloads/datasets/lexdk').resolve().is_dir()
    assert (tree / 'data/tokenized_mixed').is_symlink()
    assert (tree / 'data/sampled_dfm8/metadata.json').is_file()
    assert not (tree / 'data/sampled_dfm5').exists()
    receipt = json.loads((tree / 'materialize-receipt.json').read_text())
    assert receipt['hrm_revision'] == tool.ERA_REVISIONS['hrm']
    with pytest.raises(ValueError, match='already exists'):
        tool.materialize(reference, agreement)


def test_receipt_records_generation_proofs(tmp_path, monkeypatch):
    queue = tmp_path / 'queue'
    monkeypatch.setattr(tool, 'QUEUE', queue)
    for version in range(1, 9):
        (queue / f'dfm{version}').mkdir(parents=True)
        (queue / f'dfm{version}/verified.json').write_text('{"status": "matched"}')
    make_corpus(queue / 'dfm8/sampled', epochs=tool.EPOCHS[8])
    (tmp_path / 'materialize-receipt.json').write_text(json.dumps({'created': 0}))
    monkeypatch.setattr(tool, 'TREE', tmp_path)
    receipt_path = tmp_path / 'receipt.json'
    tool.receipt('python', output=receipt_path)
    record = json.loads(receipt_path.read_text())
    assert record['corpus'] == 'MTCv1'
    assert record['summary']['epochs'] == tool.EPOCHS[8]
    assert all(row['status'] == 'matched'
               for row in record['generation_receipts'].values())


def test_build_chains_the_pipeline_idempotently(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(tool, 'TREE', tmp_path / 'tree')
    for name in ('materialize', 'configure_tokenizers', 'acquire', 'rebuild', 'receipt'):
        monkeypatch.setattr(tool, name, lambda *a, _n=name, **k: calls.append(_n))
    args = SimpleNamespace(reference_root='r', agreement_root='a',
                           python='py', until=8, receipt=None)
    tool.build(args)
    assert calls == ['materialize', 'configure_tokenizers', 'acquire', 'rebuild', 'receipt']
    (tmp_path / 'tree').mkdir()
    calls.clear()
    tool.build(args)
    assert calls == ['configure_tokenizers', 'acquire', 'rebuild', 'receipt']


def test_status_prints_queue_rows(tmp_path, monkeypatch, capsys):
    queue = tmp_path / 'queue'
    queue.mkdir(parents=True)
    (queue / 'plan.json').write_text(json.dumps(
        {'rows': [{'version': 9, 'status': 'done', 'phase': 'compare'}]}))
    (queue / 'dfm9').mkdir()
    (queue / 'dfm9/verified.json').write_text('{"status": "matched"}')
    monkeypatch.setattr(tool, 'QUEUE', queue)
    tool.status()
    assert 'DFM9: done compare verified=matched' in capsys.readouterr().out


@pytest.mark.skipif(not (tool.VENDOR / "data/dfm7_special_sources").exists(), reason="Historical staged materializer requires optional converted cache; direct builds do not")
def test_materialize_self_contained_with_partial_agreements(tmp_path, monkeypatch):
    tree = tmp_path / 'tree'
    monkeypatch.setattr(tool, 'TREE', tree)
    agreement = tmp_path / 'agreement'
    (agreement / 'dbc').mkdir(parents=True)
    (agreement / 'dbc' / 'input.jsonl.gz').write_bytes(b'x')
    tool.materialize(None, agreement)
    status = json.loads((tree / 'agreement-status.json').read_text())
    assert status == {'dbc': True, 'lexdk': False}
    assert (tree / 'data/downloads/datasets/dbc').is_symlink()
    assert not (tree / 'data/downloads/datasets/lexdk').exists()
    assert not (tree / 'data/tokenized_mixed').exists()
    assert (tree / 'data/dfm7_special_sources').is_symlink()
    receipt = json.loads((tree / 'materialize-receipt.json').read_text())
    assert receipt['reference_root'] is None
    cfg = json.loads((tree / 'config/data/dfm6_hf_rebuild.json').read_text())
    assert any(t['task'].startswith('dbc__') for t in cfg['tasks'])
    assert not any(t['task'].startswith('lexdk__') for t in cfg['tasks'])
    assert '/work/dfm/HRM-Text' not in (tree / 'config/data/dfm6_hf_rebuild.json').read_text()


@pytest.mark.skipif(not (tool.VENDOR / "data/dfm7_special_sources").exists(), reason="Historical staged materializer requires optional converted cache; direct builds do not")
def test_materialize_without_agreements_filters_the_locks(tmp_path, monkeypatch):
    tree = tmp_path / 'tree'
    monkeypatch.setattr(tool, 'TREE', tree)
    tool.materialize(None, None)
    assert json.loads((tree / 'agreement-status.json').read_text()) == \
        {'dbc': False, 'lexdk': False}
    for name in ('dfm6_hf_rebuild.json', 'dfm7_hf_rebuild.json',
                 'dfm8_hf_rebuild.json'):
        text = (tree / 'config/data' / name).read_text()
        assert '/work/dfm/HRM-Text' not in text
        cfg = json.loads(text)
        assert not any(t['task'].startswith(tool.AGREEMENT_PREFIXES)
                       for t in cfg['tasks'])
    full = json.loads((tool.VENDOR / 'config/data/dfm6_hf_rebuild.json').read_text())
    reduced = json.loads((tree / 'config/data/dfm6_hf_rebuild.json').read_text())
    assert len(reduced['tasks']) < len(full['tasks'])


@pytest.mark.skipif(not (tool.VENDOR / "data/dfm7_special_sources").exists(), reason="Historical staged materializer requires optional converted cache; direct builds do not")
def test_materialize_refuses_references_without_agreements(tmp_path, monkeypatch):
    tree = tmp_path / 'tree'
    monkeypatch.setattr(tool, 'TREE', tree)
    reference = tmp_path / 'reference'
    (reference / 'tokenized_mixed').mkdir(parents=True)
    with pytest.raises(ValueError, match='agreement'):
        tool.materialize(reference, None)
    assert not tree.exists()


@pytest.mark.parametrize('change', ['path', 'vocab', 'token', 'length'])
def test_sample_comparison_ignores_only_tokenizer_location(tmp_path, change, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "MTCv1"))
    import ast
    import copy
    source = (REPO / 'MTCv1/scripts/queue_dfm_hf_rebuild.py').read_text()
    node = next(n for n in ast.parse(source).body
                if isinstance(n, ast.FunctionDef) and n.name == 'compare')
    queue = tmp_path / 'queue'
    sample = make_corpus(queue / 'dfm1/sampled', epochs=4)
    reference = make_corpus(tmp_path / 'data/sampled_dfm', epochs=4)
    metadata = json.loads((sample / 'metadata.json').read_text())
    expected = copy.deepcopy(metadata)
    expected['tokenizer_info']['tokenizer_path'] = '/historical/tokenizer.json'
    (reference / 'metadata.json').write_text(json.dumps(expected))
    if change == 'vocab':
        metadata['tokenizer_info']['vocab_size'] += 1
    elif change == 'length':
        metadata['max_seq_len'] += 1
    elif change == 'token':
        tokens = np.load(sample / 'tokens.npy'); tokens[0] += 1
        np.save(sample / 'tokens.npy', tokens)
    (sample / 'metadata.json').write_text(json.dumps(metadata))
    env = dict(ROOT=tmp_path, Path=Path, np=np, SAMPLE_EPOCHS={1: 4},
               FIELDS=['inst_start', 'inst_len', 'resp_start', 'resp_len'],
               load=lambda p: json.loads(p.read_text()),
               equal_arrays=lambda a, b, name: np.testing.assert_array_equal(a, b),
               write_json=lambda p, obj: p.write_text(json.dumps(obj)))
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<compare>', 'exec'), env)
    if change == 'path':
        env['compare'](queue)
        assert json.loads((queue / 'dfm1/verified.json').read_text())['status'] == 'matched'
    else:
        with pytest.raises((ValueError, AssertionError)):
            env['compare'](queue)
        assert not (queue / 'dfm1/verified.json').exists()


def portable_module():
    spec = importlib.util.spec_from_file_location('mtc_portable_test',
        REPO / 'MTCv1/scripts/mtc_portable.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_no_reference_matched_requires_frozen_proof(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "MTCv1"))
    import shutil
    module = portable_module()
    queue = tmp_path / 'queue'
    sample = make_corpus(queue / 'dfm8/sampled', epochs=2)
    with pytest.raises(ValueError, match='requires a reference'):
        module.compare_sample(tmp_path, queue, 8, 2)
    reference = make_corpus(tmp_path / 'data/sampled_dfm8', epochs=2)
    module.compare_sample(tmp_path, queue, 8, 2)
    baseline = tmp_path / 'config/data/expected_dfm8.json'
    baseline.parent.mkdir(parents=True)
    shutil.copyfile(queue / 'dfm8/expected-output.json', baseline)
    shutil.rmtree(reference)
    module.compare_sample(tmp_path, queue, 8, 2)
    result = json.loads((queue / 'dfm8/verified.json').read_text())
    assert result['status'] == 'matched' and result['evidence'] == 'frozen SHA256 manifest'
    with (sample / 'tokens.npy').open('ab') as f:
        f.write(b'corrupt')
    with pytest.raises(ValueError, match='inventory differs|digest mismatch'):
        module.compare_sample(tmp_path, queue, 8, 2)


@pytest.mark.parametrize('kind', ['local', 'hf'])
def test_tokenizer_resolution_and_identity_check(tmp_path, monkeypatch, kind):
    import hashlib
    import huggingface_hub
    module = portable_module()
    definition = dict(model={'vocab': {'hello': 0}}, post_processor=None)
    cfg = dict(tokenizer_repo='test/model', tokenizer_revision='a'*40,
               tokenizer_post_processor=None,
               tokenizer_semantic_sha256=hashlib.sha256(json.dumps(
                   definition, sort_keys=True, ensure_ascii=False).encode()).hexdigest())
    source = tmp_path / 'tokenizers/gemma4/input/tokenizer.json'
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps(definition))
    (tmp_path / 'tokenizer-source.json').write_text(json.dumps(dict(kind=kind)))
    calls=[]
    def download(repo, name, **kwargs):
        calls.append((repo, name, kwargs['revision']))
        return str(source)
    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', download)
    resolved = module.resolve_tokenizer(tmp_path, cfg)
    assert json.loads(resolved.read_text()) == definition
    assert calls == ([] if kind == 'local' else [('test/model','tokenizer.json','a'*40)])
    definition['model']['vocab']['hello'] = 1
    source.write_text(json.dumps(definition))
    with pytest.raises(ValueError, match='differs from the frozen'):
        module.resolve_tokenizer(tmp_path, cfg)


def test_portable_locks_have_no_machine_paths_or_tokenizer_locations():
    paths = list((REPO / 'MTCv1/config').rglob('*.json'))
    paths += list((REPO / 'MTCv1').glob('*lock.json'))
    for path in paths:
        text = path.read_text()
        assert '/work/' not in text and '/home/' not in text
        assert '"tokenizer_path"' not in text


def test_sapient_reference_inventory_resolves_overlay_symlinks(tmp_path):
    import ast
    source = ast.parse((REPO / 'MTCv1/scripts/rebuild_dfm5.py').read_text())
    prepare = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == 'prepare')
    expression = next(n.value for n in ast.walk(prepare)
                      if isinstance(n, ast.Assign) and isinstance(n.value, ast.SetComp)
                      and any(isinstance(t, ast.Name) and t.id == 'expected' for t in n.targets))
    original = tmp_path / 'original'
    (original / 'task_a').mkdir(parents=True)
    (original / 'task_b').mkdir()
    root = tmp_path / 'build'
    (root / 'data').mkdir(parents=True)
    (root / 'data/tokenized_original_sapient').symlink_to(original)
    reference = root / 'data/tokenized_dfm5'
    reference.mkdir()
    for name in ('task_a', 'task_b'):
        (reference / name).symlink_to(original / name)
    other = tmp_path / 'other'
    other.mkdir()
    (reference / 'unrelated').symlink_to(other)
    result = eval(compile(ast.Expression(expression), '<reference-inventory>', 'eval'),
                  {'ROOT': root, 'REFERENCE': reference})
    assert result == {'task_a', 'task_b'}


def test_rebase_maps_revision_suffixed_acquisition_directories(tmp_path, monkeypatch):
    tree, vendor = tmp_path/'tree', tmp_path/'vendor'
    (tree/'config/data').mkdir(parents=True);vendor.mkdir()
    revision = 'a'*40
    (vendor/'dfm1_input_lock.json').write_text(json.dumps({'hf_sources':[
        dict(name='agentic', resolved_revision=revision)]}))
    task = dict(source='test/agentic', revision=revision,
                path='${MTC_ROOT}/data/rebuild_hf_dfm/dfm1-acquisition/downloads/agentic-'+revision+'/data/train.jsonl')
    for version in (6,7,8):
        (tree/f'config/data/dfm{version}_hf_rebuild.json').write_text(json.dumps({'tasks':[task]}))
    monkeypatch.setattr(tool,'TREE',tree);monkeypatch.setattr(tool,'VENDOR',vendor)
    tool.rebase_configs({'dbc':True,'lexdk':True})
    fixed=json.loads((tree/'config/data/dfm6_hf_rebuild.json').read_text())['tasks'][0]
    assert fixed['path']==str(tree)+'/data/rebuild_hf_dfm/dfm1-acquisition/downloads/agentic/data/train.jsonl'
    assert fixed['revision']==revision and fixed['source']=='test/agentic'
