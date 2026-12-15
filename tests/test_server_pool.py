import json
import pytest
from mimir.serving.server import ServerSpec,command


def test_server_compatibility_includes_template_contents(tmp_path):
    (tmp_path/'export_receipt.json').write_text('{}')
    (tmp_path/'config.json').write_text(json.dumps({'model_type':'mimir2','mos_sparse':True}))
    template=tmp_path/'chat.jinja';template.write_text('first')
    spec=ServerSpec(str(tmp_path),'0',template=str(template))
    before=spec.key();template.write_text('second');assert spec.key()!=before
    with pytest.raises(ValueError,match='eager'):command(spec)
    assert '--enforce-eager' in command(ServerSpec(str(tmp_path),'0',eager=True))


def test_explicit_toolchain_and_compute_precision(tmp_path,monkeypatch):
    from mimir.serving.server import environment
    (tmp_path/'config.json').write_text(json.dumps({'model_type':'mimir2','ngram_orders':[2,3]}))
    toolkit=tmp_path/'cuda';(toolkit/'bin').mkdir(parents=True)
    (toolkit/'bin/nvcc').write_text('compiler fixture')
    spec=ServerSpec(str(tmp_path),'3',cuda_home=str(toolkit))
    env=environment(spec)
    assert env['CUDA_VISIBLE_DEVICES']=='3'
    assert env['CUDA_HOME']==str(toolkit)
    assert env['PATH'].split(':')[0]==str(toolkit/'bin')
    args=command(spec)
    assert args[args.index('--dtype')+1]=='bfloat16'
    assert args[args.index('--tensor-parallel-size')+1]=='1'
    assert '--no-async-scheduling' in args
    with pytest.raises(ValueError,match='compiler missing'):
        environment(ServerSpec(str(tmp_path),'0',cuda_home=str(tmp_path/'absent')))


def test_pinned_reference_uses_isolated_server_and_template_options(tmp_path):
    import hashlib
    p=tmp_path/'config.json';p.write_text('{"model_type":"kolibri1"}')
    (tmp_path/'reference_receipt.json').write_text(json.dumps({'revision':'a'*40,'config_sha256':hashlib.sha256(p.read_bytes()).hexdigest()}))
    spec=ServerSpec(str(tmp_path),'2',reference_model=True,python='/isolated/python',kv_cache_dtype='fp8',chat_template_kwargs={'enable_thinking':False})
    args=command(spec)
    assert args[0]=='/isolated/python'
    assert args[args.index('--tensor-parallel-size')+1]=='1'
    assert '--default-chat-template-kwargs' in args
    assert '--generation-config' in args
    before=spec.key()
    (tmp_path/'reference_receipt.json').write_text('{"revision":"changed"}')
    assert spec.key()!=before
    with pytest.raises(ValueError,match='receipt'):command(spec)
    with pytest.raises(ValueError,match='Only Mimir2'):command(ServerSpec(str(tmp_path),'2'))
