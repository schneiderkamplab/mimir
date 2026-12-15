import json
import pytest
import torch
import yaml
from mimir.checkpoints.contract import publish
from mimir.export.convert import export
from mimir.model.mimir2 import Mimir2
from mimir.model.lm_head import LMHead


@pytest.mark.parametrize('uniform_bf16',[False,True])
@pytest.mark.parametrize('ema',[False,True])
def test_export_reloads_at_lossless_saved_precision(tmp_path,uniform_bf16,ema):
    from tokenizers import Tokenizer,models
    from transformers import PreTrainedTokenizerFast,AutoModelForCausalLM
    from transformers.models.mimir2.convert_mimir2_weights_to_hf import convert_state_dict
    cfg=dict(name='mimir2',hidden_size=16,num_heads=2,n_layers=2,half_layers=True,
             expansion=1,norm_type='pre',norm_eps=1e-6,init_type='lecun_normal',pos_emb_type='rope',rope_theta=10000,
             max_seq_len=16,H_cycles=2,L_cycles=3,bp_max_steps=5,bp_warmup_ratio=0,
             fwd_bwd_dtype='bfloat16',vocab_size=32,attn_type='causal')
    model=LMHead(Mimir2(cfg),cfg)
    if uniform_bf16:model.bfloat16()
    state=model.state_dict()
    assert state['model.zL_init'].dtype==torch.bfloat16
    slots={name:{'param_ema':p.detach().clone()+.001} for name,p in model.named_parameters()}
    if ema:state={name:slots.get(name,{}).get('param_ema',value) for name,value in state.items()}
    stage=tmp_path/'stage';stage.mkdir()
    (stage/'all_config.yaml').write_text(yaml.safe_dump({'arch':cfg,'checkpoint_format':'unsharded'}))
    (stage/'train_metadata.yaml').write_text(yaml.safe_dump({'vocab_size':32,'max_seq_len':16}))
    torch.save({'model':model.state_dict(),'optim':{'state':slots}},stage/'unsharded_step_1.pt')
    checkpoint=tmp_path/'checkpoint'
    publish(stage,checkpoint,metadata={'tag':'step_1','mode':'exact'})
    tok=PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({str(i):i for i in range(32)},unk_token='0')),
                               unk_token='0',bos_token='1',eos_token='2',pad_token='0')
    tok.chat_template="{% for message in messages %}{{message['content']}}{% endfor %}"
    tok.save_pretrained(tmp_path/'tokenizer')
    output=tmp_path/'export'
    export(checkpoint,output,tmp_path/'tokenizer',ema=ema)
    restored=AutoModelForCausalLM.from_pretrained(output,local_files_only=True)
    expected_dtype=torch.bfloat16 if uniform_bf16 else torch.float32
    assert all(p.dtype==expected_dtype for p in restored.parameters())
    for name,value in convert_state_dict(state).items():
        torch.testing.assert_close(restored.state_dict()[name],value.to(expected_dtype),rtol=0,atol=0)
    assert json.loads((output/'export_receipt.json').read_text())['export_dtype']==str(expected_dtype)
