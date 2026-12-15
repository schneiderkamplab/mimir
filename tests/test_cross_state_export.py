"""Cross-state HF visibility, recurrent cache slots and conversion contracts."""
import torch
from transformers import Mimir2Config,Mimir2ForCausalLM
from transformers.models.mimir2.convert_mimir2_weights_to_hf import convert_state_dict


def model():
    torch.manual_seed(13)
    c=Mimir2Config(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
        num_attention_heads=2,head_dim=8,max_position_embeddings=64,bp_steps=8,
        embedding_scale=1.,recurrent_cross_attention=True)
    return Mimir2ForCausalLM(c).eval()


def test_cross_cache_slots_survive_config_roundtrip():
    m=model();assert m.config.num_hidden_layers==16
    c=Mimir2Config.from_dict(m.config.to_dict())
    assert c.num_hidden_layers==16 and c.recurrent_cross_attention


def test_cross_prefix_future_and_batch_isolation():
    m=model();ids=torch.tensor([[1,2,3,4],[5,6,7,8]]);prefix=torch.tensor([[1,1,0,0],[1,1,0,0]])
    with torch.no_grad():
        original=m(ids,token_type_ids=prefix,use_cache=False).logits
        changed=ids.clone();changed[0,-1]=9;changed[1]=torch.tensor([10,11,12,13])
        actual=m(changed,token_type_ids=prefix,use_cache=False).logits
    torch.testing.assert_close(original[0,:3],actual[0,:3],rtol=0,atol=0)
    assert not torch.equal(original[0,3],actual[0,3])


def test_cross_cached_decode_matches_full_prefix():
    m=model();ids=torch.tensor([[1,2,3,4,5]]);prefix=torch.tensor([[1,1,0,0,0]])
    with torch.no_grad():
        cached=m(ids[:,:3],token_type_ids=prefix[:,:3],use_cache=True)
        for length in [4,5]:
            cached=m(ids[:,length-1:length],token_type_ids=prefix[:,length-1:length],
                attention_mask=torch.ones(1,length,dtype=torch.long),past_key_values=cached.past_key_values,use_cache=True)
            full=m(ids[:,:length],token_type_ids=prefix[:,:length],use_cache=False)
            torch.testing.assert_close(cached.logits[:,-1],full.logits[:,-1],rtol=1e-5,atol=1e-6)
        assert len(cached.past_key_values.layers)==16


def test_native_cross_projection_conversion():
    gq=torch.arange(32*16).reshape(32,16).float();kv=gq+1000;output=torch.eye(16)
    for level in ['H','L']:
        src=f'model.{level}_level.cross_injection';dst=f'model.{level}_module.cross_injection'
        converted=convert_state_dict({src+'.gqkv_proj.gate_query.weight':gq,src+'.gqkv_proj.key_value.weight':kv,src+'.o_proj.weight':output})
        for name,value in [('gate_proj',gq[:16]),('q_proj',gq[16:]),('k_proj',kv[:16]),('v_proj',kv[16:]),('o_proj',output)]:
            torch.testing.assert_close(converted[dst+'.'+name+'.weight'],value,rtol=0,atol=0)
