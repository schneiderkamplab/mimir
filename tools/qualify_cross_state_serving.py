"""Bounded tiny-model HF/vLLM parity; caller must admit GPU use beforehand."""
import argparse
import json
from pathlib import Path
import torch
from transformers import Mimir2Config, Mimir2ForCausalLM


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(21)
    config=Mimir2Config(vocab_size=128,hidden_size=128,intermediate_size=256,
        num_hidden_layers=1,num_attention_heads=2,head_dim=64,max_position_embeddings=64,
        bp_steps=8,embedding_scale=1.,recurrent_cross_attention=True,
        pad_token_id=0,eos_token_id=None,bos_token_id=None)
    model=Mimir2ForCausalLM(config).eval().to(torch.bfloat16)
    model.save_pretrained(args.output/'model')
    prompts=[[1,2,3],[4,5,6,7],[8,9]]
    from vllm import LLM, SamplingParams
    engine=LLM(model=str(args.output/'model'),skip_tokenizer_init=True,
        dtype='bfloat16',max_model_len=32,max_num_seqs=2,max_num_batched_tokens=64,
        enforce_eager=True,enable_prefix_caching=False,enable_chunked_prefill=False,
        kv_cache_memory_bytes=64*1024*1024,gpu_memory_utilization=.02,
        async_scheduling=False,seed=21,attention_backend='FLASH_ATTN',max_logprobs=128)
    results=engine.generate([{'prompt_token_ids':x} for x in prompts],
        SamplingParams(temperature=0,max_tokens=4,ignore_eos=True,logprobs=-1),use_tqdm=False)
    errors=[]
    with torch.no_grad():
        for prompt,result in zip(prompts,results,strict=True):
            generated=result.outputs[0]
            for step,token in enumerate(generated.token_ids):
                ids=torch.tensor([prompt+list(generated.token_ids[:step])])
                prefix=torch.tensor([[1]*len(prompt)+[0]*step])
                expected=model(ids,token_type_ids=prefix,use_cache=False).logits[0,-1].float().log_softmax(-1)
                observed=torch.tensor([generated.logprobs[step][i].logprob for i in range(config.vocab_size)])
                error=(observed-expected).abs().max().item();errors.append(error)
                torch.testing.assert_close(observed,expected,rtol=0,atol=.08)
                if token!=expected.argmax().item():
                    assert expected.max()-expected[token] < .08, 'Non-numerical greedy mismatch'
    (args.output/'result.json').write_text(json.dumps({'passed':True,'requests':len(prompts),
        'decode_tokens':sum(len(x.outputs[0].token_ids) for x in results),
        'max_logprob_error':max(errors),'cache_slots':config.num_hidden_layers,
        'scope':'tiny BF16 TP1 eager prefill and cached decode; not production performance'},indent=2)+'\n')
    print((args.output/'result.json').read_text())

if __name__=='__main__':main()
