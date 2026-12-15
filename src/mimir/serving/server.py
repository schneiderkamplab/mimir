"""Direct custom-vLLM serving. No proxy and no prompt rewriting."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request

@dataclass(frozen=True)
class ServerSpec:
    model: str
    gpus: str
    port: int = 8000
    eager: bool = False
    max_model_len: int | None = None
    template: str | None = None
    cuda_home: str | None = None
    dtype: str = "bfloat16"
    reference_model: bool = False
    python: str | None = None
    kv_cache_dtype: str | None = None
    reasoning_parser: str | None = None
    chat_template_kwargs: dict | None = None
    max_num_seqs: int | None = None
    max_num_batched_tokens: int | None = None

    def key(self):
        model=Path(self.model)
        receipt=(model/('reference_receipt.json' if self.reference_model else 'export_receipt.json')).read_bytes()
        template=Path(self.template).read_bytes() if self.template else b''
        return hashlib.sha256(receipt+template+json.dumps(self.__dict__,sort_keys=True).encode()).hexdigest()


def command(spec):
    cfg=json.loads((Path(spec.model)/'config.json').read_text())
    if spec.reference_model:
        receipt=json.loads((Path(spec.model)/'reference_receipt.json').read_text())
        if cfg.get('model_type')!='kolibri1' or not receipt.get('revision'):
            raise ValueError('Reference serving requires a pinned Kolibri model receipt')
        if receipt.get('config_sha256')!=hashlib.sha256((Path(spec.model)/'config.json').read_bytes()).hexdigest():
            raise ValueError('Reference configuration does not match its receipt')
        if not spec.python:raise ValueError('Reference serving requires an isolated interpreter')
    elif cfg.get('model_type')!='mimir2':raise ValueError('Only Mimir2 can be served without explicit reference mode')
    if cfg.get('recurrence_mode', 'hierarchical') != 'hierarchical':
        raise ValueError('Looped recurrence is not supported by the pinned inference forks')
    if cfg.get('h_residual_persistence') or cfg.get('h_branch_l_mixing'):
        raise ValueError('Persistent H streams and branch-specific L mixing require inference fork support')
    if cfg.get('mos_sparse') and not spec.eager:raise ValueError('Sparse MoS requires explicitly selected eager execution')
    if not spec.gpus or any(not s.isdigit() for s in spec.gpus.split(',')):raise ValueError('Explicit GPU indices required')
    args=[spec.python or sys.executable,'-m','vllm.entrypoints.openai.api_server','--model',spec.model,
          '--host','127.0.0.1','--port',str(spec.port),'--tensor-parallel-size',str(len(spec.gpus.split(',')))]
    if spec.dtype not in ('bfloat16','float16','float32'):raise ValueError('Unsupported serving dtype')
    args.extend(['--dtype',spec.dtype])
    if cfg.get('ngram_orders'):args.append('--no-async-scheduling')
    if spec.eager:args.append('--enforce-eager')
    if spec.max_model_len:args.extend(['--max-model-len',str(spec.max_model_len)])
    if spec.template:args.extend(['--chat-template',spec.template])
    for flag,value in [('--kv-cache-dtype',spec.kv_cache_dtype),('--reasoning-parser',spec.reasoning_parser),
                       ('--max-num-seqs',spec.max_num_seqs),('--max-num-batched-tokens',spec.max_num_batched_tokens)]:
        if value is not None:args.extend([flag,str(value)])
    if spec.chat_template_kwargs is not None:args.extend(['--default-chat-template-kwargs',json.dumps(spec.chat_template_kwargs)])
    if spec.reference_model:args.extend(['--generation-config','vllm'])
    return args


def environment(spec):
    env=os.environ | {'CUDA_VISIBLE_DEVICES':spec.gpus}
    bins=[str(Path(spec.python or sys.executable).parent)]
    if spec.cuda_home:
        root=Path(spec.cuda_home).absolute()
        if not (root/'bin/nvcc').is_file():raise ValueError(f'CUDA compiler missing under {root}')
        env.update(CUDA_HOME=str(root),CUDA_PATH=str(root))
        bins.insert(0,str(root/'bin'))
    env['PATH']=os.pathsep.join(bins+[env.get('PATH','')])
    return env


def serve(model,port,gpus,*,eager=False):
    spec=ServerSpec(str(model),gpus,port,eager)
    subprocess.run(command(spec),env=environment(spec),check=True)

class ServerPool:
    """Reuse exactly compatible servers for the life of a scheduler worker."""
    def __init__(self,root):self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.entries={}
    def acquire(self,spec,timeout=300):
        key=spec.key()
        if key in self.entries:
            proc,handle=self.entries[key]
            if proc.poll() is None:return f'http://127.0.0.1:{spec.port}/v1'
            handle.close();del self.entries[key]
        handle=(self.root/f'{key}.log').open('ab')
        proc=subprocess.Popen(command(spec),env=environment(spec),stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
        self.entries[key]=(proc,handle);deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            if proc.poll() is not None:raise RuntimeError(f'Owned vLLM server exited (code {proc.returncode}); log: {handle.name}')
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{spec.port}/health',timeout=1):return f'http://127.0.0.1:{spec.port}/v1'
            except OSError:time.sleep(1)
        self.close();raise TimeoutError('Server readiness timeout')
    def close(self):
        import signal
        for proc,handle in self.entries.values():
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=30)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            handle.close()
        self.entries.clear()
