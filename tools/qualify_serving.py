"""Wait for a free GPU, then check actual Mimir2 server generation and reuse."""
import argparse,json,time,urllib.request
from pathlib import Path
from mimir.scheduling.idle import available
from mimir.serving.server import ServerPool,ServerSpec


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--gpu',default='0')
    parser.add_argument('--port',type=int,default=18200)
    parser.add_argument('--cuda-home',required=True)
    parser.add_argument('--suite',type=Path,help='Optional small qualification suite; never edits the campaign suite')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    while True:
        free,reason=available([args.gpu])
        if free:break
        (args.output/'status.json').write_text(json.dumps({'state':'waiting','reason':reason}))
        time.sleep(10)
    pool=ServerPool(args.output/'server')
    try:
        spec=ServerSpec(str(args.model.absolute()),args.gpu,args.port,max_model_len=4096,cuda_home=args.cuda_home)
        url=pool.acquire(spec,timeout=600)
        assert pool.acquire(spec)==url
        payload={'model':str(args.model.absolute()),'messages':[{'role':'user','content':'What is 2 + 2?'}],
                 'max_tokens':8,'temperature':0}
        req=urllib.request.Request(url+'/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=120) as response:result=json.load(response)
        assert result['choices'] and result['usage']['completion_tokens']>0
        if args.suite:
            from mimir.evaluation.clients import evaluate
            evaluate(args.suite,str(args.model.absolute()),args.output/'evaluation',base_url=url)
        (args.output/'result.json').write_text(json.dumps({'status':'passed','model':str(args.model),'server':spec.__dict__,'response':result},indent=2)+'\n')
        print('Serving generation passed:',args.model,flush=True)
    finally:pool.close()

if __name__=='__main__':main()
