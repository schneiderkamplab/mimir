"""Qualify a pinned reference server before releasing dependent evaluations."""
import argparse,json,urllib.request
from pathlib import Path
from mimir.serving.server import ServerPool,ServerSpec
from mimir.evaluation.clients import evaluate


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--suite',type=Path)
    parser.add_argument('--euroeval-python')
    args=parser.parse_args();spec=ServerSpec(**json.loads(args.spec.read_text()))
    args.output.mkdir(parents=True,exist_ok=True);pool=ServerPool(args.output/'server')
    try:
        url=pool.acquire(spec,timeout=1200)
        responses=[]
        for prompt in ['Reply with the number 4.','Antworte nur mit der Zahl 4.']:
            payload={'model':spec.model,'messages':[{'role':'user','content':prompt}], 'temperature':0,'max_tokens':32}
            request=urllib.request.Request(url+'/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(request,timeout=120) as response:result=json.load(response)
            assert result['choices'][0]['message'].get('content'),result
            responses.append(result)
        if args.suite:
            controls={'euroeval_python':args.euroeval_python} if args.euroeval_python else None
            evaluate(args.suite,spec.model,args.output/'evaluation',base_url=url,controls=controls)
        (args.output/'result.json').write_text(json.dumps({'status':'passed','spec':spec.__dict__,'responses':responses},indent=2)+'\n')
    finally:pool.close()

if __name__=='__main__':main()
