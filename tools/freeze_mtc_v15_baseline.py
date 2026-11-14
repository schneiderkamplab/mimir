"""Freeze the already verified DFM11 reference; serial reads, resumable hashes."""
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from mtc_direct_workers import digest,write_json
ROOT=Path(__file__).resolve().parents[1]
def main():
    reference=Path(sys.argv[1]);receipt=json.loads((reference.parent/'verified.json').read_text())
    if receipt.get('status')!='matched' or receipt.get('verified_files')!=41:raise ValueError('DFM11 reference is not verified')
    target=ROOT/'MTCv1.5/expected_dfm11.json'
    result=json.loads(target.read_text()) if target.exists() else dict(files={},metadata={})
    files=sorted(reference.rglob('*.npy'))
    if len(files)!=41:raise ValueError('Expected 41 arrays')
    for p in files:
        key=p.relative_to(reference).as_posix()
        if key not in result['files']:
            result['files'][key]=dict(size=p.stat().st_size,sha256=digest(p));write_json(target,result)
        print('Frozen',len(result['files']),'/41',key,flush=True)
    sys.path.insert(0,str(ROOT/'MTCv1'))
    from scripts.mtc_portable import metadata
    result['metadata']=metadata(json.loads((reference/'metadata.json').read_text()))
    result['reference_verification']=receipt
    write_json(target,result)
if __name__=='__main__':main()
