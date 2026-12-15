"""Install the pinned serving-only CUDA compiler under an isolated target."""
import argparse,json,subprocess,sys
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target',type=Path)
    parser.add_argument('--uv',default=str(Path(sys.executable).parent/'uv'))
    args=parser.parse_args()
    record=json.loads((Path(__file__).resolve().parents[1]/'provenance/serving-toolchain.json').read_text())
    subprocess.run([args.uv,'pip','install','--python',sys.executable,'--target',str(args.target),
                    *record['packages']],check=True)
    root=args.target/record['cuda_home_relative_to_target']
    for link,value in record['post_install_symlinks'].items():
        path=root/link
        if not path.exists():path.symlink_to(value)
    subprocess.run([str(root/'bin/nvcc'),'--version'],check=True)
    print(root.absolute())

if __name__=='__main__':main()
