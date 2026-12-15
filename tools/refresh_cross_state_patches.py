"""Refresh new-file fork patch sections from an explicitly supplied source tree.

Does not change installed dependencies. Run --check to verify both patches against
recorded fork HEADs in disposable, minimal trees before installation.
"""
import argparse
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def refresh(patch, replacements):
    text = patch.read_text()
    for name, source in replacements.items():
        pattern = rf'^diff --git a/{re.escape(name)} b/{re.escape(name)}\n.*?(?=^diff --git |\Z)'
        found = re.search(pattern, text, flags=re.M | re.S)
        if not found or 'new file mode 100644\n' not in found[0]:
            raise ValueError(f'Expected an existing new-file patch: {name}')
        data = source.read_text()
        if not data.endswith('\n'):
            raise ValueError(f'Missing final newline: {source}')
        lines = data.splitlines()
        replacement = (f'diff --git a/{name} b/{name}\nnew file mode 100644\n'
                       f'--- /dev/null\n+++ b/{name}\n@@ -0,0 +1,{len(lines)} @@\n'
                       + ''.join('+' + line + '\n' for line in lines))
        text = text[:found.start()] + replacement + text[found.end():]
    patch.write_text(text)


def verify(patch, repository):
    # Populate only paths touched by the patch from immutable git HEAD content.
    with tempfile.TemporaryDirectory(prefix='mimir-patch-') as tmp:
        destination = Path(tmp)
        for name in re.findall(r'^--- a/(.+)$', patch.read_text(), flags=re.M):
            content = subprocess.check_output(['git', '-C', str(repository), 'show', f'HEAD:{name}'])
            path = destination / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        subprocess.run(['git', 'apply', '--check', str(patch)], cwd=destination, check=True)
        subprocess.run(['git', 'apply', str(patch)], cwd=destination, check=True)
        for name in re.findall(r'^\+\+\+ b/(.+\.py)$', patch.read_text(), flags=re.M):
            compile((destination / name).read_text(), name, 'exec')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--transformers-source', type=Path)
    parser.add_argument('--vllm-source', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.transformers_source:
        names = ['configuration_mimir2.py', 'modeling_mimir2.py', 'modular_mimir2.py', 'convert_mimir2_weights_to_hf.py']
        refresh(ROOT/'patches/transformers.patch', {f'src/transformers/models/mimir2/{name}': args.transformers_source/name for name in names})
    if args.vllm_source:
        refresh(ROOT/'patches/vllm.patch', {'vllm/model_executor/models/mimir2.py': args.vllm_source/'mimir2.py'})
    if args.check:
        for package in ['transformers', 'vllm']:
            verify(ROOT/f'patches/{package}.patch', ROOT/f'.runtime/dependencies/{package}')
            print(f'{package}: applies and Python syntax passes')


if __name__ == '__main__':
    main()
