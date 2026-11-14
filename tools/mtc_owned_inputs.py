"""Keep verified HF payloads in repository-owned, content-addressed storage."""
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'builds' / 'hf-input-cache'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def own_input(source, spec, cache=None):
    """Copy/reflink into our cache, check full bytes, then publish atomically.

    No hard links: subsequent writes to the old cache cannot change this copy.
    """
    cache = Path(cache or CACHE)
    digest = spec['sha256']
    if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('Invalid SHA256')
    folder = cache / digest[:2]
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / digest
    with (folder / (digest + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.is_file() and not target.is_symlink():
            if target.stat().st_size == spec['size'] and sha256(target) == digest:
                return target
            raise ValueError('Owned cache digest mismatch')
        if target.is_symlink():
            raise ValueError('Owned cache must not contain payload symlinks')
        temporary = folder / (digest + '.partial')
        temporary.unlink(missing_ok=True)
        try:
            subprocess.run(['cp', '--reflink=auto', '--', str(source), str(temporary)], check=True)
            if temporary.stat().st_size != spec['size'] or sha256(temporary) != digest:
                raise ValueError('Pinned input mismatch')
            with temporary.open('rb') as stream:
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    return target
