import numpy as np
FIELDS=("inst_start","inst_len","resp_start","resp_len")
CHUNK=1000000
def merge_epoch(base, additions, output, offset, seed):
    """Uniformly shuffle complete rows; offset only the added token pointers."""
    output.mkdir(parents=True, exist_ok=True)
    n = len(np.load(base / 'inst_len.npy', mmap_mode='r'))
    m = len(np.load(additions / 'inst_len.npy', mmap_mode='r'))
    perm = np.random.default_rng(seed).permutation(n + m)
    totals = {'base': 0, 'additions': 0}
    for field in FIELDS:
        a = np.load(base / (field + '.npy'), mmap_mode='r')
        b = np.load(additions / (field + '.npy'), mmap_mode='r')
        if len(a) != n or len(b) != m:
            raise ValueError('Mismatched index lengths')
        dst = np.lib.format.open_memmap(output / (field + '.npy'), mode='w+', dtype=np.uint64, shape=(n+m,))
        for start in range(0, n+m, CHUNK):
            p = perm[start:start+CHUNK]
            mask = p < n
            values = np.empty(len(p), dtype=np.uint64)
            values[mask] = a[p[mask]]
            values[~mask] = b[p[~mask]-n]
            if field.endswith('_start'):
                values[~mask] += offset
            else:
                totals['base'] += int(values[mask].sum())
                totals['additions'] += int(values[~mask].sum())
            dst[start:start+len(p)] = values
        dst.flush()
        del dst
    return dict(totals, base_rows=n, added_rows=m)
