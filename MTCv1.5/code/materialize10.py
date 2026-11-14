"""Materialize a complete HF task map; fail closed on missing/ambiguous inputs."""
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import pyarrow as pa
import pyarrow.parquet as pq


def hrm(row):
    messages = row['messages']
    if len(messages) != 2 or [m['role'] for m in messages] != ['user', 'assistant'] or any(not isinstance(m.get('content'), str) for m in messages):
        raise ValueError('Cannot invert HRM export without a plain user/assistant pair')
    return {'condition': row.get('condition', 'direct'), 'instruction': messages[0]['content'], 'response': messages[1]['content']}


def materialize(source, target, native=False):
    stage = target.with_name(target.name + '.partial')
    if target.suffix == '.parquet':
        if native:
            schema=pa.schema([('messages',pa.list_(pa.struct([('role',pa.string()),('content',pa.string())]))),('source_file',pa.string()),('upstream_metadata',pa.string())])
        else:
            schema = pa.schema([(k, pa.string()) for k in ('condition','instruction','response')])
        with source.open() as inp, pq.ParquetWriter(stage, schema, compression='zstd') as out:
            batch = []
            for line in inp:
                row = json.loads(line)
                if native:
                    if set(row)-set(schema.names) or not isinstance(row.get('messages'),list):
                        raise ValueError('Unexpected native Parquet row schema')
                    if any(set(m)!={'role','content'} or not all(isinstance(m[k],str) for k in ('role','content')) for m in row['messages']):
                        raise ValueError('Unexpected native message schema; refusing field loss')
                    batch.append(row)
                else:
                    if 'condition' not in row:
                        raise ValueError('Parquet without HRM condition needs explicit schema reconstruction')
                    batch.append(hrm(row))
                if len(batch) >= 512:
                    out.write_table(pa.Table.from_pylist(batch, schema=schema)); batch=[]
            if batch:
                out.write_table(pa.Table.from_pylist(batch, schema=schema))
    else:
        opener = gzip.open if target.name.endswith('.gz') else open
        with source.open() as inp, opener(stage, 'wt', encoding='utf-8') as out:
            for line in inp:
                row = json.loads(line)
                if 'condition' in row:
                    row = hrm(row)
                out.write(json.dumps(row, ensure_ascii=False)+'\n')
    stage.replace(target)

