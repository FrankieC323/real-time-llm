"""Export recorded results without rerunning work or inventing measurements."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from research_lab.store import Store


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root, output = Path(args.root), Path(args.output)
    jobs = Store(root/'lab.sqlite3').all()
    workspace = str(Path.cwd().resolve())
    def normalize(value):
        if isinstance(value, dict):
            return {k:normalize(v) for k,v in value.items()}
        if isinstance(value, list):
            return [normalize(v) for v in value]
        if isinstance(value, str) and workspace in value:
            return value.replace(workspace,'${WORKSPACE}')
        return value
    unmodified = json.dumps(jobs,indent=2,allow_nan=False).encode()
    raw = json.dumps(normalize(jobs),indent=2,allow_nan=False).encode()
    compressed = gzip.compress(raw,mtime=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(compressed)
    metadata = {'artifact':output.name,'compressed_sha256':hashlib.sha256(compressed).hexdigest(),
                'uncompressed_sha256':hashlib.sha256(raw).hexdigest(),
                'original_local_export_sha256':hashlib.sha256(unmodified).hexdigest(),
                'normalization':'Only workspace path prefixes replaced with ${WORKSPACE}; measurement values and raw model responses unchanged',
                'local_database':str(root/'lab.sqlite3').replace('\\','/'), 'job_count':len(jobs),
                'source_commits':sorted({j['result']['provenance']['commit_sha'] for j in jobs if j.get('result')}),
                'working_tree_dirty_values':sorted({j['result']['provenance']['working_tree_dirty'] for j in jobs if j.get('result')}),
                'protocol_ids':sorted({j['result'].get('protocol_id') or j['result'].get('protocol',{}).get('id','unknown') for j in jobs if j.get('result')}),
                'statuses':{str(j['id']):(j.get('result') or {}).get('status',j['state']) for j in jobs}}
    output.with_suffix('.manifest.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(json.dumps(metadata,indent=2))


if __name__ == '__main__':
    main()
