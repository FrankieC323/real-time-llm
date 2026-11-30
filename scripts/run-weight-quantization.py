"""One bounded, restart-safe experiment through the existing worker."""
import argparse
import ctypes
from datetime import datetime,timezone
import json
import os
from pathlib import Path

from research_lab.__main__ import process
from research_lab.reports import daily_report,write
from research_lab.store import Store
from research_lab.weight_quantization import PROTOCOL_ID,validate
from research_lab.quantization_reports import markdown


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True)
    parser.add_argument('--stage',choices=['int8','int4'],required=True)
    parser.add_argument('--validated-int8-root',help='Required before an INT4 campaign')
    parser.add_argument('--allow-gpu',action='store_true',required=True)
    parser.add_argument('--keep-awake',action='store_true')
    args=parser.parse_args()
    payload={'protocol_id':PROTOCOL_ID,'stage':args.stage}; validate(payload)
    if args.stage=='int4':
        if not args.validated_int8_root: parser.error('INT4 requires --validated-int8-root')
        prior=Store(Path(args.validated_int8_root)/'lab.sqlite3').all()
        if len(prior)!=1 or prior[0]['state']!='completed' or prior[0]['payload']!={'protocol_id':PROTOCOL_ID,'stage':'int8'}:
            parser.error('No completed INT8 evidence at prerequisite root')
        evidence=prior[0]['result']
        if evidence['status']!='measured' or not all(c['quality_passed'] for c in evidence['cases'].values()):
            parser.error('INT8 prerequisite failed validation')
    root=Path(args.root); root.mkdir(parents=True,exist_ok=True)
    store=Store(root/'lab.sqlite3')
    old=store.all()
    if old:
        if len(old)!=1 or old[0]['payload']!=payload: raise RuntimeError('Use a separate root for each stage')
        if old[0]['state']=='completed':
            print('Already complete; evidence retained at',root);return
        raise RuntimeError('Prior incomplete/failed attempt: inspect retained evidence before a new campaign root')
    if (root/'stop').exists() or (root/'pause').exists(): raise RuntimeError('Operator stop/pause')
    awake=False;os.environ['RESEARCH_GPU_EXCLUSIVE']='1'
    try:
        if args.keep_awake and os.name=='nt':
            if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001): raise RuntimeError('Idle sleep guard failed')
            awake=True
        number=store.enqueue('weight_quantization',payload,max_attempts=1,timeout_seconds=120)
        process(store,root/'artifacts',worker_id='weight-quantization',lease_seconds=120,task_ids=[number])
        job=store.all()[0]
        write(root/'result.json',json.dumps(job,indent=2,allow_nan=False))
        write(root/'summary.md',markdown(job))
        if job['state']!='completed': raise RuntimeError(job.get('error') or 'Task not completed')
        result=job['result']
        if result['status']!='measured' or not result['cases']['int8']['quality_passed']:
            raise RuntimeError('INT8 validation failed; do not advance to INT4')
        print(json.dumps({name:{key:case[key] for key in ('median_seconds','quality_passed','implementation_passed','storage')}
                          for name,case in result['cases'].items()},indent=2))
    finally:
        if awake: ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        today=datetime.now(timezone.utc).date()
        write(root/'artifacts/daily'/f'{today}.md',daily_report(store.all(),today))


if __name__=='__main__':main()
