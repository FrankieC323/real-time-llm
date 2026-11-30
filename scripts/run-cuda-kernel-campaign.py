"""Bounded local CUDA campaign: trusted kernels, persistent queue, idle-sleep guard."""
import argparse
import ctypes
from datetime import datetime,timedelta,timezone
import hashlib
import json
import os
from pathlib import Path

from research_lab.store import Store
from research_lab.__main__ import process
from research_lab.reports import write,daily_report
from research_lab.cuda_matmul import PROTOCOL_ID
from research_lab.cuda_kernel_reports import summarize,markdown


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='.research-lab/cuda-kernels-final')
    p.add_argument('--max-size',type=int,choices=[128,512,1024,2048,4096,8000],default=2048)
    p.add_argument('--repeat',type=int,default=10);p.add_argument('--allow-gpu',action='store_true',required=True)
    p.add_argument('--keep-awake',action='store_true');args=p.parse_args()
    if not 3<=args.repeat<=20:p.error('repeat must be 3-20')
    root=Path(args.root);root.mkdir(parents=True,exist_ok=True);store=Store(root/'lab.sqlite3')
    config={'max_size':args.max_size,'repeat':args.repeat,'protocol_id':PROTOCOL_ID}
    state_path=root/'campaign.json';now=datetime.now(timezone.utc)
    if state_path.exists():
        state=json.loads(state_path.read_text())
        if state['config']!=config:p.error('New configuration requires another campaign root')
    else:
        state={'config':config,'started_at':now.isoformat(),'deadline':(now+timedelta(seconds=1200)).isoformat(),
               'keep_awake_requested':args.keep_awake};write(state_path,json.dumps(state,indent=2))
    awake=False;os.environ['RESEARCH_GPU_EXCLUSIVE']='1'
    try:
        if args.keep_awake and os.name=='nt':
            if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):raise RuntimeError('Idle sleep request failed')
            awake=True
        for size in (128,512,1024,2048,4096,8000):
            if size>args.max_size:break
            for dtype in ('fp32','fp16','bf16','tf32_allowed'):
                payload={'size':size,'dtype':dtype,'repeat':args.repeat,'seed':17,'protocol_id':PROTOCOL_ID}
                key='native-kernels:'+hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
                old=next((j for j in store.all() if j['dedupe_key']==key),None)
                if old and old['state']=='completed':continue
                if old:raise RuntimeError('An earlier attempt did not complete; inspect it before a new bounded campaign')
                if (root/'pause').exists() or (root/'stop').exists():raise RuntimeError('Operator stop/pause')
                if (datetime.fromisoformat(state['deadline'])-datetime.now(timezone.utc)).total_seconds()<120:raise RuntimeError('Wall budget exhausted')
                number=store.enqueue('cuda_kernel_experiment',payload,max_attempts=1,timeout_seconds=120,dedupe_key=key)
                print('Running',number,size,dtype,flush=True)
                process(store,root/'artifacts',worker_id='native-kernel-campaign',lease_seconds=120,task_ids=[number])
                job=next(j for j in store.all() if j['id']==number)
                if job['state']!='completed':raise RuntimeError(job.get('error') or 'Task still leased')
    finally:
        if awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        summary=summarize(store.all());write(root/'summary.json',json.dumps(summary,indent=2));write(root/'summary.md',markdown(summary))
        today=datetime.now(timezone.utc).date();write(root/'artifacts/daily'/f'{today}.md',daily_report(store.all(),today))
        print(root/'summary.md',flush=True)


if __name__=='__main__':main()
