"""Run a bounded deterministic campaign via the existing persistent queue/worker.

Run from repo root with the environment that has CUDA PyTorch installed.
No model-generated commands or code are accepted.
"""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import time

from research_lab.__main__ import process
from research_lab.store import Store
from research_lab.reports import write, daily_report
from research_lab.workload_reports import summarize, markdown
from research_lab.workloads import BASELINE_PROTOCOL, FIXTURE_PROTOCOL_ID


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='.research-lab/issue6-final-v2')
    parser.add_argument('--max-size', type=int, choices=[128,512,1024,2048,4096,8000], default=1024)
    parser.add_argument('--runtime-seconds', type=int, default=1200)
    parser.add_argument('--allow-gpu', action='store_true', required=True)
    args = parser.parse_args()
    if not 600 <= args.runtime_seconds <= 1800:
        parser.error('runtime-seconds must be 600-1800')
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    state_path = root/'campaign.json'
    now = datetime.now(timezone.utc)
    config = {'max_size':args.max_size,'runtime_seconds':args.runtime_seconds,
              'numerical_protocol':BASELINE_PROTOCOL['id'],'fixture_protocol':FIXTURE_PROTOCOL_ID}
    if state_path.exists():
        campaign = json.loads(state_path.read_text())
        if campaign['config'] != config:
            parser.error('Campaign limits are immutable; use another root')
    else:
        campaign = {'config':config,'created_at':now.isoformat(),
                    'deadline':(now+timedelta(seconds=args.runtime_seconds)).isoformat()}
        write(state_path,json.dumps(campaign,indent=2))
    os.environ['RESEARCH_GPU_EXCLUSIVE']='1'
    store = Store(root/'lab.sqlite3')
    tasks = []
    for size in (128,512,1024,2048,4096,8000):
        if size > args.max_size:
            break
        for device in ('cpu','cuda'):
            tasks.append(('numerical_baseline',{'size':size,'device':device,'seed':17,'repeat':3,'memory_mb':6144,
                          'protocol_id':BASELINE_PROTOCOL['id']},600))
    for backend in ('cpu','cuda','qwen'):
        tasks.append(('qwen_fixture',{'fixture':'fixtures/matmul-2x2-v1.json','backend':backend,
                      'repeat':3,'model':'qwen2.5:3b' if backend=='qwen' else None,'protocol_id':FIXTURE_PROTOCOL_ID},300))
    try:
        for kind,payload,timeout in tasks:
            key = 'issue6:' + hashlib.sha256(json.dumps([kind,payload],sort_keys=True).encode()).hexdigest()
            existing = next((j for j in store.all() if j['dedupe_key']==key),None)
            if existing and existing['state']=='completed':
                continue
            if existing and existing['state']=='failed':
                raise RuntimeError(f"Recorded failure in task {existing['id']}; use a new campaign for intentional retry")
            if (root/'stop').exists() or (root/'pause').exists():
                raise RuntimeError('Operator pause/stop flag')
            remaining = (datetime.fromisoformat(campaign['deadline'])-datetime.now(timezone.utc)).total_seconds()
            if remaining < timeout:
                raise RuntimeError('Insufficient remaining wall budget for another bounded task')
            number = existing['id'] if existing else store.enqueue(kind,payload,max_attempts=1,timeout_seconds=timeout,dedupe_key=key)
            print(f'Running {number}: {kind} {payload}',flush=True)
            process(store,root/'artifacts',worker_id='workload-campaign',lease_seconds=30,task_ids=[number])
            job = next(j for j in store.all() if j['id']==number)
            if job['state']!='completed':
                raise RuntimeError(job.get('error') or 'Task still leased; resume after it finishes/expires')
            if kind=='numerical_baseline' and job['result']['status']!='measured':
                raise RuntimeError('Numerical baseline correctness failed; stopping size ramp')
            # Allow the device to settle between isolated jobs; inference is unloaded.
            time.sleep(.5)
    finally:
        summary = summarize(store.all())
        write(root/'summary.json',json.dumps(summary,indent=2))
        write(root/'summary.md',markdown(summary))
        today = datetime.now(timezone.utc).date()
        write(root/'artifacts/daily'/f'{today.isoformat()}.md',daily_report(store.all(),today))
        print(root/'summary.md',flush=True)


if __name__=='__main__':
    main()
