"""Compare old/new persistent Rust workers on identical sampled production trips."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import time


def wait(process, path, timeout=1800):
    started=time.monotonic()
    while not path.exists():
        if process.poll() is not None:
            raise RuntimeError(f'Worker exited: {process.returncode}; see {path.parent / "worker.log"}')
        if time.monotonic()-started>timeout:
            raise TimeoutError(str(path))
        time.sleep(.1)


def rss(pid):
    values={}
    for line in Path(f'/proc/{pid}/status').read_text().splitlines():
        if line.startswith(('VmRSS:','VmHWM:')):
            key,value,*_=line.split();values[key.rstrip(':')]=int(value)
    return values


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('new_binary',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--sample',type=int,default=4096)
    parser.add_argument('--passes',type=int,default=3)
    args=parser.parse_args()
    threads=int(os.environ.get('SLURM_CPUS_PER_TASK','1'))
    source=args.source.resolve();output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    requests=json.loads((source/'requests.json').read_text())
    selected=random.Random(518745).sample(requests,min(args.sample,len(requests)))
    defaults=json.loads((source/'manifest.json').read_text())['settings']['initial']
    rows=[json.loads(p.read_text())['record'] for p in sorted((source/'evaluations').glob('*.json'))]
    feasible=[r for r in rows if r['parameters']['wait']>=1]
    best=min(feasible,key=lambda r:r['train_loss'])['parameters']
    cases=[defaults,best]*args.passes
    reference={};measurements=[]
    for label,binary in [('old',source/'rust_worker/target/release/pt-routing-dib-worker'),('fixed',args.new_binary.resolve())]:
        root=output/label;root.mkdir()
        for name in ['timetable.bin','metadata.json']:(root/name).symlink_to(source/name)
        (root/'requests.json').write_text(json.dumps(selected))
        floor=json.loads((source/'cost_floor.json').read_text());floor['wait']=1.
        (root/'cost_floor.json').write_text(json.dumps(floor))
        env=os.environ.copy();env.update(MALLOC_ARENA_MAX='2',MALLOC_TRIM_THRESHOLD_='131072')
        with (root/'worker.log').open('w') as log:
            process=subprocess.Popen([str(binary),str(root),str(threads)],stdin=subprocess.PIPE,text=True,
                                     stdout=log,stderr=log,env=env)
            try:
                wait(process,root/'ready.json')
                print(json.dumps(dict(backend=label,startup=rss(process.pid))),flush=True)
                for i,p in enumerate(cases):
                    path=root/f'response_{i}.json';start=time.monotonic()
                    process.stdin.write(json.dumps(dict(parameters=p,output=str(path)))+'\n');process.stdin.flush()
                    wait(process,path)
                    result=json.loads(path.read_text());path.unlink()
                    if 'error' in result:raise RuntimeError(result['error'])
                    if label=='old':reference[i]=result['results']
                    elif reference[i]!=result['results']:raise AssertionError(f'Routes differ for evaluation {i}')
                    row=dict(backend=label,evaluation=i,queries=len(selected),threads=threads,
                             seconds=time.monotonic()-start,**rss(process.pid),diagnostics=result.get('diagnostics',{}))
                    measurements.append(row)
                    (output/'measurements.json').write_text(json.dumps(measurements,indent=2))
                    print(json.dumps({k:v for k,v in row.items() if k!='diagnostics'}),flush=True)
            finally:
                if process.poll() is None:
                    process.stdin.close()
                    try:process.wait(timeout=10)
                    except subprocess.TimeoutExpired:process.kill();process.wait()
    (output/'summary.json').write_text(json.dumps(dict(queries=len(selected),evaluations_per_backend=len(cases),
        threads=threads,metrics_identical=True,measurements=measurements),indent=2))


if __name__=='__main__':main()
