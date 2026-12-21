"""Continue an already successful real preflight, with automatic failure stops."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--run',type=Path,required=True)
a=p.parse_args();run=a.run.resolve()
preflight=run/'preflight/preflight.json'
report=json.loads(preflight.read_text())
if not report.get('passed'):raise RuntimeError('preflight did not pass')
status_path=run/'pipeline_status.json'
def stage(name,command):
    status=dict(stage=name,status='running',pid=os.getpid(),command=command,started_unix=time.time())
    status_path.write_text(json.dumps(status,indent=2));print('START',name,flush=True)
    code=subprocess.call(command,cwd=ROOT)
    status.update(status='complete' if code==0 else 'failed',exit_code=code,ended_unix=time.time())
    status_path.write_text(json.dumps(status,indent=2))
    if code:raise SystemExit(code)
common=['--train-cache','outputs/perception_guided/online_train','--val-cache','outputs/perception_guided/online_val',
        '--device','cuda:0','--feature-device','cuda:1','--learning-rate','1e-5','--gradient-accumulation','8',
        '--candidates','16','--solver-steps','10','--seed','42']
py=sys.executable
stage('bounded_pilot_cache',[py,'research/perception_guided/cache_pilot.py','--output',str(run/'bounded_cache.json')])
stage('pilot',[py,'-m','qwen_drive_guided.train','--stage','pilot',*common,'--steps','200','--eval-every','200',
               '--previous-stage',str(preflight),'--output',str(run/'pilot')])
stage('full',[py,'-m','qwen_drive_guided.train','--stage','full',*common,'--steps','200','--eval-every','1000',
              '--previous-stage',str(run/'pilot/pilot.json'),'--resume',str(run/'pilot/best.pt'),'--output',str(run/'full')])
stage('comparison',[py,'-m','qwen_drive_guided.compare','--val-cache','outputs/perception_guided/online_val',
                    '--checkpoint',str(run/'full/best.pt'),'--output',str(run/'comparison')])
stage('latency',[py,'research/perception_guided/benchmark_latency.py','--checkpoint',str(run/'full/best.pt'),
                 '--output',str(run/'latency')])
status_path.write_text(json.dumps(dict(status='complete',stage='all',ended_unix=time.time()),indent=2))
