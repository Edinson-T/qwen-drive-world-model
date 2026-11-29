"""Wait for shared exports, fit fixed teachers, train B/C on two GPUs and report."""
import json,os,subprocess,sys,time
from pathlib import Path
from ..object_metrics import atomic_json

def main():
    root=Path('outputs/world_model/visual_latent');logs=root/'logs';logs.mkdir(exist_ok=True)
    while not all((root/f'export_worker{i}.json').exists() for i in (0,1)):
        atomic_json(root/'pipeline_status.json',dict(stage='exporting',cached=len(list((root/'features').glob('*.npy')))))
        time.sleep(3)
    manifest=json.loads((root/'manifest.json').read_text())
    for row in manifest['frames']:
        assert (root/'features'/(row['key']+'.npy')).exists()
        assert (root/'features'/(row['key']+'_targets.npz')).exists()
    subprocess.run([sys.executable,'-m','qwen_drive_world_model.visual_latent.codec'],check=True)
    jobs=[];handles=[]
    for gpu,mode in enumerate(('B','C')):
        h=(logs/f'{mode}_seed43.log').open('w');handles.append(h)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu))
        jobs.append(subprocess.Popen([sys.executable,'-m','qwen_drive_world_model.visual_latent.train','--mode',mode,'--steps','3000'],env=env,stdout=h,stderr=subprocess.STDOUT))
    atomic_json(root/'pipeline_status.json',dict(stage='training',pids=[j.pid for j in jobs],windows=manifest['counts']))
    codes=[j.wait() for j in jobs]
    for h in handles:h.close()
    if any(codes):
        atomic_json(root/'pipeline_status.json',dict(stage='failed',exit_codes=codes));raise RuntimeError(f'Training exit codes {codes}')
    subprocess.run([sys.executable,'-m','qwen_drive_world_model.visual_latent.report'],check=True)
    atomic_json(root/'pipeline_status.json',dict(stage='complete',runs=['B_seed43','C_seed43']))
    print('Both matched runs and report completed',flush=True)
if __name__=='__main__':main()
