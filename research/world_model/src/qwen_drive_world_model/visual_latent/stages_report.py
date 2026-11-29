"""Stage-gate report and English actual-image reconstruction figures; no WM use."""
import json,os,shutil,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from .stages import SOURCE,OUT,stage_gate
from .stages_native import frame_rows,FeatureCodec,GeometryProbe
from ..bev_object_adapter.proposals import PretrainedQueries
from ..object_metrics import atomic_json

@torch.inference_mode()
def main():
    torch.set_num_threads(4);device='cuda:0';dest=Path('research/world_model/results/staged_latent');dest.mkdir(parents=True,exist_ok=True)
    read=lambda p:json.loads((OUT/p).read_text())
    summary=dict(stage1=dict(passed=True,restored=read('stage1_restored/metrics.json'),B_current_only=read('stage1/metrics.json'),B_native_memory=read('stage1_native_memory/metrics.json')),
        stage2=dict(passed=False,geometry_passed=True,geometry=read('stage2_geometry/holdout_verification.json'),aligned_teacher=read('stage2_temporal_audit.json'),
            native_slot=read('stage2_slot_identity_audit.json'),association={name:read(name+'/gate.json') for name in ('stage2_association','stage2_association_identity','stage2_association_joint')}),
        stage3=dict(started=False,reason='Stage2 temporal identity gate failed; no WM overfit, delta or persistence/CV experiment started'),stage4=dict(started=False),
        wm_training_updates=0,decision='Keep native200 extraction and frozen geometry probe as accepted components; no future-WM checkpoint promotion. Restore existing A as research forecast baseline only.')
    atomic_json(OUT/'final_status.json',summary);atomic_json(dest/'final_status.json',summary)
    for folder in ('stage1','stage1_native_memory','stage1_restored','stage2_geometry','stage2_association','stage2_association_identity','stage2_association_joint'):
        for f in ('protocol.json','gate.json','geometry_gate.json','metrics.json','holdout_verification.json'):
            path=OUT/folder/f
            if path.exists():shutil.copy2(path,dest/(folder+'_'+f))
    for f in ('native_feature_codec.json','stage2_attention_error_split.json','stage2_slot_identity_audit.json','stage2_temporal_audit.json','stage2_motion_audit.json'):shutil.copy2(OUT/f,dest/f)
    saved=torch.load(OUT/'stage2_geometry/accepted.pt',map_location=device,weights_only=True);codec=FeatureCodec(saved['codec']).to(device);probe=GeometryProbe().to(device).eval();probe.load_state_dict(saved['probe'])
    entries=[e for e in json.loads((SOURCE/'manifest.json').read_text())['entries'] if e['split']=='development'];keys={e['history'][3]['key'] for e in entries};rows={r['window']:r for r in frame_rows(keys,with_calibration=False)}
    native=PretrainedQueries().to(device).eval();pred=[]
    for e in entries:
        record=e['history'][3];key=record['key'];row=rows[key]
        with np.load(OUT/'native_memory'/(key+'.npz')) as z:
            q=torch.as_tensor(z['token'].copy(),device=device).float();ref=torch.as_tensor(z['reference'].copy(),device=device).float()
        token=torch.cat((codec.encode(q)[:,:126],ref[:,:2]*2-1),-1)[None]
        boxes,cls,_=probe(token);score,cat=cls[0].softmax(-1)[:,:3].max(-1);keep=score>=saved['threshold']
        feature=torch.as_tensor(np.load(SOURCE/'features'/(key+'.npy')),device=device)[None];_,base,logits,_=native(feature);bs,bc=logits[0].softmax(-1)[:,:3].max(-1);bk=bs>=.3
        pred.append((e,row,base[0,bk].float().cpu().numpy(),bc[bk].cpu().numpy(),boxes[0,keep].cpu().numpy(),cat[keep].cpu().numpy()))
    # Warm current-frame benchmark only. Native decoder plus native auxiliary readout is included.
    for _ in range(10):native(feature);probe(token)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();times=[]
    for _ in range(30):
        start=time.perf_counter();native(feature);probe(token);torch.cuda.synchronize();times.append((time.perf_counter()-start)*1000)
    timing=dict(current_native_plus_probe_ms=float(np.median(times)),peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        scope='Warm current-frame native200 decoder with its auxiliary native readout plus cached128-token probe; image/BEV encoder and disk I/O excluded. Not WM latency. Projection is cached in this measurement.')
    atomic_json(dest/'current_timing.json',timing)
    os.environ.setdefault('MPLCONFIGDIR',str(Path('outputs/world_model/runtime/mpl').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon,Patch
    colors=['#e69f00','#cc79a7','#009e73'];fig,axes=plt.subplots(4,4,figsize=(14,15),layout='constrained')
    def draw(ax,boxes,classes):
        for box,k in zip(boxes,classes):
            x,y,dx,dy,yaw=box;c,s=np.cos(yaw),np.sin(yaw);p=np.array([[dx,dy],[dx,-dy],[-dx,-dy],[-dx,dy]])/2
            p=p@np.array([[c,s],[-s,c]])+[x,y];ax.add_patch(Polygon(p[:,[1,0]],color=colors[int(k)],alpha=.65))
        ax.set(xlim=(15,-15),ylim=(-30,30));ax.set_aspect('equal');ax.grid(alpha=.12);ax.scatter(0,0,c='black',marker='^',s=15);ax.tick_params(labelsize=7)
    for j,(e,row,b,bc,p,pc) in enumerate(pred):
        axes[0,j].imshow(Image.open(Path(e['history'][3]['path'])/'images/FRONT.jpg'));axes[0,j].axis('off');axes[0,j].set_title(f'Scene {j+1} | FRONT shown (5 cameras used)',fontsize=9)
        draw(axes[1,j],row['current'].numpy(),row['category'].numpy());axes[1,j].set_title('Current true GT')
        draw(axes[2,j],b,bc);axes[2,j].set_title('Restored native200 detection')
        draw(axes[3,j],p,pc);axes[3,j].set_title('128D visual token\nGeometry Head reconstruction',fontsize=10);axes[3,j].set_xlabel('Left y (m)')
        for k in (1,2,3):axes[k,j].set_ylabel('Forward x (m)' if j==0 else '')
    fig.suptitle('Stage1/2: current-image geometry reconstruction, NOT future prediction',fontsize=14)
    fig.legend(handles=[Patch(color=c,label=n) for c,n in zip(colors,['Vehicle','Pedestrian','Cyclist'])],loc='outside lower center',ncol=3)
    figures=OUT/'figures';figures.mkdir(exist_ok=True);fig.savefig(figures/'current_geometry.png',dpi=140);plt.close(fig)
    slot=summary['stage2']['native_slot'];fig,ax=plt.subplots(figsize=(9,4),layout='constrained');names=['Same-slot actual ID','Learned attention','ID-supervised attention','Joint head + attention'];values=[slot['actual_same_slot_identity_within2m']]+[summary['stage2']['association'][n]['identity'] for n in ('stage2_association','stage2_association_identity','stage2_association_joint')]
    ax.bar(names,values,color=['#999999','#56b4e9','#0072b2','#009e73']);ax.axhline(.8,color='red',ls='--',label='Predeclared stage2 gate');ax.set(ylim=(0,1),ylabel='Correct object ID and center error <2m',title='Temporal identity gate: none passed (116 object-time pairs)');ax.tick_params(axis='x',labelsize=8);ax.legend();fig.savefig(figures/'identity_gate.png',dpi=160);plt.close(fig)
    try:stage_gate(2)
    except RuntimeError:pass
    else:raise RuntimeError('Stage2 unexpectedly enabled future training')
    print('Report complete; Stage3/4 remain forbidden',flush=True)
if __name__=='__main__':main()
