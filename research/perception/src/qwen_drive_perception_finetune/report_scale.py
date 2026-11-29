"""Summarize the matched data-size/update-budget experiment (English figures)."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('outputs/perception_finetune'))
    args=p.parse_args(); root=args.root; out=root/'data_scale_64'
    specifications=[
        (16,64,1000,root/'run_lr1e-05_replay10_protected-five'),
        (64,256,1000,out/'steps1000'),
        (16,64,4000,root/'data_scale_16_steps4000'),
        (64,256,4000,out/'steps4000'),
    ]
    rows=[]
    for scenes,frames,steps,path in specifications:
        m=json.loads((path/'metrics.json').read_text())
        rows.append(dict(scenes=scenes,frames=frames,budget=steps,selected_step=m['selected_step'],
            train_f1=m['adapted']['5_train']['f1_2m'],
            dev_f1=m['adapted']['5_development']['f1_2m'],
            holdout_f1=m['adapted']['5_holdout']['f1_2m'],checkpoint=str(path/'best.pt')))
    selected=max(rows,key=lambda r:(r['dev_f1'],-r['budget']))
    summary=dict(variants=rows,selected_by_development=selected,
        metric='Cached class-matched center F1@2m, score >= .3; not official mAP/RFS',
        matched='Initialization, architecture, loss, LR, seed43, replay and development/holdout scenes fixed',
        caveat='One seed, four development and eight held-out scenes; repeated research holdout, not final blind test')
    live_path=out/'live_metrics.json'
    if live_path.exists(): summary['selected_live']=json.loads(live_path.read_text())
    (out/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axes=plt.subplots(1,2,figsize=(13,4.5),layout='constrained')
    for scenes,path,color in [(16,root/'data_scale_16_steps4000','#4477aa'),(64,out/'steps4000','#ee7733')]:
        curve=json.loads((path/'log.json').read_text())
        axes[0].plot([r['step'] for r in curve],[r['dev']['f1_2m'] for r in curve],label=f'{scenes} training scenes',color=color)
    axes[0].set(xlabel='Optimizer updates',ylabel='Development F1@2m',title='Fixed architecture and loss (seed 43)')
    axes[0].grid(alpha=.2); axes[0].legend()
    x=np.arange(4); w=.35
    axes[1].bar(x-w/2,[r['dev_f1'] for r in rows],w,label='Development',color='#66aacc')
    bars=axes[1].bar(x+w/2,[r['holdout_f1'] for r in rows],w,label='Holdout',color='#ee9977')
    axes[1].bar_label(bars,fmt='%.3f',fontsize=9,padding=2)
    axes[1].set(xticks=x,xticklabels=[f"{r['scenes']} scenes\n{r['budget']} updates" for r in rows],
                ylabel='Cached F1@2m',title='Development-selected checkpoints',ylim=(0,.4))
    axes[1].legend(); axes[1].grid(axis='y',alpha=.2)
    fig.suptitle('Five-camera detection adaptation | Diagnostic F1, not official mAP or RFS')
    fig.savefig(out/'data_scale_comparison.png',dpi=180)
    fig.savefig(out/'data_scale_comparison.pdf'); plt.close(fig)
    text='''\n## 数据量与训练步数对照 / Data size and update-budget comparison\n\n保持初始化、模型、Loss、学习率、seed 43、八相机回放，以及开发/保留场景不变。扩大数据时完整保留旧训练场景，只加入 48 个新训练场景；不移动原开发场景。新增数据共 6221 个可见标注框（训练范围筛选前）。\nInitialization, model, loss, learning rate, seed 43, eight-camera replay, and development/holdout scenes are fixed. Add 48 new training scenes without moving development scenes into training. The expanded training set has 6221 visible annotated boxes before detection-range filtering.\n\n| Training scenes / 训练场景 | Frames / 帧 | Update budget / 步数预算 | Selected update / 选中步数 | Cached development F1 | Cached holdout F1 |\n| ---: | ---: | ---: | ---: | ---: | ---: |\n'''
    for r in rows:
        text+=f"| {r['scenes']} | {r['frames']} | {r['budget']} | {r['selected_step']} | {r['dev_f1']:.4f} | {r['holdout_f1']:.4f} |\n"
    text+='''\n增加数据但只训练 1000 步没有明确开发集改善。原小数据增加训练步数也能明显提高指标，因此不能把此前低分都归因于数据少。4000 步预算下扩大数据的开发集改善较小，保留集也有提高；当前只支持“训练预算不足是明显因素，更多场景可能进一步帮助泛化”，不支持“数据量是唯一瓶颈”。这些是单种子、小规模验证结论，尚不能宣称统计显著。\nMore data at 1000 updates does not clearly improve development performance. Longer training also helps the small dataset, so insufficient data alone cannot explain the earlier result. At 4000 updates, the larger dataset has a small development gain and a higher held-out score. The evidence supports insufficient training budget as a clear contributor and possible generalization benefit from more scenes, not data quantity as the sole bottleneck. These one-seed, small-evaluation-set findings do not establish statistical significance.\n\n开发集选出的当前候选 / Development-selected candidate: `'''+selected['checkpoint']+'''`.\n\n'''
    if 'selected_live' in summary:
        text+='真实完整 QD 前向 / Live integrated QD:\n\n| Split / 划分 | Original F1@2m | Adapted F1@2m |\n| --- | ---: | ---: |\n'
        for split in ('development','holdout'):
            s=summary['selected_live'][split]
            text+=f"| {split} | {s['baseline']['f1_2m']:.4f} | {s['adapted']['f1_2m']:.4f} |\n"
    text+='''\n八相机仍使用原分支；本轮改善仅针对五相机检测，不代表八相机 E2E/RFS 已提高。保留集已经多轮使用，需要另设最终测试集。\nEight-camera inference still uses the original branches. Gains concern five-camera detection, not established eight-camera E2E/RFS improvement. Reserve a fresh final test set because this research holdout has been reused.\n\n结果 / Results: `outputs/perception_finetune/data_scale_64/comparison.json`\n\n英文曲线 / English plot: `outputs/perception_finetune/data_scale_64/data_scale_comparison.png` (also PDF)\n\n复现新增场景 / Prepare the expanded split:\n\n```bash\nresearch/perception/run.sh data --output outputs/perception_finetune/data_scale_64 --reference-manifest outputs/perception_finetune/manifest.json --train-scenes 64\n# Export with the same two-worker commands, adding --output for the new root.\n# 按之前的双进程方式导出，指定新的 --output 路径。\nresearch/perception/run.sh train --output outputs/perception_finetune/data_scale_64 --steps 1000 --run-name steps1000\nresearch/perception/run.sh train --output outputs/perception_finetune/data_scale_64 --steps 4000 --run-name steps4000\nresearch/perception/run.sh train --output outputs/perception_finetune --steps 4000 --run-name data_scale_16_steps4000\nresearch/perception/run.sh report_scale\n```\n'''
    doc=Path('research/perception/README.md')
    existing=doc.read_text().split('<!-- data-scale-results -->')[0].rstrip()
    doc.write_text(existing+'\n\n<!-- data-scale-results -->\n'+text)
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
