"""Fig.3 消融柱图。直接运行本文件，读取下方路径中的原数据并保存图片。
folds为DataFrame，列为arm、fold、RMSE、Pearson，每组5折。
误差线为样本SD；沿用原诊断性测试RMSE选模结果，不进行训练。
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import statistics
import json
from matplotlib.patches import Patch

# snapshot.json 是原始五折统计记录，不是额外的运行配置。
DATA_ROOT = Path('/public/home/yangxing/code/Aptamer_Affinity/review')
FOLDS_FILE = DATA_ROOT / 'ablation_results_20261119/snapshot.json'
OUTPUT_DIR = Path(__file__).resolve().parent / 'generated' / 'fig3'

FULL='#286994'
panels=[
    (['no_pt','full'],'A  项目预训练','A  Project-specific pre-training',
     ['不做项目预训练\nNo-PT','完整模型\nFull'],['No-PT','Full']),
    (['no_weight','full'],'B  ipTM加权','B  ipTM weighting',
     ['改为等权\nUniform-GR','完整模型\nFull'],['Uniform-GR\n(no relative weighting)','Full']),
    (['mse','full'],'C  预训练广义误差（GR）','C  Pre-training regression loss',
     ['GR改为MSE\nipTM-MSE','完整模型\nFull'],['ipTM-MSE\n(GR replaced by MSE)','Full']),
    (['e_only','delta_only','full'],'D  两个能量监督目标','D  Energy supervision targets',
     ['仅E监督\nE-only','仅ΔE监督\nΔE-only','完整双头\nFull'],['E-only\n(remove delta-E)','Delta-E-only\n(remove E)','Full\n(both targets)'])]
FULL="#286994";OTHER="#B9BDC2";EDGE="#535B64"
cnfont_name="DejaVu Sans"
def draw(metric,lang,stats,output_dir):
    cn=lang=='zh'
    limit=1.30 if metric=='RMSE' else 1.0
    with plt.rc_context({'font.family':cnfont_name if cn else 'DejaVu Sans','font.size':10}):
        fig,axes=plt.subplots(2,2,figsize=(10.4,7.7))
        fig.subplots_adjust(left=.085,right=.975,bottom=.23,top=.80,hspace=.80,wspace=.25)
        for ax,(arms,zh,en,zlabs,elabs) in zip(axes.flat,panels):
            x=list(range(len(arms)));mus=[stats[a][metric][0] for a in arms];sds=[stats[a][metric][1] for a in arms]
            ax.bar(x,mus,yerr=sds,width=.53,color=[FULL if a=='full' else OTHER for a in arms],
                   edgecolor=EDGE,linewidth=.65,capsize=4,error_kw={'elinewidth':1.25,'capthick':1.25,'ecolor':'#242424'},zorder=3)
            ax.set_ylim(0,limit);ax.set_xlim(-.55,len(arms)-.45)
            ax.set_xticks(x,zlabs if cn else elabs,fontsize=10)
            ax.set_ylabel(metric+('（越低越好）' if cn and metric=='RMSE' else '（越高越好）' if cn else ' (lower is better)' if metric=='RMSE' else ' (higher is better)'),fontsize=10)
            ax.set_title(zh if cn else en,loc='left',fontsize=12,pad=12,fontweight='bold')
            ax.spines[['top','right']].set_visible(False)
            ax.grid(axis='y',color='#E2E5E8',linewidth=.6,zorder=0);ax.set_axisbelow(True)
            number_y=max(mu+sd for mu,sd in zip(mus,sds))+.07*limit
            for xi,mu,sd in zip(x,mus,sds):
                ax.text(xi,number_y,f'{mu:.4f} ± {sd:.4f}',ha='center',va='bottom',fontsize=9.5,
                        color=FULL if arms[xi]=='full' else '#30353B',fontweight='bold' if arms[xi]=='full' else 'normal')
            diffs=[stats['full'][metric][0]-stats[a][metric][0] for a in arms[:-1]]
            if len(diffs)==1:
                label=('Full − 对照均值：' if cn else 'Full − control mean: ')+f'{diffs[0]:+.4f}'
            else:
                label=('Full − E-only：' if cn else 'Full − E-only: ')+f'{diffs[0]:+.4f}'+('；Full − ΔE-only：' if cn else '; Full − Delta-E-only: ')+f'{diffs[1]:+.4f}'
            ax.text(.5,-.37,label,transform=ax.transAxes,ha='center',va='top',fontsize=9.5)
        fig.suptitle(('回归消融：'+metric+'五折均值与标准差') if cn else ('Regression ablations: five-fold '+metric),y=.965,fontsize=17,fontweight='bold')
        subtitle='每个面板直接比较Full与对应消融组；蓝色为同一个Full结果' if cn else 'Each panel compares Full with the corresponding ablation; the same Full is shown in blue.'
        fig.text(.5,.918,subtitle,ha='center',fontsize=11,color='#414952')
        fig.legend(handles=[Patch(facecolor=OTHER,edgecolor=EDGE,label='消融对照' if cn else 'Ablation'),Patch(facecolor=FULL,edgecolor=EDGE,label='Full')],loc='lower center',bbox_to_anchor=(.5,.842),ncol=2,frameon=False,fontsize=11)
        note=('柱高=五折均值；误差线=样本SD（n=5，ddof=1），不是95%CI。\n每折按全程测试RMSE最低选模；结果属于诊断性评估。' if cn else 'Bar height: mean across 5 folds; error bars: sample SD (ddof=1), not 95% CI.\nDiagnostic evaluation: checkpoints selected by minimum test RMSE within each fold.')
        fig.text(.5,.025,note,ha='center',va='bottom',fontsize=9.3,color='#414952',linespacing=1.65)
        for ext in ['png','pdf','svg']:fig.savefig(output_dir/f'Fig3_ablation_{metric.lower()}.{ext}',dpi=300,facecolor='white')
        plt.close(fig)

def plot_ablation(folds, output_dir):
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    stats={}
    for arm,rows in folds.groupby('arm'):
        assert len(rows)==5 and rows.fold.nunique()==5,arm
        stats[arm]={metric:(statistics.mean(rows[metric]),statistics.stdev(rows[metric]))
                    for metric in ['RMSE','Pearson']}
    with plt.rc_context({'pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False}):
        for metric in ['RMSE','Pearson']:draw(metric,'en',stats,output_dir)


if __name__ == '__main__':
    records = json.loads(FOLDS_FILE.read_text(encoding='utf-8'))['records']
    folds = pd.DataFrame([
        {'arm': row['arm'], 'fold': row['fold'],
         'RMSE': row['metrics']['RMSE'], 'Pearson': row['metrics']['Pearson']}
        for row in records
    ])
    plot_ablation(folds, OUTPUT_DIR)
    print(f'Fig.3 已保存到：{OUTPUT_DIR}')
