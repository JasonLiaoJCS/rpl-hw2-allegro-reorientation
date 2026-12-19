"""Rebuild the continuation figure from shipped scalar CSV, without training logs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

TAGS=('Train/mean_episode_length','Metrics/goal/goals_reached','Policy/mean_std')
LABELS=('Training episode length (control steps)',
        'Training goal counter (logged aggregate)','Gaussian action std (training)')
RUNS=(('Cube','p1c_cube_long_cpuft','#246b9e','-'),
      ('Cylinder','p1c_cyl_v2_cpuft','#b07a25','--'))

def plot(csv_path: Path, output_prefix: Path):
    with csv_path.open(encoding='utf-8',newline='') as stream:
        rows=list(csv.DictReader(stream))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
        'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(3,1,figsize=(9.5,9.2),sharex=True,layout='constrained')
    for ax,tag,label in zip(axes,TAGS,LABELS):
        for title,run,color,style in RUNS:
            selected=[r for r in rows if r['run']==run and r['tag']==tag]
            assert selected,(run,tag)
            steps=[int(r['iteration']) for r in selected]
            assert len(steps)==len(set(steps)) and min(steps)>=1499 and max(steps)<=2698
            y=np.full(1200,np.nan)
            for row in selected:
                index=int(row['iteration'])-1499
                assert int(row['new_interactions'])==(index+1)*6144
                y[index]=float(row['value'])
            x=np.arange(1,1201)*6144/1e6
            ax.plot(x,y,color=color,alpha=.18,lw=.7)
            count=np.convolve(np.isfinite(y).astype(float),np.ones(50),mode='valid')
            total=np.convolve(np.nan_to_num(y),np.ones(50),mode='valid')
            mean=np.divide(total,count,out=np.full_like(total,np.nan),where=count>=5)
            ax.plot(x[49:],mean,color=color,linestyle=style,lw=1.9,label=title)
        ax.set_ylabel(label); ax.grid(axis='y',alpha=.22); ax.set_ylim(bottom=0)
    axes[0].legend(loc='upper left',frameon=False,ncol=2)
    axes[0].set_title('Official-physics continuation: training diagnostics',loc='left',fontweight='bold',pad=22)
    axes[0].text(0,1.025,'Raw faint; mean of available records in trailing 50 iterations (>=5). Missing is not zero.',
        transform=axes[0].transAxes,fontsize=9)
    axes[-1].set_xlabel('New continuation interactions (millions; 256 environments x 24 steps per iteration)')
    axes[-1].set_xlim(0,7.3728)
    axes[-1].set_xticks([0,1,2,3,4,5,6,7.3728],labels=['0','1','2','3','4','5','6','7.373'])
    output_prefix.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output_prefix.with_suffix('.png'),dpi=180)
    fig.savefig(output_prefix.with_suffix('.pdf'))
    plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path); parser.add_argument('output_prefix',type=Path)
    args=parser.parse_args(); plot(args.csv,args.output_prefix)
    print(str(args.output_prefix.with_suffix('.png')))
