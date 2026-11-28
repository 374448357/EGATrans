"""Three-panel figure using verified repeat-level energy and MD time series."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text
import approved_a

ROOT = Path(__file__).resolve().parent
FONT, WIDTH, HEIGHT = 9, 178, 258
REPS = ['#287D8E', '#C47B46', '#89709D']
BAR = '#4F9098'


class Canvas:
    def __init__(self, viewport=None, a4=False):
        self.pw, self.ph = (210,297) if a4 else (WIDTH,HEIGHT)
        self.ox, self.oy = ((210-WIDTH)/2,(297-HEIGHT)/2) if a4 else (0,0)
        if viewport:
            x,y,self.pw,self.ph = viewport
            self.ox,self.oy = -x,-y
        self.fig = plt.figure(figsize=(self.pw/25.4,self.ph/25.4))
    def axes(self,x,y,w,h,**kw):
        return self.fig.add_axes([(x+self.ox)/self.pw,1-(y+h+self.oy)/self.ph,w/self.pw,h/self.ph],**kw)
    def text(self,x,y,text,**kw):
        kw.setdefault('va','top')
        return self.fig.text((x+self.ox)/self.pw,1-(y+self.oy)/self.ph,text,fontsize=FONT,**kw)
    def title(self,x,y,letter,title):
        self.text(x,y,letter,weight='bold')
        self.text(x+5,y,title,weight='bold')


def panel_b(c,d):
    c.title(2,94,'B','RMSD during 100 ns production MD')
    c.fig.legend([Line2D([],[],color=colour,lw=.9) for colour in REPS],
                 ['Repeat 1','Repeat 2','Repeat 3'],ncol=3,frameon=False,
                 loc='upper right',bbox_to_anchor=((175+c.ox)/c.pw,1-(93+c.oy)/c.ph),
                 borderaxespad=0,fontsize=9,columnspacing=1.1,handlelength=1.5)
    for apt in range(1,6):
        x=20+(apt-1)*31
        c.text(x+13.5,102,f'Apt {apt}',ha='center',weight='bold')
        for metric,y,ylim,ticks in [('protein_backbone_rmsd',109,(0,3.6),[0,1,2,3]),
                                    ('rna_rmsd_protein_fit',145,(0,24),[0,10,20])]:
            ax=c.axes(x,y,27,25,gid=f'B_{metric}_apt{apt}')
            for rep in range(1,4):
                sub=d[(d.aptamer==apt)&(d.replicate==rep)&(d.metric==metric)].sort_values('time_ns')
                assert len(sub)==1001
                ax.plot(sub.time_ns,sub.rmsd_A,color=REPS[rep-1],lw=.45,alpha=.88,rasterized=False)
            ax.set(xlim=(0,100),ylim=ylim,xticks=[0,50,100],yticks=ticks)
            ax.tick_params(length=2,pad=2)
            if apt>1: ax.set_yticklabels([])
            if metric=='protein_backbone_rmsd': ax.set_xticklabels([])
            else:
                ax.get_xticklabels()[0].set_ha('left')
                ax.get_xticklabels()[-1].set_ha('right')
            ax.set_axisbelow(True)
            ax.grid(axis='y',lw=.4,color='#E7EBEC')
    c.text(4,121.5,'Protein backbone\nRMSD (\u00c5)',rotation=90,ha='center',va='center',linespacing=1.05)
    c.text(4,157.5,'RNA (protein fit)\nRMSD (\u00c5)',rotation=90,ha='center',va='center',linespacing=1.05)
    c.text(97,178,'Time (ns)',ha='center')


def panel_c(c,e):
    c.title(2,189,'C','MM/PBSA energy across three repeats')
    c.text(174,189,'Mean \u00b1 SD; n = 3',ha='right')
    ax=c.axes(20,200,151,43,gid='C_repeat_mean_SD')
    means,sd=e['mean'].to_numpy(),e['std'].to_numpy()
    ax.barh(range(5),means,height=.56,color=BAR,zorder=2)
    for i,(mean,s) in enumerate(zip(means,sd)):
        ax.add_patch(Rectangle((mean-s,i-.19),2*s,.38,facecolor='#84B5BC',alpha=.34,edgecolor='none',zorder=3))
        ax.errorbar(mean,i,xerr=s,fmt='none',color='#263B42',elinewidth=.9,capsize=2.4,capthick=.9,zorder=4)
        ax.text(mean+s+3,i,f'{mean:.2f} \u00b1 {s:.2f}',fontsize=9,va='center',ha='left',zorder=5)
    ax.axvline(0,lw=.65,color='#7C898E',zorder=1)
    ax.set(ylim=(4.6,-.6),xlim=(-110,42),yticks=range(5),
           yticklabels=[f'Apt {i}' for i in range(1,6)],xticks=[-100,-75,-50,-25,0,25])
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y',length=0,pad=5)
    ax.tick_params(axis='x',length=2,pad=3)
    c.text(95.5,251,'MM/PBSA energy (kcal/mol)',ha='center')


def save(c,name):
    c.fig.canvas.draw()
    outside=[]
    for t in c.fig.findobj(Text):
        if t.get_visible() and t.get_text().strip():
            assert abs(t.get_fontsize()-9)<1e-8
            box=t.get_window_extent(c.fig.canvas.get_renderer())
            if box.x0 < -1 or box.y0 < -1 or box.x1>c.fig.bbox.width+1 or box.y1>c.fig.bbox.height+1:
                outside.append(t.get_text())
    assert not outside,outside
    for ext in ['pdf','svg','png','tiff']:
        kw={'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {}
        c.fig.savefig(ROOT/'output'/f'{name}.{ext}',dpi=200 if ext=='png' else 600,**kw)
    plt.close(c.fig)
    return {'size_mm':[c.pw,c.ph],'font_pt':9,'all_text_inside':True}


def main():
    plt.rcParams.update({'font.family':'Arial','font.size':9,'axes.labelsize':9,'axes.titlesize':9,
                         'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.linewidth':.65,'svg.fonttype':'none','pdf.fonttype':42,
                         'figure.facecolor':'white'})
    d=pd.read_csv(ROOT/'analysis/rmsd_all_frames.csv')
    e=pd.read_csv(ROOT/'analysis/energy_summary.csv').sort_values('aptamer')
    audit={}
    for a4,name in [(False,'Fig4_ABC_178mm_9pt'),(True,'Fig4_ABC_A4_9pt')]:
        c=Canvas(a4=a4)
        approved_a.panel_a(c)
        panel_b(c,d)
        panel_c(c,e)
        audit[name]=save(c,name)
    for letter,view in [('A',(0,0,178,91)),('B',(0,91,178,93)),('C',(0,186,178,72))]:
        c=Canvas(viewport=view)
        if letter=='A': approved_a.panel_a(c)
        if letter=='B': panel_b(c,d)
        if letter=='C': panel_c(c,e)
        audit['Fig4'+letter]=save(c,'Fig4'+letter)
    (ROOT/'qa/layout.json').write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit,indent=2))


if __name__=='__main__': main()
