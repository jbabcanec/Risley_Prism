"""Render a quantitative comparison of the paired inequalities."""
from pathlib import Path
import csv,gzip,json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from certify import points,ARCHIVE,HERE
from rank.independent import gen

def show():
    with (HERE/'Minimum.csv').open() as f:rows=list(csv.DictReader(f))
    raw=json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    ink,light,teal,warm='#152d41','#506374','#008776','#b14c21'
    fig=plt.figure(figsize=(12.2,7.4),facecolor='white')
    fig.text(.044,.92,'Two active wedges suffice on all twelve original masks',size=22,weight='bold',color=ink)
    fig.text(.045,.864,'Each scan stays within 5% of its outer radius. The smaller singular value helps rule out every one-wedge fit.',size=12,color=light)
    ax=fig.add_axes([.078,.20,.535,.577])
    l=min(float(r['depth_pct_lower'])/2 for r in rows)
    ax.axvline(5,linestyle=(0,(2,2)),color=ink,linewidth=1.15)
    ax.text(5,11.96,'5% limit',color=ink,ha='center',weight='bold',fontsize=10)
    ax.set_xlim(2.6,14)
    for k,r in enumerate(rows):
        y=11-k
        a=float(r['total_pct_upper'])
        b=float(r['depth_pct_lower'])/2
        if r['panel'] in ('D4','T4'):ax.axhspan(y-.4,y+.4,color='#eef5f7',zorder=-1)
        ax.plot([a,b],[y,y],lw=1.35,color='#bfd1d6')
        ax.scatter([a],[y],s=44,c=teal,marker='o',zorder=4)
        ax.scatter([b],[y],s=34,c=warm,marker='D',zorder=4)
        ax.text(a-.19,y,f'{np.ceil(a*100-1e-9)/100:.2f}',color=teal,ha='right',va='center',size=9,weight='bold')
        ax.text(b+.2,y,f'{np.floor(b*100)/100:.2f}',color=warm,ha='left',va='center',size=9,weight='bold')
    ax.set_ylim(-.65,11.65)
    ax.set_yticks(range(12),[r['panel'] for r in rows[::-1]])
    ax.set_xticks([3,5,7,9,11,13],['3%','5%','7%','9%','11%','13%'])
    ax.tick_params(length=0,pad=9,colors=light)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#edf0f2',lw=.9)
    for a in ax.spines.values():a.set_visible(False)
    ax.legend([Line2D([],[],lw=0,marker='o',color=teal),Line2D([],[],lw=0,marker='D',color=warm)],
              ['Two-wedge error ceiling','One-wedge error floor'],loc='upper left',
              bbox_to_anchor=(-.065,-.10),frameon=False,ncol=2,fontsize=10.5,labelcolor=ink)
    for tag,y in [('D4',.46),('T4',.15)]:
        a=fig.add_axes([.658,y,.284,.289])
        P=np.array(points(raw[tag]),float)
        cmd=json.loads(gzip.decompress((HERE/'controls'/(tag+'.json.gz')).read_bytes()))
        v,*_=gen(cmd,.5)
        if cmd['anchor']>=0:v+=P[cmd['anchor']]
        a.scatter(*P.T,s=1.35,c='#7d93ae',linewidths=0)
        a.plot(*v.T,lw=.45,color=teal)
        a.set_aspect('equal')
        a.axis('off')
        a.text(-.19,.84,tag,transform=a.transAxes,color=ink,weight='bold',size=11)
    fig.text(.803,.125,'Original points in blue-grey',ha='center',color=light,size=10)
    fig.text(.803,.098,'Sampled two-wedge path in green',ha='center',color=teal,size=10)
    fig.text(.045,.034,'Ideal Snell optics  /  Equal forward mean rates  /  Up to 20% speed variation  /  Continuous two-way error bounds',color=light,size=9.5)
    fig.savefig(HERE/'Minimum.png',dpi=155)

if __name__=='__main__':show()
