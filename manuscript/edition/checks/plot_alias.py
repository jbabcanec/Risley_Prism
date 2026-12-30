"""Regenerate the rate-alias illustration from the specified physical settings.
Run with python -B plot_alias.py OUTPUT.png. Requires NumPy and Matplotlib.
"""
import sys
import numpy as np
from pathlib import Path
def dot(u, v):
    return np.sum(u * v, axis=-1, keepdims=True)


def unit(v):
    return v / np.sqrt(dot(v, v))


def normal_momentum(tangential, n):
    return np.sqrt(n**2 - dot(tangential, tangential))


def trace(x, times):
    """Columns use signed slopes, initial phases in turns and launch slopes."""
    x = np.atleast_2d(x)[:, None, :]
    t = np.asarray(times).reshape(1, -1, 1)
    tilt = x[..., 14:16]
    p = x[..., 16:18] + 6 * tilt
    ray = unit(np.concatenate((tilt, np.ones_like(tilt[..., :1])), axis=-1))
    for j in range(3):
        angle = 2 * np.pi * (x[..., j:j+1] * t + x[..., j+6:j+7])
        slope = x[..., j+3:j+4] * np.concatenate((np.cos(angle), np.sin(angle)), axis=-1)
        n = x[..., 9+j:10+j]
        q = ray[..., :2]
        glass = np.concatenate((q, normal_momentum(q, n)), axis=-1) / n
        h = unit(np.concatenate((-slope, np.ones_like(angle)), axis=-1))
        distance = (3 + dot(p, slope)) / (glass[..., 2:3] - dot(slope, glass[..., :2]))
        tangential = n * (glass - dot(glass, h) * h)
        ray = tangential + normal_momentum(tangential, 1) * h
        next_plane = 3 + (x[..., 13:14] if j != 2 else x[..., 12:13])
        air = (next_plane - distance * glass[..., 2:3]) / ray[..., 2:3]
        if not (np.all(air.real > 0) and np.all(distance.real > 0)
                and np.all(ray[..., 2:3].real > 0) and np.all(dot(glass, h).real > 0)):
            raise ArithmeticError('unphysical ray')
        p = p + distance * glass[..., :2] + air * ray[..., :2]
    return p


def slopes(x):
    x = x.copy()
    x[..., 3:6] = np.tan(np.pi / 180 * x[..., 3:6])
    x[..., 6:9] /= 360
    x[..., 14:16] = np.tan(np.pi / 180 * x[..., 14:16])
    return x



def spots(r, ms):
    settings=np.array([r,-1.9,.7, 12,9,10, 10,-13,6, 1.475,1.525,1.5,125,8,1,-1.5,2,-3])
    return trace(slopes(settings),np.asarray(ms)/1000)[0]
samples=np.arange(0,151,50)
np.testing.assert_allclose(spots(2,samples),spots(102,samples),atol=2e-11,rtol=0)
low, high = [spots(r,[52.5])[0,0] for r in (2,102)]
print('52.5 ms, horizontal coordinates and absolute separation (mm)',low,high,abs(low-high))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
navy='#173854'
teal='#007667'
red='#c23d0b'
grid='#cfdae0'
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':11.5,'text.color':navy,'axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy,'axes.edgecolor':'#7895a8','axes.linewidth':.7,'xtick.major.size':3.2,'ytick.major.size':3.2,'mathtext.fontset':'stix'})
fig=plt.figure(figsize=(7.62,4.704))
a=fig.add_axes([.091,.562,.876,.323])
b=fig.add_axes([.091,.099,.876,.318])
for ax,lim,yt,xt in [(a,(0,150),[0,10,20,30,40],np.arange(0,151,25)),(b,(47.5,57.5),[10,20,30,40],np.arange(47.5,58,2.5))]:
    ax.set_xlim(lim)
    ax.set_xticks(xt)
    ax.set_yticks(yt)
    ax.set_ylim((-8,46) if ax is a else (3,44))
    ax.grid(axis='y',lw=.6,c=grid,zorder=0)
    ax.spines[['right','top']].set_visible(False)
    ax.set_ylabel(r'Screen $x$  (mm)')
    t=np.linspace(*lim,6001 if ax is a else 1201)
    for r,c,lw in [(102,red,1.25),(2,teal,2.05)]:
        ax.plot(t,spots(r,t)[:,0],lw=lw,c=c,zorder=3,label=str(r)+' Hz')
    ticks=samples if ax is a else [50]
    for t0 in ticks:ax.axvline(t0,lw=.8,ls='--',c='#a6bac4',zorder=0)
    ax.scatter(ticks,spots(2,ticks)[:,0],s=52,edgecolors='white',linewidths=1.05,c=navy,zorder=5,label='Shared samples',clip_on=False)
a.axvspan(47.5,57.5,color='#e3ecf1',zorder=-1)
a.set_xlim(-1,151)
h,l=a.get_legend_handles_labels()
a.legend([h[1],h[0],h[2]],['2 Hz','102 Hz','Shared samples'],loc='lower right',bbox_to_anchor=(1.018,1.012),fontsize=11,frameon=False,ncol=3,columnspacing=1,handlelength=1.7,handletextpad=.4,borderaxespad=0)
for y,k,title in [(.938,'A','Uniform sampling at 20 Hz'),(.465,'B','Additional reading at 52.5 ms')]:
    fig.text(.014,y,k,color=teal,weight='bold',va='center',fontsize=13)
    fig.text(.060,y,title,weight='bold',va='center',fontsize=12.5)
b.set_xlabel('Time (ms)',labelpad=2)
b.scatter([52.5]*2,[low,high],s=52,edgecolors='white',marker='s',linewidths=1.1,c=[teal,red],zorder=6)
b.annotate('',xy=(52.5,low-1),xytext=(52.5,high+1),arrowprops={'arrowstyle':'<->','color':navy,'lw':1.15})
b.text(52.7,(low+high)/2,f'{abs(low-high):.3f} mm',weight='bold',va='center')
b.text(52.5,low+2.3,f'{low:.3f}',ha='center',va='bottom',color=teal)
b.text(52.23,high-1.6,f'{high:.3f}',ha='right',va='top',color=red)
fig.savefig(Path(sys.argv[1]),dpi=250,facecolor='white')
