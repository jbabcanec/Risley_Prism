"""Render the saved synthetic input and reconstructed scan for inspection."""
from pathlib import Path
import json
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'global_exclusion'))
from structural_rivals import forward

data=json.loads((HERE/'scan_input.json').read_text())
result=json.loads((HERE/'solver_result.json').read_text())
obs=np.array([[float(row['x']),float(row['y'])] for row in data['samples']])
prediction=forward(np.array(result['recovered_theta']))[0].reshape(200,2)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(11.4,4.9),gridspec_kw={'width_ratios':[1.02,1]})
fig.patch.set_facecolor('#fafaf8')
for ax in axes:ax.set_facecolor('#fafaf8')
ax=axes[0]
ax.plot(obs[:,0],obs[:,1],color='#809ba4',alpha=.5,linewidth=.65)
ax.scatter(obs[:,0],obs[:,1],s=19,facecolors='none',edgecolors='#156b8b',linewidths=.8,label='Input scan')
ax.scatter(prediction[:,0],prediction[:,1],s=4,color='#d35935',label='Recovered system')
ax.set_aspect('equal',adjustable='box')
ax.set(xlabel='Screen x (model units)',ylabel='Screen y (model units)',title='The recovered scan overlays the input')
ax.legend(loc='upper right',fontsize=9,frameon=False)
ax=axes[1]
residual=(prediction-obs)*1e6
t=np.arange(200)/20
ax.axhspan(-.5,.5,color='#dceadf',alpha=.7,label='Allowed error')
ax.axhline(.5,color='#397853',linestyle='--',linewidth=1)
ax.axhline(-.5,color='#397853',linestyle='--',linewidth=1)
ax.plot(t,residual[:,0],color='#156b8b',linewidth=.8,label='x residual')
ax.plot(t,residual[:,1],color='#d35935',linewidth=.8,alpha=.8,label='y residual')
ax.set(xlabel='Time (seconds)',ylabel='Predicted − supplied position (millionths of a model unit)',
       title='Every coordinate fits its rounding allowance',ylim=(-.65,.65))
ax.legend(loc='upper right',ncol=3,fontsize=8,frameon=False)
ax.grid(axis='y',alpha=.16)
fig.suptitle('Synthetic round trip: 200 positions → 18 parameters',x=.06,ha='left',fontsize=16,fontweight='bold')
fig.text(.06,.89,'Six decimal places in the scan. Recovery uses the supplied local box.',fontsize=10,color='#4d5660')
fig.subplots_adjust(left=.07,right=.98,bottom=.17,top=.79,wspace=.31)
fig.savefig(HERE/'scan_roundtrip.png',dpi=180,facecolor=fig.get_facecolor())
print(HERE/'scan_roundtrip.png')
