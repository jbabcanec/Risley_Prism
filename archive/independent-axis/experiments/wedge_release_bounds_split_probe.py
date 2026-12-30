"""Bounded whole-box split sensitivity; never evaluates an optical record."""
import json
from pathlib import Path
import time
from wedge_release_bounds_kernel_compare import ROOT, decode, enclose, monotone_wedge_gain_box

def main():
    prior=decode(json.loads((ROOT/'experiments/results/constructive_turbo_2026_09_22/wedge_release_bounds_glass_cover3.json').read_text()))
    names=('n1','n2','n3','distance','gap','beam')
    for pending_index in (0,5):
        box,path=prior['pending'][pending_index]
        for axis in range(6):
            lo,hi=box[axis]
            mid=(lo+hi)/2
            values=[]
            began=time.monotonic()
            for pair in ((lo,mid),(mid,hi)):
                child=list(box)
                child[axis]=pair
                try:
                    row=enclose(monotone_wedge_gain_box,tuple(child),4)
                    values.append(float(row['certificate']['contraction_upper']))
                except (ValueError,ZeroDivisionError):
                    values.append(None)
            print(json.dumps(dict(pending=pending_index,depth=len(path),axis=names[axis],children_q=values,worst=max(values) if None not in values else None,seconds=round(time.monotonic()-began,3))),flush=True)

if __name__=='__main__':
    main()
