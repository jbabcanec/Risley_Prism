"""Geometric diagnostics only; volume is not a recovery guarantee."""
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
import argparse,json
from verify_cover import box,load_prefix

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--log',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();state=json.loads(a.checkpoint.read_text())
    def unpack(b):return tuple((F(float.fromhex(lo)),F(float.fromhex(hi))) for lo,hi in b)
    prior=unpack(state['native_prior_hex']);widths=[hi-lo for lo,hi in prior]
    volume=F(0);minimum=[None]*18;maximum=[None]*18
    for leaf in state['frontier']:
        b=unpack(leaf['box_hex']);v=F(1)
        for j,((lo,hi),w) in enumerate(zip(b,widths)):
            v*= (hi-lo)/w
            minimum[j]=lo if minimum[j] is None else min(minimum[j],lo)
            maximum[j]=hi if maximum[j] is None else max(maximum[j],hi)
        volume+=v
    assert F(0)<=volume<=1
    events,_=load_prefix(a.log);depth={1:0};splits=Counter();leaves=Counter()
    for e in events:
        d=depth[e['id']]
        if e['action']=='split':
            splits[e['dimension']]+=1
            for child in e['children']:depth[child]=d+1
        else:leaves[(e['action'],d)]+=1
    out=dict(status='diagnostic_only',frontier_volume_fraction=float(volume),
        fraction_removed_from_frontier=float(1-volume),
        volume_interpretation='Geometric native-box volume, not probability or confidence; depends on separately replayed contractor validity',
        pending_hull=[[float(lo),float(hi)] for lo,hi in zip(minimum,maximum)],
        split_counts_by_native_coordinate=dict(sorted(splits.items())),
        maximum_tree_depth=max(depth.values()),
        terminal_counts=[dict(action=act,depth=d,count=n) for (act,d),n in sorted(leaves.items())],
        global_recovery_proved=False)
    a.output.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k not in ('terminal_counts','pending_hull')},indent=2))
