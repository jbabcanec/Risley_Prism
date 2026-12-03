"""Recorded late-ray-weighted continuation of the frozen second-face cover.

Only the search order changes. All saved parent/split/leaf rows remain
subject to the original exact partition and arithmetic replay.
"""
from fractions import Fraction as F
from pathlib import Path
from math import prod
import hashlib,time
import second_face_x_monotonicity as original
from native_direction_caps import ROOT,digest,plain

WEIGHTS=(F(1),F(3),F(3),F(1,2),F(1))


def foundations(record,bits):
    base=original.foundations(record,bits)
    base['format']='actual_X_second_face_air_cover_weighted_v2'
    base['source_hashes'][str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    base['continuation_split_weights']=WEIGHTS
    base.pop('proof_binding');base['proof_binding']=digest(base)
    return base


def build(record,*,bits=80,max_nodes=65535,seconds=55,resume=None):
    base=foundations(record,bits);domain=base['air_chart_domain']
    if resume is None:rows=[];stack=[('',domain)]
    else:
        allowed=(original.foundations(record,bits),base)
        if not any(all(digest(resume.get(k))==digest(v) for k,v in b.items()) for b in allowed):
            raise ValueError('Second-face checkpoint source/data changed')
        original.audit(resume,arithmetic=False)
        rows=list(resume['rows']);stack=[(r['path'],original.decode_cell(r['cell'])) for r in resume['pending']]
    started=time.perf_counter();added=0
    while stack and added<max_nodes and time.perf_counter()-started<seconds:
        path,cell=stack.pop();value=original.kernel.enclosure(cell,bits);added+=1;row=dict(path=path,cell=cell)
        if value is None:row['kind']='nonphysical';rows.append(row);continue
        if value>0:row.update(kind='positive_derivative',lower=value);rows.append(row);continue
        j=max(range(5),key=lambda i:WEIGHTS[i]*(cell[i][1]-cell[i][0])/(domain[i][1]-domain[i][0]))
        mid=sum(cell[j])/2;left,right=list(cell),list(cell);left[j]=(cell[j][0],mid);right[j]=(mid,cell[j][1])
        row.update(kind='split',dimension=j,midpoint=mid);rows.append(row)
        stack.extend(((path+'1',tuple(right)),(path+'0',tuple(left))))
    leaves=[r for r in rows if r['kind']!='split'];positive=[r for r in leaves if r['kind']=='positive_derivative']
    closed=sum((prod(b-a for a,b in original.decode_cell(r['cell'])) for r in leaves),F(0));total=prod(b-a for a,b in domain)
    result=dict(base,rows=rows,pending=[dict(path=path,cell=cell) for path,cell in stack],
        visited_nodes=len(rows),positive_leaves=len(positive),nonphysical_leaves=len(leaves)-len(positive),
        pending_count=len(stack),complete=not stack,closed_auxiliary_fraction=closed/total,
        smallest_positive_lower=min((F(r['lower']) for r in positive),default=None),
        status='COMPLETE_DERIVATIVE_COVER' if not stack else 'PARTIAL_DERIVATIVE_COVER',
        new_nodes=added,last_build_seconds=time.perf_counter()-started,
        arithmetic_replayed=False,second_face_positive_on_actual_X_order_boxes=False)
    original.audit(result,arithmetic=False)
    return result


def verify(record,report):
    """Checkpoint integrity only; positive theorem gating is in certificate.py."""
    try:
        base=foundations(record,report['bits'])
        if any(digest(report[k])!=digest(v) for k,v in base.items()):return False
        if report['arithmetic_replayed'] is not False or report['second_face_positive_on_actual_X_order_boxes'] is not False:return False
        original.audit(report,arithmetic=True)
        return report['status']==('COMPLETE_DERIVATIVE_COVER' if report['complete'] else 'PARTIAL_DERIVATIVE_COVER')
    except (ValueError,TypeError,KeyError,ArithmeticError):return False


if __name__=='__main__':
    import argparse,json
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--resume',type=Path)
    p.add_argument('--seconds',type=float,default=55);p.add_argument('--nodes',type=int,default=65535)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    result=build(record,max_nodes=a.nodes,seconds=a.seconds,resume=json.loads(a.resume.read_text()) if a.resume else None)
    a.output.write_text(json.dumps(plain(result),indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:plain(result[k]) for k in ('status','visited_nodes','positive_leaves','nonphysical_leaves','pending_count','closed_auxiliary_fraction','last_build_seconds','complete','global_recovery_proved')}),flush=True)
