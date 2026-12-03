"""Recorded exact first-face derivative covers for actual X comparisons.

Only a complete positive/nonphysical partition passes verify(). Partial
covers retain every pending cell and can resume after arithmetic replay.
This module proves one partial derivative; all three plus the physical
order-box lemma are required before any temporal-order exclusion is used.
"""
from pathlib import Path
from fractions import Fraction as F
from math import prod
import argparse,hashlib,json,sys,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'spectral'))
import first_face_x_capped_probe as faces
import first_face_air_chart_probe as rays
from native_direction_caps import plain,digest


def geometry(record):
    lo,hi=list(map(F,record['prior_lower'])),list(map(F,record['prior_upper']))
    if lo[12]!=50 or (lo[13],hi[13])!=(2,15) or any((lo[j],hi[j])!=(-5,5) for j in (16,17)):
        raise ValueError('Original geometry/source constants required')


def foundations(record,chart):
    geometry(record)
    if chart not in ('faces','rays'):raise ValueError('Unknown audited chart')
    result=faces.foundations(record)
    for path in (Path(__file__),Path(rays.__file__)):
        result['source_hashes'][str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def provider(chart):return (faces.base.domain,faces.enclosure) if chart=='faces' else (rays.domain,rays.enclosure)


def weights(chart,strategy):
    if strategy=='width':return (F(1),)*7
    if chart=='rays' and strategy=='ray_priority':return (F(1),F(1),F(3),F(3),F(1,4),F(1,2),F(1))
    raise ValueError('Unknown split strategy')


def audit(record,report,*,arithmetic=True):
    if report['schema']!='actual_X_first_face_derivative_cover.v1':raise ValueError('Wrong first-face schema')
    basis=foundations(record,report['chart'])
    if digest(basis)!=digest(report['foundations']):raise ValueError('Changed source/record/comparison scope')
    domain,enclosure=provider(report['chart']);bits=report['bits'];root=domain(bits)
    if tuple(tuple(map(F,p)) for p in report['domain'])!=root:raise ValueError('Changed auxiliary domain')
    weights(report['chart'],report['split_strategy'])
    pending={'':root};counts=dict(positive_derivative=0,nonphysical=0,split=0);closed=F(0);minimum=None
    for row in report['rows']:
        path=row['path']
        if path not in pending:raise ValueError('Missing, repeated or retired parent')
        cell=pending.pop(path);kind=row['kind']
        if kind=='split':
            j=row['dimension'];mid=F(row['midpoint'])
            if type(j) is not int or not 0<=j<7 or not cell[j][0]<mid<cell[j][1]:raise ValueError('Invalid closed split')
            left,right=list(cell),list(cell);left[j]=(cell[j][0],mid);right[j]=(mid,cell[j][1])
            pending[path+'0']=tuple(left);pending[path+'1']=tuple(right)
        else:
            if kind not in ('positive_derivative','nonphysical'):raise ValueError('Unproved derivative leaf')
            claimed={k:v for k,v in row.items() if k!='path'}
            if arithmetic and digest(claimed)!=digest(enclosure(cell,bits)):raise ValueError('Leaf arithmetic changed')
            if kind=='positive_derivative':
                lower=F(row['scaled_derivative_lower'])
                if lower<=0:raise ValueError('Nonpositive derivative leaf')
                minimum=lower if minimum is None else min(minimum,lower)
            closed+=prod(b-a for a,b in cell)
        counts[kind]+=1
    total=prod(b-a for a,b in root);remaining=sum((prod(b-a for a,b in cell) for cell in pending.values()),F(0))
    if closed+remaining!=total:raise ValueError('Coverage accounting failed')
    if type(report['first_face_comparison_partial_proved']) is not bool or report['first_face_comparison_partial_proved']!=(not pending):
        raise ValueError('False derivative proof completion')
    summary=dict(counts=counts,pending_cells=len(pending),remaining_auxiliary_volume_fraction=remaining/total,
        minimum_positive_leaf_lower=minimum,complete=not pending,
        volume_scope='Auxiliary optical proof domain, not native prior exclusion')
    return summary,pending


def verify(record,certificate):
    try:
        summary,_=audit(record,certificate)
        return summary['complete'] and digest(summary)==digest(certificate['partition'])
    except (ValueError,TypeError,KeyError,ArithmeticError):return False


def build(record,*,chart='faces',strategy='width',bits=96,node_limit=131071,resume=None):
    basis=foundations(record,chart);domain,enclosure=provider(chart);root=domain(bits);w=weights(chart,strategy)
    if resume is None:rows=[];stack=[('',root)]
    else:
        if (resume['chart'],resume['split_strategy'],resume['bits'])!=(chart,strategy,bits):raise ValueError('Resume configuration changed')
        _,pending=audit(record,resume);rows=list(resume['rows']);stack=sorted(pending.items(),reverse=True)
    initial_count=len(rows);start=time.perf_counter();last=time.monotonic()
    while stack and len(rows)-initial_count<node_limit:
        path,cell=stack.pop();bound=enclosure(cell,bits)
        if bound['kind']!='unresolved':rows.append(dict(path=path,**bound))
        else:
            j=max(range(7),key=lambda i:w[i]*(cell[i][1]-cell[i][0])/(root[i][1]-root[i][0]))
            mid=(cell[j][0]+cell[j][1])/2;left,right=list(cell),list(cell)
            left[j]=(cell[j][0],mid);right[j]=(mid,cell[j][1])
            rows.append(dict(path=path,kind='split',dimension=j,midpoint=mid))
            stack.extend(((path+'1',tuple(right)),(path+'0',tuple(left))))
        if time.monotonic()-last>25:
            print(json.dumps(dict(processed=len(rows),pending=len(stack),seconds=time.perf_counter()-start)),flush=True);last=time.monotonic()
    # Guard against edits while the long computation was running.
    if digest(foundations(record,chart))!=digest(basis):raise ValueError('Proof source changed during construction')
    report=dict(schema='actual_X_first_face_derivative_cover.v1',foundations=basis,
        chart=chart,split_strategy=strategy,bits=bits,domain=root,rows=rows,
        first_face_comparison_partial_proved=not stack,all_three_partials_proved=False,
        unrestricted_native_monotonicity_proved=False,global_recovery_proved=False,
        new_nodes=len(rows)-initial_count,seconds=time.perf_counter()-start,
        status='COMPLETE_FIRST_FACE_X_COMPARISON_PROOF' if not stack else 'PARTIAL_DERIVATIVE_COVER')
    report['partition'],_=audit(record,report,arithmetic=False)
    return report


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--chart',choices=('faces','rays'),default='faces')
    ap.add_argument('--strategy',default='width');ap.add_argument('--nodes',type=int,default=131071)
    ap.add_argument('--bits',type=int,default=96);ap.add_argument('--resume',type=Path);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    report=build(record,chart=args.chart,strategy=args.strategy,bits=args.bits,node_limit=args.nodes,
        resume=json.loads(args.resume.read_text()) if args.resume else None)
    args.output.write_text(json.dumps(plain(report),separators=(',',':'))+'\n')
    print(json.dumps(plain({k:v for k,v in report.items() if k not in ('foundations','domain','rows')})),flush=True)


if __name__=='__main__':main()
