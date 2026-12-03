"""Execute projected recovery with exact rationals and optical enclosures.

This is an untrusted producer for Risley.RationalStep.Run.Valid. A run result
is not Lean-verified merely because its arithmetic checks pass in Python.
The solver receives observations and independently declared hardware only.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from lean_optical_producer import Ball,Graph,Q,ROOT


def solve(instance,observations):
    center=list(map(Q,instance['hardware']['center']))
    radii=list(map(Q,instance['hardware']['radii']))
    n=len(center); P=(n-6)//4
    if n!=4*P+6 or len(observations)!=len(instance['records']):
        raise ValueError('incompatible parameter or observation dimensions')
    C=[list(map(Q,row))for row in instance['C']]
    rounding=list(map(Q,instance['rounding']))
    x=center[:]; trajectory=[list(map(str,x))]; widths=[]; value_records=[]
    for iteration in range(instance['iterations']):
        values=[]
        for item in instance['records']:
            graph=Graph([Ball(v,Q(0))for v in x])
            root=graph.axis(P,item['sample'],item['axis'])
            values.append(graph.nodes[root].ball)
        q=[sum(abs(C[i][a])*values[a].rad for a in range(len(values)))for i in range(n)]
        if any(q[i]>rounding[i]for i in range(n)):
            raise ArithmeticError('fixed precision does not meet the checked step allowance')
        x=[max(center[i]-radii[i],min(center[i]+radii[i],
            x[i]-sum(C[i][a]*(values[a].mid-observations[a])for a in range(len(values)))))for i in range(n)]
        trajectory.append(list(map(str,x)))
        widths.append(list(map(str,q)))
        value_records.append([[str(b.mid),str(b.rad)]for b in values])
    return dict(status='EXACT_RATIONAL_RUN_NOT_YET_LEAN_CHECKED',
                observations=list(map(str,observations)),points=trajectory,values=value_records,
                step_errors=widths,iterations=instance['iterations'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instance',type=Path,default=ROOT/'experiments/results/lean_2026_09_29/p2_seven_instance.json')
    parser.add_argument('--csv',type=Path)
    parser.add_argument('--self-check',action='store_true')
    parser.add_argument('--boundary-noise',action='store_true',help='place control observations at the certified noise boundary')
    parser.add_argument('--output',type=Path,default=ROOT/'experiments/results/lean_2026_09_29/rational_run.json')
    args=parser.parse_args()
    if args.boundary_noise and not args.self_check:
        parser.error('--boundary-noise is a synthetic-control option requiring --self-check')
    data=json.loads(args.instance.read_text()); theta=None
    if args.self_check:
        center=list(map(Q,data['hardware']['center']));radii=list(map(Q,data['hardware']['radii']))
        theta=[c+Q(2 if i%2 else -2,5)*r for i,(c,r)in enumerate(zip(center,radii))]
        eta=Q(data['noise']);P=(len(theta)-6)//4;observations=[]
        for a,item in enumerate(data['records']):
            g=Graph([Ball(v,Q(0))for v in theta]);root=g.axis(P,item['sample'],item['axis'])
            value=g.nodes[root].ball
            if value.rad>eta/2:raise ArithmeticError('reference enclosure exceeds noise slack')
            # Exercise the weak workpiece-distance direction using the sign
            # pattern of its inverse row. At the boundary, reserve exactly
            # the independently bounded reference-evaluation error; the
            # original control uses half the allowance instead.
            sign=1 if Q(data['C'][4*P][a])>=0 else -1
            amplitude=eta-value.rad if args.boundary_noise else eta/2
            observations.append(value.mid+sign*amplitude)
    elif args.csv:
        with args.csv.open(newline='')as handle:
            rows=list(csv.DictReader(handle))
        observations=[Q(rows[item['sample']]['x'if item['axis']==0 else'y'])for item in data['records']]
    else:parser.error('provide --csv or --self-check')
    result=solve(data,observations)
    if theta is not None:
        actual=[abs(Q(x)-t)for x,t in zip(result['points'][-1],theta)]
        result['self_check']=dict(truth=list(map(str,theta)),actual_errors=list(map(str,actual)),
            maximum_error=float(max(actual)),within_target=max(actual)<=Q(1,1000))
        if max(actual)>Q(1,1000):raise AssertionError('recovery control exceeded target')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(status=result['status'],iterations=result['iterations'],
                         self_check_maximum_error=None if theta is None else result['self_check']['maximum_error'])))


if __name__=='__main__':main()
