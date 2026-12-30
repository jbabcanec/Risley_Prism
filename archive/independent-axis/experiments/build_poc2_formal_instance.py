"""Produce exact ordered-prism enclosure and finite-budget proof inputs.

Generation is untrusted. Only successful Lean checks constitute formal evidence.
Defaults reproduce the two-prism, seven-time protocol. Dimension and prism
count are inferred from the independently declared hardware box.
"""
from __future__ import annotations
import os
for _name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[_name]='1'
import argparse
import json
from pathlib import Path
import numpy as np
from lean_optical_producer import Graph, Ball, Q, emit, ceil, ROOT

SAMPLES=[0,33,66,100,133,166,199]


def encode(b): return [str(b.mid),str(b.rad)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--emit',action='store_true')
    parser.add_argument('--shared-derivatives',action='store_true',help='check symbolic derivatives with shared constructor lemmas')
    parser.add_argument('--allow-outside-native-prior',action='store_true',help='explicitly permit a control box outside the paper prior')
    parser.add_argument('--split',type=int,default=6000,help='declarations per optical proof module')
    parser.add_argument('--hardware',type=Path,default=ROOT/'experiments/results/poc2_2026_09_29/hardware_wide.json')
    parser.add_argument('--prefix',default='P2Seven')
    parser.add_argument('--noise',default='1/100000000')
    parser.add_argument('--samples',default=','.join(map(str,SAMPLES)))
    parser.add_argument('--output',type=Path,default=ROOT/'experiments/results/lean_2026_09_29/p2_seven_instance.json')
    args=parser.parse_args()
    samples=list(map(int,args.samples.split(',')))
    spec=json.loads(args.hardware.read_text())
    n=len(spec['center']); P=(n-6)//4
    if P<1 or n!=4*P+6 or len(spec['radii'])!=n:
        raise ValueError('Expected the ordered 4P+6 physical parameter layout.')
    if len(set(samples))!=len(samples) or any(k<0 or k>=200 for k in samples):
        raise ValueError('Select distinct times from the 200-record protocol.')
    box=[Ball(Q(c),Q(r)) for c,r in zip(spec['center'],spec['radii'])]
    if any(b.rad<0 for b in box) or Q(args.noise)<0:
        raise ValueError('Hardware radii and noise must be nonnegative.')
    native_lo=[Q(-7,2)]*P+[Q(-18)]*(2*P)+[Q(13,10)]*P+list(map(Q,[50,2,-25,-25,-5,-5]))
    native_hi=[Q(7,2)]*P+[Q(18)]*(2*P)+[Q(9,5)]*P+list(map(Q,[200,15,25,25,5,5]))
    violations=[i for i,b in enumerate(box)if b.lo<native_lo[i]or b.hi>native_hi[i]]
    if violations and not args.allow_outside_native_prior:
        raise ValueError(f'Hardware box leaves the paper native prior at coordinates {violations}.')
    records=[]
    for sample in samples:
        for axis in range(2):
            item=dict(sample=sample,axis=axis)
            for point in (False,True):
                prefix=f'{args.prefix}S{sample:03d}A{axis}'+('Point' if point else 'Box')
                g=Graph([Ball(b.mid,Q(0) if point else b.rad) for b in box])
                root=g.axis(P,sample,axis)
                grad=[g.diff(root,j) for j in range(n)]
                hess=[] if point else [[g.diff(d,k) for k in range(n)] for d in grad]
                item['point' if point else 'box']=dict(module=prefix,root=root,
                    values=encode(g.nodes[root].ball),gradient=[encode(g.nodes[a].ball) for a in grad],
                    hessian=[[encode(g.nodes[a].ball) for a in row] for row in hess])
                if args.emit:
                    emit(g,P,sample,axis,root,1 if point else 2,
                         ROOT/'formal'/'Risley'/(prefix+'.lean'),args.split,args.shared_derivatives)
            records.append(item)
            print('GENERATED',sample,axis,flush=True)
    jm=np.array([[float(Q(b[0])) for b in item['point']['gradient']] for item in records])
    scale=np.linalg.norm(jm,axis=0)
    numeric_C=np.linalg.pinv(jm/scale,rcond=1e-14)/scale[:,None]
    C=[[Q(float(c)) for c in row] for row in numeric_C]
    J=[[Ball(*map(Q,b)) for b in item['point']['gradient']] for item in records]
    H=[[[Ball(*map(Q,b)) for b in row] for row in item['box']['hessian']] for item in records]
    B=[]
    for i in range(n):
        row=[]
        for j in range(n):
            value=abs(Q(i==j)-sum(C[i][a]*J[a][j].mid for a in range(len(records))))
            value+=sum(abs(C[i][a])*J[a][j].rad for a in range(len(records)))
            value+=sum(abs(sum(C[i][a]*H[a][j][k].mid for a in range(len(records))))*box[k].rad for k in range(n))
            value+=sum(abs(C[i][a])*sum(H[a][j][k].rad*box[k].rad for k in range(n)) for a in range(len(records)))
            row.append(Q(ceil(value*10**14),10**14))
        B.append(row)
    noise=Q(args.noise)
    rounding=[sum(map(abs,row))*Q(1,10**12) for row in C]
    forcing=[sum(map(abs,C[i]))*noise+rounding[i] for i in range(n)]
    errors=[[b.rad for b in box]]
    for _ in range(100):
        errors.append([Q(ceil((sum(B[i][j]*errors[-1][j] for j in range(n))+forcing[i])*10**12),10**12) for i in range(n)])
        if max(errors[-1])<=Q(1,1000):break
    if max(errors[-1])>Q(1,1000):raise ArithmeticError('finite target inequality did not close')
    record=dict(status='GENERATED_NOT_YET_LEAN_CHECKED',prefix=args.prefix,hardware=spec,samples=samples,records=records,
                C=[[str(c) for c in row] for row in C],B=[[str(b) for b in row]for row in B],
                noise=str(noise),rounding=list(map(str,rounding)),forcing=list(map(str,forcing)),
                errors=[[str(e)for e in row]for row in errors],iterations=len(errors)-1)
    record['native_prior']=dict(lower=list(map(str,native_lo)),upper=list(map(str,native_hi)),
                                contained=not violations,outside_coordinates=violations)
    out=args.output
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(dict(status=record['status'],iterations=record['iterations'],
                         max_error=str(max(errors[-1])),spectral_radius_proposal=float(max(abs(np.linalg.eigvals(np.array(B,float))))))),flush=True)


if __name__=='__main__': main()
