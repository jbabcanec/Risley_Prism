"""Exact-algebra two-endpoint secants; numerical diagnostic, not exclusion.

Endpoint arithmetic means carry bars. With shared n, define
 Z=cbar*Bbar-sbar*xbar, V=cbar*Ebar+sbar*qbar.
Then exactly du=Ux*dx+Us*ds, Ux=V*Z/(Bbar*Ebar),
Us=V*(Z-Ebar)/(cbar*Ebar). This follows by applying
delta(ab)=abar*delta(b)+bbar*delta(a) and the positive-root secant.
No physical path between the two endpoints is assumed.

For position Q=P+3g, Dp=1-mg, A=(1-mT)/Dp, define
 R=Qbar*mbar/Dpbar, S=Qbar*(Abar*gbar-Tbar)/Dpbar.
Exact divided differences of g=x/B, T=u/v and m=s/c give
 dPout=Abar*dP+Cx*dx+Cs*ds,
 Cx=Abar*(3+R)*gsec+(length-R)*Tsec*Ux,
 Cs=(length-R)*Tsec*Us+S*msec.
Three stages therefore give dY=sum(Wi*dsi), with no remainder.
Coefficient signs or uniform caps are not asserted by this diagnostic.
"""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import hashlib,json,time
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]


def trace(beam,source,ng,gap,distance,faces):
    x=np.sin(beam);P=source+6*np.tan(beam);rows=[];physical=np.ones(len(x),dtype=bool)
    with np.errstate(invalid='ignore',divide='ignore'):
        for i in range(3):
            s=faces[:,i];c=np.sqrt(1-s*s);B=np.sqrt(ng[:,i]**2-x*x)
            q=c*x+s*B;D=c*B-s*x;E=np.sqrt(1-q*q)
            u=c*q-s*E;v=s*q+c*E;g=x/B;m=s/c;T=u/v;Dp=1-m*g;A=(1-m*T)/Dp
            Q=P+3*g;length=distance if i==2 else gap;Pout=A*Q+length*T
            physical &= np.isfinite(Pout)&(E>0)&(D>0)&(v>0)&(Dp>0)
            rows.append(dict(x=x,s=s,c=c,B=B,q=q,D=D,E=E,u=u,v=v,g=g,m=m,T=T,Dp=Dp,A=A,Q=Q,length=length))
            x,P=u,Pout
    return rows,P,physical


def secants(a,b):
    result=[]
    with np.errstate(invalid='ignore',divide='ignore'):
        for p,q in zip(a,b):
            bar={key:(p[key]+q[key])/2 for key in p}
            B,c,E,x,s,u,v=map(bar.get,('B','c','E','x','s','u','v'))
            Z=c*B-s*x;V=c*E+s*bar['q'];Ux=V*Z/(B*E);Us=V*(Z-E)/(c*E)
            gsec=(B*B+x*x)/(B*p['B']*q['B'])
            Tsec=(v*v+u*u)/(v*p['v']*q['v'])
            msec=(c*c+s*s)/(c*p['c']*q['c'])
            R=bar['Q']*bar['m']/bar['Dp'];S=bar['Q']*(bar['A']*bar['g']-bar['T'])/bar['Dp']
            Cx=bar['A']*(3+R)*gsec+(bar['length']-R)*Tsec*Ux
            Cs=(bar['length']-R)*Tsec*Us+S*msec
            result.append(dict(A=bar['A'],Ux=Ux,Us=Us,Cx=Cx,Cs=Cs,ZminusE=Z-E,V=V))
        p,q,r=result
        W=np.stack((r['A']*q['A']*p['Cs']+(r['A']*q['Cx']+r['Cx']*q['Ux'])*p['Us'],
                    r['A']*q['Cs']+r['Cx']*q['Us'],r['Cs']),axis=1)
    return W,result


if __name__=='__main__':
    started=time.perf_counter();record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());radius=max(abs(row[0]) for row in record['positions'])+record['eta']
    rng=np.random.default_rng(20261101);count=100000
    beam=np.deg2rad(rng.uniform(-25,25,count));source=rng.uniform(-5,5,count);ng=rng.uniform(1.3,1.8,(count,3))
    gap=rng.uniform(2,15,count);distance=rng.uniform(50,200,count)
    faces=rng.uniform(-np.sin(np.pi/10),np.sin(np.pi/10),(2,count,3))
    first,Y1,p1=trace(beam,source,ng,gap,distance,faces[0]);second,Y2,p2=trace(beam,source,ng,gap,distance,faces[1])
    physical=p1&p2;qualified=physical&(np.abs(Y1)<=radius)&(np.abs(Y2)<=radius)
    for trace_ in (first,second):qualified &= (trace_[1]['E']>=1/6)&(trace_[2]['E']>=.4)
    W,parts=secants(first,second);reconstructed=np.sum(W*(faces[1]-faces[0]),axis=1)
    residual=np.abs(reconstructed-(Y2-Y1));scale=1+np.abs(Y1)+np.abs(Y2)
    if np.max(residual[physical]/scale[physical])>1e-12:raise AssertionError('Endpoint secant identity failed')
    result=dict(status='NUMERICAL_DIAGNOSTIC_ONLY',sampled_hardware_endpoint_pairs=count,
        both_endpoints_physical=int(physical.sum()),both_qualified_output_endpoints=int(qualified.sum()),
        relative_identity_residual_max=float(np.max(residual[physical]/scale[physical])),
        qualified_weight_min=np.min(W[qualified],axis=0).tolist(),qualified_weight_max=np.max(W[qualified],axis=0).tolist(),
        qualified_negative_weight_counts=np.sum(W[qualified]<0,axis=0).tolist(),
        qualified_weight_quantiles={str(q):np.quantile(W[qualified],q,axis=0).tolist() for q in (.5,.9,.99,.999)},
        qualified_ZminusE_min=[float(np.min(p['ZminusE'][qualified])) for p in parts],
        record_radius=radius,record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),seconds=time.perf_counter()-started,
        no_coefficient_bound_or_sign_proved=True,no_native_region_excluded=True,candidate_fit_or_truth_read=False,
        random_points_are_outer_scalar_identity_tests_not_recovery_targets=True,global_recovery_proved=False)
    out=HERE/'endpoint_secant_probe.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result),flush=True)
