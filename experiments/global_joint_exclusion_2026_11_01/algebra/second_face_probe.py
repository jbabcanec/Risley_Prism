"""Bounded five-dimensional proof probe; unresolved cells are retained."""
from fractions import Fraction as F
from pathlib import Path
import json,time
from last_face_monotonicity import square
from risley_lattice.validated_arithmetic import DyadicContext


def enclosure(cell,bits=80,chart='face',root_floors=(F(0),F(0)),comparison_direction=False):
    I=DyadicContext(bits).interval
    x,s,n,t,N=[I(*p) for p in cell]
    def clipped(value,lo,hi):
        low=max(lo,value.lower);high=min(hi,value.upper)
        return None if low>high else I(low,high)
    B=(square(n)-square(x)).sqrt();qcap=(1-I(root_floors[0]**2)).sqrt().upper
    if chart=='q':
        S=DyadicContext(bits).sincos_turns(F(18,360))[0].upper;cS=(1-I(S*S)).sqrt()
        qlo=(I(x.lower)*cS-S*I(n.upper*n.upper-x.lower*x.lower).sqrt()).lower
        qhi=(I(x.upper)*cS+S*I(n.upper*n.upper-x.upper*x.upper).sqrt()).upper
        q=clipped(s,max(-qcap,qlo),min(qcap,qhi))
        if q is None:return None
        D=(square(n)-square(q)).sqrt()
        s=clipped((B*q-x*D)/square(n),-S,S)
        c=clipped((B*D+x*q)/square(n),cS.lower,F(1))
        if s is None or c is None:return None
    else:
        c=(1-square(s)).sqrt();q=clipped(c*x+s*B,-qcap,qcap)
    if q is None:return None
    E=clipped((1-square(q)).sqrt(),root_floors[0],F(1));D=(square(n)-square(q)).sqrt()
    if E is None:return None
    direct_D=c*B-s*x;D=clipped(D,direct_D.lower,direct_D.upper)
    if D is None:return None
    ycap=F(24,25) if comparison_direction else F(124,125)
    y=clipped(c*q-s*E,-ycap,ycap)
    if y is None:return None
    delta=clipped(D-E,n.lower-1,(square(n)-1).sqrt().upper)
    if delta is None:return None
    alternative_y=x+s*delta;y=clipped(y,alternative_y.lower,alternative_y.upper)
    if y is None:return None
    v=clipped(s*q+c*E,F(7,25) if comparison_direction else F(1,8),F(1))
    if v is None:return None
    vy=(1-square(y)).sqrt();v=clipped(v,vy.lower,vy.upper)
    if v is None:return None
    A=clipped(B*E/(v*D),F(0),F(16,15))
    if A is None:return None
    C=B*(s*D+q*E*v)/square(D)
    c3=(1-square(t)).sqrt();B3=(square(N)-square(y)).sqrt()
    qcap3=(1-I(root_floors[1]**2)).sqrt().upper
    q3=clipped(c3*y+t*B3,-qcap3,qcap3)
    if q3 is None:return None
    E3=clipped((1-square(q3)).sqrt(),root_floors[1],F(1));D3=(square(N)-square(q3)).sqrt()
    if E3 is None:return None
    direct_D3=c3*B3-t*y;D3=clipped(D3,direct_D3.lower,direct_D3.upper)
    if D3 is None:return None
    v3=clipped(t*q3+c3*E3,F(0),F(1))
    if v3 is None or v3.upper<=0:return None
    delta3=clipped(D3-E3,N.lower-1,(square(N)-1).sqrt().upper)
    if delta3 is None:return None
    out3=clipped(y+t*delta3,F(-1),F(1))
    if out3 is None:return None
    direct_out3=c3*q3-t*E3;out3=clipped(out3,direct_out3.lower,direct_out3.upper)
    if out3 is None:return None
    vv=(1-square(out3)).sqrt();v3=clipped(v3,vv.lower,vv.upper)
    if v3 is None:return None
    qsq=square(q3);ql=qsq.lower;qh=min(qsq.upper,1-root_floors[1]**2)
    nl,nh=N.lower*N.lower,N.upper*N.upper
    ratio=I((1-qh)/(nh-qh),(1-ql)/(nl-ql))
    nratio=I(nh*(1-qh)/(nh-qh),nl*(1-ql)/(nl-ql))
    k=square(B3)*ratio*v3/(v*v*v)
    J=t*(nratio*v3-B3)/D3
    W=(square(N)-1)*(square(q3)*v3/(D3*D3*D3)+c3/(D3*(D3+E3)))
    W=clipped(W,F(0),(B3/D3).upper)
    if W is None:return None
    signed_J=-t*W;J=clipped(J,signed_J.lower,signed_J.upper)
    if J is None:raise ArithmeticError('Equivalent J bounds disjoint')
    R=3*nratio*v3/B3
    T1=x/(1-square(x)).sqrt();T2=y/v;g2=x/B;g3=y/B3
    M=J*A-k*C
    Lg=k+M*T1+J*T2
    other=k*(1-C*T1)+J*(A*T1+T2)
    Lg=clipped(Lg,other.lower,other.upper)
    if Lg is None:raise ArithmeticError('Equivalent gap bounds disjoint')
    source=M*(I(F(-181,20),F(181,20))+3*g2)
    gap=(2 if Lg.lower>=0 else 15)*Lg.lower
    return 50+source.lower+gap+3*(J*g3).lower+R.lower


def probe(limit=20000,seconds=40,bits=80,weights=(2,2,1,2,1),chart='face',root_floors=(F(0),F(0)),comparison_direction=False):
    ctx=DyadicContext(bits);S=ctx.sincos_turns(F(18,360))[0].upper
    root=((F(0),F(4,5)),(-S,S),(F(1.3),F(1.8)),(-S,S),(F(1.3),F(1.8)))
    if chart=='q':root=(root[0],(F(-1),F(1)),*root[2:])
    from math import prod
    stack=[root];visited=proved=invalid=0;minimum=None;volume=F(0);start=time.perf_counter()
    while stack and visited<limit and time.perf_counter()-start<seconds:
        cell=stack.pop();value=enclosure(cell,bits,chart,root_floors,comparison_direction);visited+=1
        if value is None:invalid+=1;volume+=prod(b-a for a,b in cell);continue
        if value>0:
            proved+=1;minimum=value if minimum is None else min(minimum,value);volume+=prod(b-a for a,b in cell);continue
        j=max(range(5),key=lambda i:weights[i]*(cell[i][1]-cell[i][0])/(root[i][1]-root[i][0]))
        mid=sum(cell[j])/2;left,right=list(cell),list(cell);left[j]=(cell[j][0],mid);right[j]=(mid,cell[j][1]);stack.extend((tuple(right),tuple(left)))
    return dict(visited=visited,proved=proved,nonphysical=invalid,pending=len(stack),
        minimum_closed_lower=None if minimum is None else float(minimum),seconds=time.perf_counter()-start,
        closed_fraction=float(volume/prod(b-a for a,b in root)),weights=weights,chart=chart,root_floors=list(map(str,root_floors)),comparison_direction=comparison_direction,
        complete=not stack,global_recovery_proved=False)


if __name__=='__main__':
    report=probe();path=Path(__file__).with_name('second_face_probe_v3.json')
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
