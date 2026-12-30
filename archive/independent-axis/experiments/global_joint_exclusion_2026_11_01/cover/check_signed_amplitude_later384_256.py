"""Arithmetic controls for real-amplitude rounding and independent signed rows."""
from pathlib import Path
from fractions import Fraction as F
import hashlib,json,random,time
import verify_signed_amplitude_v4 as check
import numpy as np
from risley_lattice.validated_arithmetic import DyadicContext


def refuse(fn):
    try:fn()
    except (ValueError,TypeError,KeyError,ArithmeticError):return
    raise AssertionError('Deliberately false transition accepted')


def main():
    started=time.perf_counter();randomizer=random.Random(20261101);changed=0;events=[]
    for _ in range(6000):
        b=np.array([[randomizer.randrange(0,100),randomizer.randrange(101,301)] for j in range(3)],dtype=np.int64)
        real=tuple(F(int(lo))+F(randomizer.randrange(1,1000),1000)*int(hi-lo) for lo,hi in b)
        c=tuple(randomizer.randrange(-100,101) for j in range(3));value=sum(v*a for v,a in zip(c,real));rhs=value.numerator//value.denominator-randomizer.randrange(0,5)
        for j,v in enumerate(c):
            if not v:continue
            support=sum(t*(int(b[k,1]) if t>=0 else int(b[k,0])) for k,t in enumerate(c));other=support-v*int(b[j,1 if v>0 else 0])
            lo,hi=map(int,b[j]);newlo=max(lo,(rhs-other)//v) if v>0 else lo;newhi=min(hi,-((-(rhs-other))//v)) if v<0 else hi
            if (newlo,newhi)==(lo,hi):continue
            original=b.copy();check.apply_event(b,c,rhs,j,newlo,newhi);changed+=1
            assert all(F(int(x))<=a<=F(int(y)) for (x,y),a in zip(b,real))
            if len(events)<24:events.append((original,c,rhs,j,newlo,newhi))
    assert changed>1000
    rejected=[]
    for original,c,rhs,j,lo,hi in events:
        refuse(lambda:check.apply_event(original.copy(),c,rhs,j,lo+1,hi));rejected.append('changed_lower')
        refuse(lambda:check.apply_event(original.copy(),c,rhs,j,lo,hi-1));rejected.append('changed_upper')
        refuse(lambda:check.apply_event(original.copy(),c,rhs,3,0,0));rejected.append('false_empty')
    b=np.array([[0,10],[0,10],[0,10]],dtype=np.int64)
    assert check.apply_event(b,(1,-1,0),11,3,0,0)==1
    refuse(lambda:check.apply_event(b.copy(),(1,-1,0),11,3,1,0));rejected.append('noncanonical_empty')
    refuse(lambda:check.apply_event(b.copy(),(0,1,1),1,0,1,10));rejected.append('zero_divisor')
    # Compare new vectorized coefficient intervals with fresh 192-bit exact
    # point trigonometry at closed native speed/phase endpoints and interiors.
    table=np.fromfile(check.BASE/'algebra/directed_magnitude_tables_16000/sin16000_i64le.bin',dtype='<i8').reshape(16000,2)
    rows=np.fromfile(check.BASE/'algebra/directed_magnitude_tables/rows_i64le.bin',dtype='<i8').reshape(-1,5)
    ctx=DyadicContext(192);point_checks=0
    for _ in range(80):
        key=randomizer.randrange(64*1400**3);p=randomizer.randrange(512);r=rows[randomizer.randrange(len(rows))]
        bound=check.coefficients(table,r,np.array([key],dtype=np.uint64),np.array([p],dtype=np.uint32),(512,384,256),(0,0,10))[0]
        coords=check.phase.prior.coordinates(np.array([key],dtype=np.uint64))
        axis,k,l,sign,_=map(int,r)
        for j in range(3):
            index=int(coords[j][0]);n=index%2800-1400;part=(p>>(3*j))&7;orientation=sign*(1 if index>=2800 else -1)
            for u,v in ((F(0),F(0)),(F(1),F(1)),(F(1,3),F(2,3))):
                speed=(n+u)/400;ay=-18+F(9,2)*(part+v)
                sk,ck=ctx.sincos_turns(F(k,20)*speed+ay/360);sl,cl=ctx.sincos_turns(F(l,20)*speed+ay/360)
                h=orientation*((ck-cl) if axis==0 else (sk-sl));upper=h.upper
                coefficient=(512,384,256)[j]*max(F(0),upper)+(10 if j==2 else 0)*min(F(0),upper)
                assert F(int(bound[j]),check.Q)>=coefficient
                point_checks+=1
    report=dict(status='PASS',real_amplitude_inequalities=6000,nontrivial_outward_updates_retaining_exact_real_points=changed,
        false_transitions_rejected=len(rejected),independent_192bit_signed_rotor_checks=point_checks,
        source_hashes={str(p.relative_to(check.ROOT)):check.sha(p) for p in (Path(__file__),Path(check.__file__))},
        cpp_producer_not_used=True,global_recovery_proved=False,seconds=time.perf_counter()-started)
    out=check.HERE/'signed_amplitude_later384_256_controls.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
