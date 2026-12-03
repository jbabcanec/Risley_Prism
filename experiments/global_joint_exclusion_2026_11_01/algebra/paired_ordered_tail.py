"""Bounded two-scaling-variable Taylor test on the opposing first-pair region.

Pair scaling tau multiplies both actual first-two projected face sines;
third scaling z multiplies only the last. Expand in z at0, then expand each
coefficient in tau at0. Total-degree d remainder indices (a,b),a+b=d+1,
with a>0 lie on (tau,0); the sole (0,d+1) term lies on (1,z).
The exact integral weight on each segment is (1-lo)^a-(1-hi)^a for
pair-active terms, and the same expression with b for the third-only term.

Only constant jet coefficients are clipped to independently proved path
margins. Higher coefficients are untouched. An enlarged independent face
interval is used for jet arithmetic, while the constant clips apply only
to the declared opposing near-collision region. No whole three-torus
physicality or finite Fourier rank is asserted.
"""
from fractions import Fraction as F
from pathlib import Path
import sys,hashlib,json,time,argparse
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'spectral'))
import ordered_taylor as old
import signed_first_pair_margin as pair
import terminal_exit_margin as terminal
import native_stage_gain_caps as gains
import comparison_direction_caps as comparison
from native_direction_caps import plain,digest
from risley_lattice.validated_arithmetic import DyadicContext


def bound(record,*,degree=2,segments=4,bits=80):
    if type(degree) is not int or not 1<=degree<=4 or type(segments) is not int or not 1<=segments<=16:
        raise ValueError('Bounded test degree/segments required')
    pp=pair.derive(bits=128);region=pair.record_region(record,pp);tp=terminal.derive(record,bits=128)
    if any(F(p['normal_exit_root_lower'])<F(2,5) for p in tp['ports'] if p['axis']==0):raise ValueError('Actual X final root floor missing')
    gp=gains.derive(bits=128);G=tuple(gains.gain_caps(gp));prior=pp['original_prior']
    endpoint=comparison.endpoint(F(81,100),F(2,5),prior[11][1],128)
    if endpoint['normal_tangential_interval'][0]<=F(81,100):raise ValueError('Wrong endpoint index monotonicity')
    if endpoint['outgoing_horizontal_interval'][1]>=F(89,100) or endpoint['outgoing_vertical_interval'][0]<=F(23,50):
        raise ValueError('Third comparison endpoint cap failed')
    ctx=DyadicContext(bits);I=ctx.interval;order=degree+1;J=lambda value:old.Jet.constant(ctx,order,value)
    S=ctx.sincos_turns(F(18,360))[0].upper;beamcap=ctx.sincos_turns(F(25,360))[0].upper
    cmin=(1-I(S*S)).sqrt().lower;v0min=(1-I(beamcap*beamcap)).sqrt().lower
    rows=[];total=F(0)
    for active in ('pair','third'):
        roots=(F(1,3),F(1,3),F(29,50) if active=='pair' else F(2,5))
        vertical=(F(3,5),F(29,50),F(29,50) if active=='pair' else F(23,50))
        outcaps=(F(4,5),F(81,100),F(81,100) if active=='pair' else F(89,100))
        for segment in range(segments):
            lo,hi=F(segment,segments),F(segment+1,segments)
            tau=old.Jet(ctx,order,{old.ZERO:I(lo,hi) if active=='pair' else I(1),(1,0,0):I(1)})
            z=old.Jet(ctx,order,{old.ZERO:I(0) if active=='pair' else I(lo,hi),(0,0,1):I(1)})
            faces=[J(I(-S,S))*scale for scale in (tau,tau,z)]
            glass=[J(I(*prior[9+i])) for i in range(3)];beam=J(I(-beamcap,beamcap));source=J(I(-5,5))
            gap=J(I(*prior[13]));distance=J(I(*prior[12]));log=[]
            air=beam;v0=(1-beam*beam).sqrt(v0min,1,'beam',log);position=source+6*beam/v0
            incomingcaps=(beamcap,F(4,5),F(81,100))
            for i,(s,n,length) in enumerate(zip(faces,glass,(gap,gap,distance))):
                label=f'p{i}:';nl,nh=prior[9+i]
                blo=I(nl*nl-incomingcaps[i]**2).sqrt().lower
                dlo=I(nl*nl-1+roots[i]**2).sqrt().lower
                glasscap=incomingcaps[i]/blo
                c=(1-s*s).sqrt(cmin,1,label+'cos',log)
                B=(n*n-air*air).sqrt(blo,nh,label+'entry',log)
                q=(air*c+B*s).clip(-1,1,label+'q',log)
                E=(1-q*q).sqrt(roots[i],1,label+'exit',log)
                D=(B*c-air*s).clip(dlo,nh,label+'D',log)
                out=(air+(n*n-1)*s/(D+E)).clip(-outcaps[i],outcaps[i],label+'u',log)
                v=(1-out*out).sqrt(vertical[i],1,label+'v',log)
                g=(air/B).clip(-glasscap,glasscap,label+'glass',log)
                m=s/c;T=out/v;den=(1-m*g).clip(1-S/cmin*glasscap,1+S/cmin*glasscap,label+'den',log)
                A=((1-m*T)/den).clip(0,G[i],label+'gain',log)
                position=(position+3*g)*A+length*T;air=out
            selected=[];contribution=F(0)
            for a in range(order+1):
                b=order-a
                if (active=='pair' and a==0) or (active=='third' and a!=0):continue
                value=position.c[(a,0,b)];cap=max(abs(value.lower),abs(value.upper));exponent=a if active=='pair' else b
                weight=(1-lo)**exponent-(1-hi)**exponent;term=weight*cap;contribution+=term
                selected.append(dict(pair_order=a,third_order=b,derivative_over_factorials_upper=cap,integral_kernel_mass=weight,contribution_upper=term))
            total+=contribution
            rows.append(dict(active=active,segment=(lo,hi),path_root_floors=roots,path_vertical_floors=vertical,
                selected=selected,contribution_upper=contribution,physical_clips=log))
    hashes=dict(pp['source_hashes']);hashes.update(tp['source_hashes']);hashes.update(gp['source_hashes'])
    for path in (Path(__file__),Path(old.__file__),Path(comparison.__file__)):
        hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(schema='paired_ordered_tail_probe.v1',record_binding=digest(record),source_hashes=hashes,
        region=region,pair_theorem_binding=digest(pp),terminal_theorem_binding=digest(tp),stage_gain_binding=digest(gp),
        degree=degree,segments=segments,bits=bits,third_endpoint_bound=endpoint,rows=rows,
        remainder_upper=total,shared_scaling_variables=2,original_wedges_all_18_degrees=True,
        whole_three_torus_physicality_claimed=False,finite_Fourier_rank_claimed=False,
        no_exclusion_claimed=True,global_recovery_proved=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--degree',type=int,default=2);p.add_argument('--segments',type=int,default=4);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text());start=time.perf_counter()
    report=bound(record,degree=a.degree,segments=a.segments)
    a.output.write_text(json.dumps(plain(report),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(degree=a.degree,segments=a.segments,remainder=float(report['remainder_upper']),seconds=time.perf_counter()-start,
        no_exclusion_claimed=True,global_recovery_proved=False)),flush=True)
