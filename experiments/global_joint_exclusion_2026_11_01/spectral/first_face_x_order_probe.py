"""First-face derivative kernel on comparable ACTUAL X-record traces.

The data-derived E2>=1/6 and E3>=2/5 floors hold along an order box
between two compatible actual X traces: every intermediate normal component
q lies between the two endpoint q values, by monotonicity in incoming ray
and projected face. This is not a prism-flattening homotopy, a Y-port
statement, or a claim that every native ray has these normal-root floors.

This module only probes the complete auxiliary domain; a retained frontier
is reported if its node budget is exhausted. The root cover builder owns
any eventual complete certificate and temporal-order inference.
"""
from fractions import Fraction as F
from pathlib import Path
import argparse,hashlib,json,sys,time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'algebra'))
import first_face_monotonicity as base
import native_stage_gain_caps as gains
import terminal_exit_margin as terminal
import critical_second_margin as second
from risley_lattice.validated_arithmetic import DyadicContext

square=base.square
intersect=base.intersect


def stage(x,s,n,cap,normal_floor,gain):
    I=x.context.interval
    B=(square(n)-square(x)).sqrt();c=(1-square(s)).sqrt()
    qcap=I(1-normal_floor*normal_floor).sqrt().upper
    q=intersect(c*x+s*B,I(-qcap,qcap))
    E=intersect((1-square(q)).sqrt(),I(normal_floor,1))
    D=intersect((square(n)-square(q)).sqrt(),c*B-s*x)
    u=intersect(c*q-s*E,x+s*(D-E));u=intersect(u,I(-cap,cap))
    v=intersect(s*q+c*E,(1-square(u)).sqrt());v=intersect(v,I(0,1))
    if v.upper<=0:raise base.Nonphysical('nonforward ray')
    vin=(1-square(x)).sqrt();D2=square(D)
    # The ratio decreases in both q^2 and n^2. Intersect this exact hull
    # with the independently available normal-root floor enclosure.
    qq,nn=square(q),square(n)
    ratio=I((1-qq.upper)/(nn.upper-qq.upper),(1-qq.lower)/(nn.lower-qq.lower))
    ratio=intersect(ratio,square(E)/D2)
    W=square(B)*v*ratio
    K=intersect(W/(vin*vin*vin),I(0,gain*gain)*v*v*v/(vin*vin*vin))
    curvature=(square(n)-1)*(square(q)*v/(D*D*D)+c/(D*(D+E)))
    curvature=intersect(curvature,I(0,(B/D).upper))
    J=-s*curvature
    R=3*square(n)*v*ratio/B
    C=B*(s*D+q*E*v)/D2
    A=intersect(B*E/(v*D),I(0,gain)) if cap<1 else None
    return dict(B=B,u=u,v=v,K=K,J=J,R=R,C=C,glass=x/B,
        A=A,T=u/v if cap<1 else None,W=W)


def enclosure(cell,bits=96):
    I=DyadicContext(bits).interval;x,s1,n1,s2,n2,s3,n3=[I(*p) for p in cell]
    try:
        r1=stage(x,s1,n1,F(4,5),F(0),F(41,40))
        r2=stage(r1['u'],s2,n2,F(124,125),F(1,6),F(16,15))
        r3=stage(r2['u'],s3,n3,F(1),F(2,5),F(6,5))
        # Eliminate the repeated second outgoing vertical before enclosure.
        K32=intersect(r3['K']*r2['K'],square(r2['A'])*r3['W']/(r1['v']*r1['v']*r1['v']))
        KR=intersect(r3['K']*r2['R'],3*square(n2)*square(r2['A'])*r3['W']/(r2['B']*r2['B']*r2['B']))
        J32=r3['K']*r2['J']+r3['J']*r2['A']
        M2=r2['J']*r1['A']-r2['K']*r1['C']
        L2=r2['K']+r2['J']*r1['T']+1
        M=intersect(r3['K']*M2+r3['J']*r2['A']*r1['A'],r1['A']*J32-K32*r1['C'])
        L=intersect(r3['K']*L2+r3['J']*(r2['A']*r1['T']+r2['T']),K32+J32*r1['T']+r3['K']+r3['J']*r2['T'])
        constant=3*J32*r2['glass']+KR+3*r3['J']*r3['glass']+r3['R']
        offset=6*x/(1-square(x)).sqrt()+3*r1['glass']
        lower=50-5*max(abs(M.lower),abs(M.upper))+(M*offset).lower+(2 if L.lower>=0 else 15)*L.lower+constant.lower
        return dict(kind='positive_derivative' if lower>0 else 'unresolved',scaled_derivative_lower=lower)
    except base.Nonphysical as error:
        return dict(kind='nonphysical',reason=str(error))


def foundations(record,bits=128):
    p2=second.certify_record(record,axis=0,epsilon=F(1,6),bits=bits)
    p3=terminal.derive(record,bits=bits)
    if p2['status']!='all_axis_ports_proved' or p2['sample_count']!=200:
        raise ValueError('All200 actual X second-root margins required')
    ports=[p for p in p3['ports'] if p['axis']==0]
    if len(ports)!=200 or any(p['normal_exit_root_lower']!=F(2,5) for p in ports):
        raise ValueError('All200 actual X terminal-root margins required')
    hashes=dict(p2['source_hashes']);hashes.update(p3['source_hashes'])
    for path in (Path(__file__),Path(base.__file__)):
        hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(source_hashes=hashes,second_margin_binding=second.fc.digest(p2),
        terminal_margin_binding=terminal.digest(p3),record_binding=terminal.digest(record),
        actual_axis=0,qualified_samples=list(range(200)),normal_root_closed_lowers=['0','1/6','2/5'],
        scope='Comparable actual compatible X-record traces and their coordinatewise ordered physical paths',
        unrestricted_native_monotonicity_proved=False,flattening_path_claimed=False)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--nodes',type=int,default=20000);ap.add_argument('--bits',type=int,default=96)
    args=ap.parse_args()
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    binding=foundations(record)
    start=time.perf_counter();old=base.enclosure;base.enclosure=enclosure
    try:report=base.probe(bits=args.bits,node_limit=args.nodes)
    finally:base.enclosure=old
    for name,digest in binding['source_hashes'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError('Source changed during probe')
    result=dict(status='conditional_X_order_kernel_probe',**binding,probe=report,
        wall_seconds=time.perf_counter()-start,complete_certificate_emitted=False,
        temporal_order_disjunction_proved=False,global_recovery_proved=False)
    Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
