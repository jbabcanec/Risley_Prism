"""Exact screen-elimination algebra and independent first-partial controls."""
from pathlib import Path
from fractions import Fraction as F
import hashlib,json,sys,time
import sympy as sp
import first_face_output_upper_v5 as old
import first_face_output_upper_v6 as new
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'algebra'))
from check_later_partial_upper_v2 import differentiated_forward
from native_direction_caps import plain


def main():
    start=time.monotonic()
    fM,fJ32,fJ3,fK32,fK3,fKR,fR3,offset,A2,A3,T1,T2,g2,g3,a,c,fac,source,gap,d,Y=sp.symbols('fM fJ32 fJ3 fK32 fK3 fKR fR3 offset A2 A3 T1 T2 g2 g3 a c fac source gap d Y')
    beta=A3*(A2*T1+T2);rho=fac/c
    W=fM*(source+offset)+(fK32+fJ32*T1+fK3+fJ3*T2)*gap+fac*d+3*fJ32*g2+3*fJ3*g3+fKR+fR3
    output=a*(source+offset)+beta*gap+c*d+3*A3*A2*g2+3*A3*g3
    CQ=fM-rho*a;CJ=fJ32-rho*A3*A2;C3=fJ3-rho*A3
    eliminated=CQ*(source+offset)+(fK32+CJ*T1+fK3+C3*T2)*gap+3*CJ*g2+3*C3*g3+fKR+fR3+rho*Y
    assert sp.cancel((W-eliminated).subs(Y,output))==0
    data=HERE.parent/'algebra/later_partial_upper_v2_controls.json';points=json.loads(data.read_text())['rows']
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text());R=max(abs(F(row[0])) for row in record['positions'])+F(record['eta'])
    I=new.DyadicContext(192).interval;domain=new.rays.domain(96);counts={};improved=0;checked=0
    for row in points:
        z=list(map(F,row['air_point']));geometry=tuple(map(F,row['geometry']));indices=[I(v) for v in z[4:]]
        stages=[old.old.stage(I(z[j]),I(z[j+1]),indices[j],e,G,v) for j,(e,G,v) in enumerate(zip((F(3,10),F(1,6),F(2,5)),(F(41,40),F(16,15),F(6,5)),(F(3,5),F(7,25),F(7,20))))]
        actual=differentiated_forward(I(z[0]),[r['s'] for r in stages],indices,geometry,0)
        box=tuple((max(a,x-F(1,100000)),min(b,x+F(1,100000))) for x,(a,b) in zip(z,domain))
        prior=old.enclosure(box,R,96,F(512));fresh=new.enclosure(box,R,96,F(512))
        assert fresh['kind'] in ('proved_upper','unresolved') and fresh['derivative_upper']>=actual.d.upper
        assert fresh['derivative_upper']<=prior['derivative_upper']
        improved+=fresh['derivative_upper']<prior['derivative_upper'];checked+=1
        counts[fresh['bound_route']]=counts.get(fresh['bound_route'],0)+1
    # A box containing T3=0 must retain the old route without division.
    point=(F(0),F(1,10),F(1,10),F(0),F(3,2),F(3,2),F(3,2))
    box=tuple((max(a,x-F(1,100000)),min(b,x+F(1,100000))) for x,(a,b) in zip(point,domain))
    prior=old.enclosure(box,R,96,F(512));fresh=new.enclosure(box,R,96,F(512))
    assert fresh['bound_route']=='constant_affine_output_dual' and fresh['derivative_upper']==prior['derivative_upper']
    report=dict(status='PASS_FIRST_V6_INVERSE_RAY_AND_SCREEN_ELIMINATION',exact_symbolic_identity_remainder='0',
        independent_first_partial_box_controls=checked,strictly_improved_boxes=improved,selected_routes=counts,
        terminal_slope_zero_interval_skips_division=True,
        cpp_delta='Same ray-dependent interval identity, finite bound minimum,512 target; exact Python replay remains required',
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(new.__file__),Path(old.__file__),HERE.parent/'ibex/first_face_upper_v6_ibex.cpp',HERE.parent/'ibex/first_face_upper_v6_certificate.py')},
        independent_point_controls_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),seconds=time.monotonic()-start,
        complete_partial_upper_proved_here=False,global_recovery_proved=False)
    out=HERE/'first_face_output_upper_v6_controls.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(plain(report),indent=2)+'\n');print(json.dumps(plain(report)),flush=True)


if __name__=='__main__':main()
