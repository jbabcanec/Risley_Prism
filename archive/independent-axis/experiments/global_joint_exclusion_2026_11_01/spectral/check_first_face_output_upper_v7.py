"""Independent native/AD retention after the exact Q0 coordinate change."""
from pathlib import Path
from fractions import Fraction as F
import hashlib,json,sys,time
import sympy as sp
import first_face_output_upper_v6 as old
import first_face_output_upper_v7 as new
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'algebra'))
from check_later_partial_upper_v2 import differentiated_forward
from native_direction_caps import plain


def main():
    start=time.monotonic();source,offset,Q0,a,b,c,d,g,rest,M,L,K,C=sp.symbols('source offset Q0 a b c d g rest M L K C')
    assert sp.expand((a*Q0+b*g+c*d+rest).subs(Q0,source+offset)-(a*source+b*g+c*d+a*offset+rest))==0
    assert sp.expand((M*Q0+L*g+K*d+C).subs(Q0,source+offset)-(M*source+L*g+K*d+M*offset+C))==0
    path=HERE.parent/'algebra/later_partial_upper_v2_controls.json';points=json.loads(path.read_text())['rows']
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text());R=max(abs(F(row[0])) for row in record['positions'])+F(record['eta'])
    I=new.DyadicContext(192).interval;domain=new.rays.domain(96);checked=improved=0;routes={}
    for row in points:
        z=list(map(F,row['air_point']));geometry=tuple(map(F,row['geometry']));indices=[I(v) for v in z[4:]]
        stages=[old.old.stage(I(z[j]),I(z[j+1]),indices[j],e,G,v) for j,(e,G,v) in enumerate(zip((F(3,10),F(1,6),F(2,5)),(F(41,40),F(16,15),F(6,5)),(F(3,5),F(7,25),F(7,20))))]
        actual=differentiated_forward(I(z[0]),[r['s'] for r in stages],indices,geometry,0)
        box=tuple((max(a,x-F(1,100000)),min(b,x+F(1,100000))) for x,(a,b) in zip(z,domain))
        prior=old.enclosure(box,R,96,F(512));fresh=new.enclosure(box,R,96,F(512))
        assert fresh['kind'] in ('proved_upper','unresolved') and fresh['derivative_upper']>=actual.d.upper
        assert fresh['geometry_coordinates']==('Q0','gap','screen')
        actual_Q0=I(geometry[0])+6*I(z[0])/I(1-z[0]*z[0]).sqrt()+3*stages[0]['glass']
        lo,hi=fresh['contracted_geometry'][0];assert lo<=actual_Q0.lower<=actual_Q0.upper<=hi
        for j,value in enumerate(geometry[1:],1):assert fresh['contracted_geometry'][j][0]<=value<=fresh['contracted_geometry'][j][1]
        improved+=fresh['derivative_upper']<prior['derivative_upper'];checked+=1
        routes[fresh['bound_route']]=routes.get(fresh['bound_route'],0)+1
    proof=new.foundations(record)
    assert proof['affine_geometry_coordinate'].startswith('Q0=source+')
    result=dict(status='PASS_FIRST_V7_Q0_COORDINATE',exact_output_and_objective_coordinate_identities=True,
        independent_native_first_partial_box_controls=checked,actual_Q0_gap_screen_retained=checked,
        strictly_improved_vs_v6_boxes=improved,selected_routes=routes,
        full_original_source_range_mapped_into_Q0=True,no_native_source_value_fixed=True,
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(new.__file__),Path(old.__file__),HERE.parent/'ibex/first_face_upper_v7_ibex.cpp',HERE.parent/'ibex/first_face_upper_v7_certificate.py')},
        independent_point_controls_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),seconds=time.monotonic()-start,
        complete_partial_upper_proved_here=False,global_recovery_proved=False)
    out=HERE/'first_face_output_upper_v7_controls.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(plain(result),indent=2)+'\n');print(json.dumps(plain(result)),flush=True)


if __name__=='__main__':main()
