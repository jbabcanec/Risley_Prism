"""Create isolated v5 copies; never alter existing first-upper proof sources."""
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]


def write(path,text):
    if path.exists():raise FileExistsError(path)
    path.write_text(text)


s=(BASE/'spectral/first_face_output_upper_v4.py').read_text()
s=s.replace('Versioned first-face upper kernel with exact affine geometry contraction.','Versioned first-face upper kernel with ray-dependent screen elimination.')
s=s.replace("proof['geometry_contraction_passes']=2","proof['geometry_contraction_passes']=2\n    proof['ray_dependent_screen_elimination']=True")
s=s.replace('cap=F(1024)','cap=F(512)')
mark="        return dict(kind='proved_upper' if best<=cap else 'unresolved',derivative_upper=best,"
insert="""        route='constant_affine_output_dual'
        if c.lower>0 or c.upper<0:
            rho=factor/c
            CQ=fM-rho*a;CJ=fJ32-rho*r3['A']*r2['A'];C3=fJ3-rho*r3['A']
            gap_coeff=fK32+CJ*r1['T']+fK3+C3*r2['T']
            remainder=CQ*offset+3*CJ*r2['glass']+3*C3*r3['glass']+fKR+fR3
            eliminated=(CQ*geometry[0]+gap_coeff*geometry[1]+remainder+rho*target_output).upper
            if eliminated<best:best,chosen,route=eliminated,None,'ray_dependent_screen_elimination'
"""
assert s.count(mark)==1;s=s.replace(mark,insert+mark)
s=s.replace('cap=cap,contracted_geometry=','cap=cap,bound_route=route,contracted_geometry=')
s=s.replace('first_face_output_upper_bounded_cover_probe.v4','first_face_output_upper_bounded_cover_probe.v5').replace('first_face_output_upper_v4_probe.json','first_face_output_upper_v5_probe.json')
write(BASE/'spectral/first_face_output_upper_v5.py',s)
s=(BASE/'ibex/first_face_upper_v4_ibex.cpp').read_text().replace('FIRST_FACE_UPPER_V4','FIRST_FACE_UPPER_V5')
mark=' return {best<=1024?1:0,best,chosen};'
insert=""" if(c.lb()>0||c.ub()<0){
  I rho=factor/c,CQ=fM-rho*a,CJ=fJ32-rho*r3.A*r2.A,C3=fJ3-rho*r3.A;
  I gap=fK32+CJ*r1.T+fK3+C3*r2.T;
  I remainder=CQ*offset+3*CJ*r2.glass+3*C3*r3.glass+fKR+fR3;
  I eliminated=CQ*geometry[0]+gap*geometry[1]+remainder+rho*I(-output_radius,output_radius);
  if(!eliminated.is_empty()&&std::isfinite(eliminated.ub())&&eliminated.ub()<best){best=eliminated.ub();chosen=0;}
 }
"""
assert s.count(mark)==1;s=s.replace(mark,insert+' return {best<=512?1:0,best,chosen};')
write(BASE/'ibex/first_face_upper_v5_ibex.cpp',s)
s=(BASE/'ibex/first_face_upper_v4_prepare.py').read_text().replace('first1024','first512').replace('first_face_output_upper_v4','first_face_output_upper_v5').replace('first_face_upper_v4','first_face_upper_v5').replace('FIRST_FACE_UPPER_V4','FIRST_FACE_UPPER_V5').replace('derivative_cap=1024','derivative_cap=512')
write(BASE/'ibex/first_face_upper_v5_prepare.py',s)
s=(BASE/'ibex/first_face_upper_v4_certificate.py').read_text().replace('v4 geometry-contracted','v5 screen-eliminated').replace('first_face_output_upper_v4','first_face_output_upper_v5').replace('first_face_upper_v4','first_face_upper_v5').replace('FIRST_FACE_UPPER_V4','FIRST_FACE_UPPER_V5').replace('exact_first_face_output_strip_upper.v3','exact_first_face_output_strip_upper.v4')
write(BASE/'ibex/first_face_upper_v5_certificate.py',s)
s=(BASE/'ibex/first_face_upper_v4_run.py').read_text().replace('first_face_upper_v4','first_face_upper_v5')
write(BASE/'ibex/first_face_upper_v5_run.py',s)
