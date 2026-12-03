"""Create isolated Q0-affine-coordinate first-upper proof sources."""
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]


def write(path,text):
    if path.exists():raise FileExistsError(path)
    path.write_text(text)


s=(BASE/'spectral/first_face_output_upper_v6.py').read_text()
s=s.replace('Versioned first-face upper kernel with exact inverse first-ray contraction.','Versioned first-face upper kernel using Q0=source+first-ray-offset.')
s=s.replace("proof['inverse_first_ray_contracted_before_stage_enclosures']=True","proof['inverse_first_ray_contracted_before_stage_enclosures']=True\n    proof['affine_geometry_coordinate']='Q0=source+6*T0+3*glass1; original source interval retained in Q0 enclosure'")
assert s.count("offsetY=a*offset+3*r3['A']*r2['A']*r2['glass']+3*r3['A']*r3['glass']")==1
s=s.replace("offsetY=a*offset+3*r3['A']*r2['A']*r2['glass']+3*r3['A']*r3['glass']","offsetY=3*r3['A']*r2['A']*r2['glass']+3*r3['A']*r3['glass']")
s=s.replace('geometry=[I(-5,5),I(2,15),I(50,200)]','geometry=[I(-5,5)+offset,I(2,15),I(50,200)]')
assert s.count("remainder=CQ*offset+3*CJ*r2['glass']+3*C3*r3['glass']+fKR+fR3")==2
s=s.replace("remainder=CQ*offset+3*CJ*r2['glass']+3*C3*r3['glass']+fKR+fR3","remainder=3*CJ*r2['glass']+3*C3*r3['glass']+fKR+fR3")
s=s.replace('cap=cap,bound_route=route,contracted_geometry=','cap=cap,bound_route=route,geometry_coordinates=(\'Q0\',\'gap\',\'screen\'),contracted_geometry=')
s=s.replace('first_face_output_upper_bounded_cover_probe.v6','first_face_output_upper_bounded_cover_probe.v7').replace('first_face_output_upper_v6_probe.json','first_face_output_upper_v7_probe.json')
write(BASE/'spectral/first_face_output_upper_v7.py',s)
s=(BASE/'ibex/first_face_upper_v6_ibex.cpp').read_text().replace('FIRST_FACE_UPPER_V6','FIRST_FACE_UPPER_V7')
s=s.replace('I offsetY=a*offset+3*r3.A*r2.A*r2.glass+3*r3.A*r3.glass;','I offsetY=3*r3.A*r2.A*r2.glass+3*r3.A*r3.glass;')
s=s.replace('I output=a*I(-5,5)+beta*I(2,15)+c*I(50,200)+offsetY;','I output=a*(I(-5,5)+offset)+beta*I(2,15)+c*I(50,200)+offsetY;')
s=s.replace('geometry{I(-5,5),I(2,15),I(50,200)}','geometry{I(-5,5)+offset,I(2,15),I(50,200)}')
assert s.count('I remainder=CQ*offset+3*CJ*r2.glass+3*C3*r3.glass+fKR+fR3;')==2
s=s.replace('I remainder=CQ*offset+3*CJ*r2.glass+3*C3*r3.glass+fKR+fR3;','I remainder=3*CJ*r2.glass+3*C3*r3.glass+fKR+fR3;')
write(BASE/'ibex/first_face_upper_v7_ibex.cpp',s)
for name in ('prepare','run','certificate'):
    s=(BASE/f'ibex/first_face_upper_v6_{name}.py').read_text().replace('first_face_output_upper_v6','first_face_output_upper_v7').replace('first_face_upper_v6','first_face_upper_v7').replace('FIRST_FACE_UPPER_V6','FIRST_FACE_UPPER_V7')
    if name=='certificate':s=s.replace('exact_first_face_output_strip_upper.v5','exact_first_face_output_strip_upper.v6').replace('v6 inverse-ray-contracted','v7 Q0-coordinate')
    write(BASE/f'ibex/first_face_upper_v7_{name}.py',s)
