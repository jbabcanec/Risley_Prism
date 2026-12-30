"""Create isolated v6 incoming-ray contracted first-upper sources."""
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]


def write(path,text):
    if path.exists():raise FileExistsError(path)
    path.write_text(text)


s=(BASE/'spectral/first_face_output_upper_v5.py').read_text()
s=s.replace('Versioned first-face upper kernel with ray-dependent screen elimination.','Versioned first-face upper kernel with exact inverse first-ray contraction.')
s=s.replace('import first_face_output_upper_v3 as old','import first_face_output_upper_v3 as old\nimport upstream_position_correlation_v2 as upstream\nfrom native_direction_caps import digest')
mark="    proof['ray_dependent_screen_elimination']=True"
insert="""    correlated=upstream.derive(record)
    if correlated['original_prior']!=proof['original_prior'] or correlated['output_strip_abs_upper']!=proof['output_radius']:
        raise ValueError('Inverse first-ray proof uses another prior/output strip')
    proof['source_hashes'].update(correlated['source_hashes'])
    proof['inverse_first_ray_binding']=digest(correlated)
    proof['inverse_first_ray_contracted_before_stage_enclosures']=True
"""
assert s.count(mark)==1;s=s.replace(mark,mark+'\n'+insert)
mark="    try:\n        r1=old.stage(x,u1,n1,F(3,10),F(41,40),F(3,5))"
insert="""    try:
        first=upstream.details(u1)
        x=intersect(x,first['incoming_beam_sine'])
        u1=intersect(u1,first['outgoing_first_ray'])
        r1=old.stage(x,u1,n1,F(3,10),F(41,40),F(3,5))"""
assert s.count(mark)==1;s=s.replace(mark,insert)
s=s.replace('first_face_output_upper_bounded_cover_probe.v5','first_face_output_upper_bounded_cover_probe.v6').replace('first_face_output_upper_v5_probe.json','first_face_output_upper_v6_probe.json')
write(BASE/'spectral/first_face_output_upper_v6.py',s)
s=(BASE/'ibex/first_face_upper_v5_ibex.cpp').read_text().replace('FIRST_FACE_UPPER_V5','FIRST_FACE_UPPER_V6')
mark='struct Result{int kind;double upper,lambda;};'
insert="""// The outward comparison face may exceed18deg by rounding. Check its
// whole expanded inverse cube explicitly before using monotonic endpoints.
I inverse_first_beam(I outgoing){
 I S(face_s),C=root(1-sqr(S)),U(.8),nlo(1.3),nhi(1.8);
 I elo=C*root(1-sqr(U))-S*U,Dlo=root(sqr(nlo)-1),Blo=C*Dlo-S;
 if(!(elo.lb()>.32&&Dlo.lb()>.83&&Blo.lb()>.4785))throw std::runtime_error("inverse first-ray comparison cube");
 auto endpoint=[&](double u,double sign){I s=I(sign)*S,v=root(1-sqr(I(u))),q=C*I(u)+s*v;
  I D=root(sqr(nhi)-sqr(q));return C*q-s*D;};
 I lo=endpoint(outgoing.lb(),1),hi=endpoint(outgoing.ub(),-1);
 return I(lo.lb(),hi.ub());
}
"""
assert s.count(mark)==1;s=s.replace(mark,insert+mark)
mark=' I x=b[0],n1=b[4],n2=b[5],n3=b[6];\n Stage r1=stage(x,b[1],n1'
insert=' I x=b[0],n1=b[4],n2=b[5],n3=b[6];\n I u1=meet(b[1],I(-.8,.8));x=meet(x,inverse_first_beam(u1));\n Stage r1=stage(x,u1,n1'
assert s.count(mark)==1;s=s.replace(mark,insert).replace('Stage r2=stage(b[1],b[2],n2','Stage r2=stage(u1,b[2],n2')
write(BASE/'ibex/first_face_upper_v6_ibex.cpp',s)
for name in ('prepare','run','certificate'):
    s=(BASE/f'ibex/first_face_upper_v5_{name}.py').read_text().replace('first_face_output_upper_v5','first_face_output_upper_v6').replace('first_face_upper_v5','first_face_upper_v6').replace('FIRST_FACE_UPPER_V5','FIRST_FACE_UPPER_V6')
    if name=='certificate':s=s.replace('exact_first_face_output_strip_upper.v4','exact_first_face_output_strip_upper.v5').replace('v5 screen-eliminated','v6 inverse-ray-contracted')
    write(BASE/f'ibex/first_face_upper_v6_{name}.py',s)
