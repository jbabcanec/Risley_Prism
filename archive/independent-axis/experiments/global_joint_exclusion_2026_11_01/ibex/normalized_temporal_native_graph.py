"""Normalized optical DAG with shared affine geometry and exact temporal rotors.

The gain form P'=A*(P+3*x/B)+d*u/v and positive normal gap remove
two exact cancellations before interval/linear relaxation. This is an outer
necessary graph, not a recovery certificate. No candidate is used to bound a
native coordinate; it appears only in the .001 target header.

Redundant exact affine equations keep source, gap and screen distance shared
across observations. Positive gain floors are used only at qualified ports;
normal-gap bounds use the already proved root floor for each actual port.
Cosine/sine addition also expresses each projected face as a rotation of its
unknown time-zero face. These necessary equations preserve every native
parameter and expose common amplitudes/phases to the interval/linear engine.
"""
from fractions import Fraction as F
from pathlib import Path
import argparse, hashlib, json, math, os, sys

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[2]
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
if sys.version_info[:2]==(3,12):sys.path.insert(0,str(ROOT/'.codex-deps'))
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(HERE.parent/'algebra'))
sys.path.insert(0,str(ROOT/'experiments/global_exclusion_continue_2026_11_01/dreal'))
import native_smt as original
import terminal_exit_margin as terminal
import qualified_order_ports as qualified
import native_stage_gain_caps as gains
import pointwise_gain_lowers as gain_lower
from risley_lattice.exact_prior import export_prior,NATIVE_NAMES
from risley_lattice.validated_arithmetic import DyadicContext
from risley_lattice.algebraic_graph import Polynomial as P


def plain(value):
    if isinstance(value,F):return str(value)
    if isinstance(value,dict):return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [plain(v) for v in value]
    return value


def digest(value):return hashlib.sha256(json.dumps(plain(value),sort_keys=True,separators=(',',':')).encode()).hexdigest()
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def down(q):
    q=F(q);v=float(q);return math.nextafter(v,-math.inf) if F(v)>q else v
def up(q):
    q=F(q);v=float(q);return math.nextafter(v,math.inf) if F(v)<q else v


def identities():
    """Explicit polynomial ideal identities; every remainder is exactly zero."""
    s,c,x,B,n,E,p=P.variable(0),P.variable(1),P.variable(2),P.variable(3),P.variable(4),P.variable(5),P.variable(6)
    face=c*c+s*s-1;glass=B*B+x*x-n*n
    q=c*x+s*B;D=c*B-s*x;u=c*q-s*E;v=s*q+c*E
    root=E*E+q*q-1
    checks={
      'normal_rotation':D*D+q*q-n*n-face*(B*B+x*x)-glass,
      'horizontal_gap':u-(x+s*(D-E))-x*face,
      'vertical_gap':v-(B-c*(D-E))-B*face,
      'outgoing_unit':u*u+v*v-1-face*(q*q+E*E)-root,
      'normal_reconstruction':c*v-s*u-E-E*face,
      'positive_gap_rationalization':D*D-E*E-(n*n-1)-face*(B*B+x*x)-glass+root,
      'position_gain_numerator':(B*p+3*x)*(c*v-s*u)-(B*p+3*x)*E-(B*p+3*x)*E*face,
    }
    a1,a2,a3,g1,g2,g3,t0,t1,t2,t3,source,gap,d=[P.variable(j) for j in range(7,20)]
    p0=source+6*t0;p1=a1*(p0+3*g1)+gap*t1;p2=a2*(p1+3*g2)+gap*t2
    p3=a3*(p2+3*g3)+d*t3
    affine=a1*a2*a3*source+a3*(a2*t1+t2)*gap+t3*d+a1*a2*a3*(6*t0+3*g1)+3*a3*(a2*g2+g3)
    checks['shared_affine_geometry_expansion']=p3-affine
    if any(poly.terms for poly in checks.values()):raise ArithmeticError('Normalized optical identity failed')
    return dict(exact_polynomial_identities={name:poly.export() for name,poly in checks.items()},
        hypotheses=['c^2+s^2=1','B^2+x^2=n^2','E^2+q^2=1'],
        native_projection='s=sin(ax)*cos(theta) or sin(ax)*sin(theta); c=sqrt(1-s^2)>0',
        original_normalization='tan(ax)/sqrt(1+tan(ax)^2)=sin(ax), because cos(ax)>0',
        beam_normalization='tan(beta)/sqrt(1+tan(beta)^2)=sin(beta), because cos(beta)>0',
        branch='B,D,E,v positive at every physical point; w=(n^2-1)/(D+E)=D-E>0',
        position_identity='Pout=B*E/(v*D)*(Pin+3*x/B)+distance*u/v',
        travel_sign_assumption=False)


def foundations(record):
    prior=tuple(tuple(F(*p) for p in row['native_interval']) for row in export_prior()['coordinates'])
    terminal.validate_record(record,prior)
    directory=HERE.parent/'algebra'
    tc=json.loads((directory/'terminal_exit_certificate.json').read_text())
    qc=json.loads((directory/'qualified_order_ports_certificate.json').read_text())
    gp=gains.derive()
    gl=gain_lower.derive(record)
    if gl['original_prior']!=prior:raise ValueError('Positive gain proof has different native priors')
    radius=gl['output_strip_abs_upper'];eta=F(record['eta'])
    for row in qc['axis_qualifications']:
        if any(abs(F(record['positions'][k][row['axis']]))+eta>radius for k in row['qualified_samples']):
            raise ValueError('A qualified port lies outside the positive gain proof strip')
    if not terminal.verify(record,tc) or not qualified.verify(record,qc):raise ValueError('Actual-port foundations changed')
    ctx=DyadicContext(128);I=ctx.interval
    S,C=ctx.sincos_turns(F(18,360));X,_=ctx.sincos_turns(F(25,360))
    # D>0 on the entire enlarged native scalar cube; D^2=n^2-q^2
    # then supplies D>=sqrt(n^2-1) for physical q. No transmission is
    # inferred for a nonphysical native point.
    nlo=min(a for a,b in prior[9:12]);nhi=max(b for a,b in prior[9:12])
    if not (S.upper<F(31,100) and C.lower>F(19,20) and X.upper<F(17,40)
            and nlo*nlo-1>F(83,100)**2 and nhi<F(1801,1000)):
        raise ValueError('Original scalar prior outer bounds changed')
    Dfloor=F(19,20)*F(83,100)-F(31,100)
    if Dfloor<=0:raise ArithmeticError('Normal branch not proved positive')
    # Reflection and q_x=D/B>0,q_phi=D>0 put |q1| at positive
    # beam/face endpoints; at those endpoints q increases with n.
    q1=C*I(X.upper)+S*(I(nhi*nhi-X.upper*X.upper)).sqrt()
    # C above is the exact cos18 interval, corresponding to S=sin18.
    if q1.upper*q1.upper>=1-F(3,10)**2:raise ArithmeticError('First exit-root floor failed')
    sources=dict(tc['source_hashes']);sources.update(qc['source_hashes']);sources.update(gp['source_hashes']);sources.update(gl['source_hashes'])
    paths=[Path(__file__),Path(original.__file__),ROOT/'risley_lattice/algebraic_graph.py',
        ROOT/'risley_lattice/exact_prior.py',ROOT/'risley_lattice/validated_arithmetic.py',
        ROOT/'risley_lattice/exact_native_accuracy.py',
        ROOT/'risley_lattice/optical_margin_sharpening_2026_09_27.py',
        ROOT/'risley_lattice/output_transmission_refinement_2026_09_27.py']
    sources.update({str(p.relative_to(ROOT)):sha(p) for p in paths})
    return dict(prior=prior,identities=identities(),source_hashes=sources,
        terminal_certificate_sha256=sha(directory/'terminal_exit_certificate.json'),
        qualification_certificate_sha256=sha(directory/'qualified_order_ports_certificate.json'),
        gains_binding=digest(gp),gain_caps=tuple(F(v) for v in gp['gain_closed_uppers']),
        qualified_gain_lower_binding=digest(gl),qualified_gain_lowers=tuple(F(v) for v in gl['lower_gain_bounds']),
        qualified_gain_output_radius=gl['output_strip_abs_upper'],
        temporal_rotor_identity='s_x(k)=s_x(0)*cos(delta)-s_y(0)*sin(delta); s_y(k)=s_x(0)*sin(delta)+s_y(0)*cos(delta)',
        temporal_rotor_delta='2*pi*N_i*k/20',
        temporal_rotor_scope='Exact trigonometric addition for all original speeds, phases and wedges; no fitted constants',
        qualified_samples=tuple(tuple(r['qualified_samples']) for r in qc['axis_qualifications']),
        terminal_root_floors=tuple(F(v) for v in terminal.CAPS),
        qualified_root_floors=tuple(F(v) for v in qc['normal_root_closed_lowers']),
        qualified_horizontal_caps=tuple(F(v) for v in qc['outgoing_abs_caps']),
        qualified_vertical_floors=tuple(F(v) for v in qc['outgoing_vertical_lowers']),
        first_normal_root_floor=F(3,10),first_q_upper=q1.upper,
        positive_D_enlarged_cube_lower=Dfloor,record_binding=digest(record))


def build(record,candidate,indices=None):
    f=foundations(record);prior=f['prior'];candidate=tuple(F(v) for v in candidate)
    if len(candidate)!=18 or any(not lo<=v<=hi for v,(lo,hi) in zip(candidate,prior)):
        raise ValueError('Candidate outside original native prior')
    indices=tuple(range(len(record['positions']))) if indices is None else tuple(indices)
    if not indices or len(set(indices))!=len(indices) or any(type(k) is not int or not 0<=k<len(record['positions']) for k in indices):
        raise ValueError('Distinct actual sample indices required')
    g=original.DAG();(pilo,pihi),_=original.pi_enclosure(80)
    scale=1<<82;degree=(F((pilo/F(180)*scale).__floor__(),scale),F((pihi/F(180)*scale).__ceil__(),scale))
    def bound(name,lo,hi,reason):return g.bound(name,lo,hi,reason)
    def zero(name,reason):return bound(name,0,0,reason)
    def root(name,lo,hi,label):return bound(g.positive_root(name,label),lo,hi,label)
    def square(name):return g.square(name)
    wedge=[];phase0=[];n2=[]
    for j in range(3):
        angle=g.mul(NATIVE_NAMES[3+j],'degree_aux')
        wedge.append(bound(g.op('sin',angle),-F(31,100),F(31,100),'sin18_outer'))
        phase0.append(g.mul(NATIVE_NAMES[6+j],'degree_aux'));n2.append(square(NATIVE_NAMES[9+j]))
    anchors=[]
    for j in range(3):
        co0=g.op('cos',phase0[j]);si0=g.op('sin',phase0[j])
        zero(g.sub(g.add(square(co0),square(si0)),'1'),'anchor_rotor_unit_circle')
        anchors.append((g.mul(wedge[j],co0),g.mul(wedge[j],si0)))
    beams=[]
    for axis in (0,1):
        angle=g.mul(NATIVE_NAMES[14+axis],'degree_aux')
        x=bound(g.op('sin',angle),-F(17,40),F(17,40),'sin25_outer')
        v=root(g.sub('1',square(x)),F(9,10),1,f'beam{axis}:vertical')
        T=bound(g.div(x,v),-F(1,2),F(1,2),'tan25_outer')
        P0=bound(g.add(NATIVE_NAMES[16+axis],g.mul('6',T)),-8,8,'initial_position')
        beams.append((x,P0,T))
    outputs={};stage_bindings=[];rotor_bindings=[]
    for k in indices:
        rotors=[]
        for j in range(3):
            angle=g.add(g.mul('pi_aux',NATIVE_NAMES[j],original.rational(F(k,10))),phase0[j])
            co=g.op('cos',angle);si=g.op('sin',angle)
            zero(g.sub(g.add(square(co),square(si)),'1'),'rotor_unit_circle')
            sx,sy=g.mul(wedge[j],co),g.mul(wedge[j],si)
            rotors.append((sx,sy))
            zero(g.sub(g.add(square(sx),square(sy)),square(wedge[j])),'constant_projected_face_amplitude')
            delta=g.mul('pi_aux',NATIVE_NAMES[j],original.rational(F(k,10)))
            cd,sd=g.op('cos',delta),g.op('sin',delta)
            x0,y0=anchors[j]
            zero(g.sub(sx,g.sub(g.mul(x0,cd),g.mul(y0,sd))),'exact_temporal_rotor_x')
            zero(g.sub(sy,g.add(g.mul(x0,sd),g.mul(y0,cd))),'exact_temporal_rotor_y')
            rotor_bindings.append(dict(sample=k,prism=j,phase=angle,cosine=co,sine=si,
                projected_x=sx,projected_y=sy,anchor_x=x0,anchor_y=y0,delta=delta,delta_cosine=cd,delta_sine=sd))
        out=[]
        for axis in (0,1):
            x,pos,T0=beams[axis];position_cap=F(8);affine_stages=[]
            is_qualified=k in f['qualified_samples'][axis]
            for j in range(3):
                label=f'axis{axis}:sample{k}:prism{j}';s=bound(rotors[j][axis],-F(31,100),F(31,100),'projected_face')
                c=root(g.sub('1',square(s)),F(19,20),1,label+':face_cosine')
                B=root(g.sub(n2[j],square(x)),F(83,100),F(1801,1000),label+':entry')
                q=bound(g.add(g.mul(c,x),g.mul(s,B)),-1,1,'physical_normal_tangent')
                D=bound(g.sub(g.mul(c,B),g.mul(s,x)),F(83,100),F(1801,1000),'positive_normal_D')
                ef=f['first_normal_root_floor'] if j==0 else f['terminal_root_floors'][axis] if j==2 else F(0)
                if is_qualified:ef=max(ef,f['qualified_root_floors'][j])
                E=root(g.sub('1',square(q)),ef,1,label+':exit')
                # D-E=sqrt(n^2-1+E^2)-E increases in n and decreases in E.
                gap_upper=DyadicContext(128).interval(prior[9+j][1]**2-1+ef*ef).sqrt().upper-ef
                w=bound(g.div(g.sub(n2[j],'1'),g.add(D,E)),prior[9+j][0]-1,gap_upper,'positive_gap_from_native_index_and_normal_root')
                zero(g.sub(g.sub(D,E),w),'normal_gap_identity')
                ucap=(F(4,5),F(124,125),original.OUTER_U_ABS[2])[j]
                vf=(F(3,5),F(1,8),original.OUTER_T_LOWER[2])[j]
                if is_qualified:ucap=min(ucap,f['qualified_horizontal_caps'][j]);vf=max(vf,f['qualified_vertical_floors'][j])
                u=bound(g.add(x,g.mul(s,w)),-ucap,ucap,'outgoing_horizontal')
                v=bound(g.add(g.mul(s,q),g.mul(c,E)),vf,1,'outgoing_forward_vertical')
                zero(g.sub(v,g.sub(B,g.mul(c,w))),'vertical_gap_identity')
                zero(g.sub(g.add(square(u),square(v)),'1'),'outgoing_unit_circle')
                zero(g.sub(g.add(square(D),square(q)),n2[j]),'normal_rotation_identity')
                gain_floor=f['qualified_gain_lowers'][j] if is_qualified else F(0)
                gain=bound(g.div(g.mul(B,E),g.mul(v,D)),gain_floor,f['gain_caps'][j],'proved_stage_transfer_gain')
                glass=bound(g.div(x,B),-original.OUTER_GLASS_SLOPE[j],original.OUTER_GLASS_SLOPE[j],'glass_slope_outer')
                T=bound(g.div(u,v),-original.OUTER_SLOPE_CAP[j],original.OUTER_SLOPE_CAP[j],'air_slope_outer')
                affine_stages.append((gain,glass,T))
                distance='d_W' if j==2 else 'gap'
                position_cap=f['gain_caps'][j]*(position_cap+3*original.OUTER_GLASS_SLOPE[j])+(200 if j==2 else 15)*original.OUTER_SLOPE_CAP[j]
                pos=bound(g.add(g.mul(gain,g.add(pos,g.mul('3',glass))),g.mul(distance,T)),-position_cap,position_cap,'normalized_transfer_position')
                stage_bindings.append(dict(sample=k,axis=axis,prism=j,qualified=is_qualified,
                    s=s,c=c,x=x,B=B,q=q,D=D,E=E,w=w,u=u,v=v,gain=gain,position=pos,
                    E_floor=ef,u_cap=ucap,v_floor=vf,gain_floor=gain_floor,normal_gap_upper=gap_upper,
                    glass=glass,slope=T))
                x=u
            y=F(record['positions'][k][axis]);eta=F(record['eta'])
            bound(pos,y-eta,y+eta,'actual_observation_band')
            (A1,g1,T1),(A2,g2,T2),(A3,g3,T3)=affine_stages
            a=g.mul(A1,A2,A3);b=g.mul(A3,g.add(g.mul(A2,T1),T2))
            offset=g.add(g.mul(a,g.add(g.mul('6',T0),g.mul('3',g1))),
                         g.mul('3',A3,g.add(g.mul(A2,g2),g3)))
            affine=g.add(g.mul(a,NATIVE_NAMES[16+axis]),g.mul(b,'gap'),g.mul(T3,'d_W'),offset)
            zero(g.sub(pos,affine),'exact_shared_affine_geometry_identity')
            bound(affine,y-eta,y+eta,'actual_observation_affine_band');out.append(pos)
        outputs[k]=out
    enclosures=original.node_enclosures(g,prior,(pilo,pihi),degree)
    return dict(definitions=g.rows,node_enclosures=enclosures,outputs=outputs,
        pi_enclosure=(pilo,pihi),degree_enclosure=degree,foundations=f,
        stage_bindings=stage_bindings,rotor_bindings=rotor_bindings,indices=indices,
        candidate=candidate,record_binding=digest(record))


def render(query):
    lines=['RISLEY_IBEX_DAG_V1','18'];ids={name:i for i,name in enumerate(NATIVE_NAMES)}
    for j,(name,(lo,hi)) in enumerate(zip(NATIVE_NAMES,query['foundations']['prior'])):
        c=query['candidate'][j];tau=F(1,1000)
        lines.append(' '.join(('P',name,down(lo).hex(),up(hi).hex(),float(c).hex(),up(c-tau).hex(),down(c+tau).hex())))
    constants=[]
    def constant(name,lo,hi):
        i=18+len(constants);ids[name]=i;constants.append((i,down(lo),up(hi)))
    for name,key in (('pi_aux','pi_enclosure'),('degree_aux','degree_enclosure')):constant(name,*query[key])
    for row in query['definitions']:
        for name in row['children']:
            if name not in ids and not name.startswith('e'):
                v=-F(name[3:-1]) if name.startswith('(- ') else F(name);constant(name,v,v)
    lines.append('CONSTANTS '+str(len(constants)))
    lines.extend(' '.join(('C',str(i),lo.hex(),hi.hex())) for i,lo,hi in constants)
    first=18+len(constants)
    for j,row in enumerate(query['definitions']):ids[row['name']]=first+j
    bounds={row['name']:row for row in query['node_enclosures']};lines.append('NODES '+str(len(query['definitions'])))
    for row in query['definitions']:
        b=bounds[row['name']]
        lines.append(' '.join(('N',str(ids[row['name']]),row['op'],str(len(row['children'])),
            *(str(ids[c]) for c in row['children']),down(b['lower']).hex(),up(b['upper']).hex())))
    outputs=[ids[v] for p in query['outputs'].values() for v in p]
    lines.append('OUTPUTS '+str(len(outputs))+' '+' '.join(map(str,outputs)))
    return '\n'.join(lines)+'\n'


def export(indices,path):
    discovery=ROOT/'experiments/global_recovery_2026_11_01/discovery'
    record=json.loads((discovery/'record.json').read_text())
    candidate=json.loads((discovery/'candidate.json').read_text())['result']['parameters']
    query=build(record,candidate,indices);text=render(query)
    metadata=dict(schema='risley.normalized_temporal_native_DAG.v3',record_sha256=sha(discovery/'record.json'),
        candidate_sha256=sha(discovery/'candidate.json'),source_hashes=query['foundations']['source_hashes'],
        graph_sha256=hashlib.sha256(text.encode()).hexdigest(),indices=list(query['indices']),
        native_unknowns=18,original_prior_unchanged=True,exact_native_target='1/1000',
        foundations=query['foundations'],stage_bindings=query['stage_bindings'],rotor_bindings=query['rotor_bindings'],
        independent_pi_degree_outer_constants=True,nodes=len(query['definitions']),
        candidate_only_in_target_header=True,truth_read=False,global_recovery_proved=False)
    if path.exists() or path.with_suffix('.json').exists():raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf8',newline='\n')
    path.with_suffix('.json').write_text(json.dumps(plain(metadata),indent=2)+'\n')
    print(json.dumps(dict(path=str(path),nodes=metadata['nodes'],graph_sha256=metadata['graph_sha256'])))
    return metadata


def verify(path):
    """Fresh canonical rebuild, including every bound theorem and source hash."""
    try:
        metadata=json.loads(path.with_suffix('.json').read_text())
        discovery=ROOT/'experiments/global_recovery_2026_11_01/discovery'
        record=json.loads((discovery/'record.json').read_text())
        candidate=json.loads((discovery/'candidate.json').read_text())['result']['parameters']
        if metadata['schema']!='risley.normalized_temporal_native_DAG.v3':return False
        if metadata['record_sha256']!=sha(discovery/'record.json') or metadata['candidate_sha256']!=sha(discovery/'candidate.json'):return False
        query=build(record,candidate,metadata['indices']);rebuilt=render(query)
        return (rebuilt.encode()==path.read_bytes()
            and metadata['graph_sha256']==hashlib.sha256(rebuilt.encode()).hexdigest()
            and metadata['source_hashes']==query['foundations']['source_hashes']
            and metadata['foundations']==plain(query['foundations'])
            and metadata['stage_bindings']==plain(query['stage_bindings'])
            and metadata['rotor_bindings']==plain(query['rotor_bindings'])
            and metadata['native_unknowns']==18 and metadata['original_prior_unchanged'] is True
            and metadata['exact_native_target']=='1/1000'
            and metadata['independent_pi_degree_outer_constants'] is True
            and metadata['nodes']==len(query['definitions'])
            and metadata['candidate_only_in_target_header'] is True
            and metadata['truth_read'] is False and metadata['global_recovery_proved'] is False)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError):return False


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--indices',default='all');ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();export(None if a.indices=='all' else tuple(map(int,a.indices.split(','))),a.output)
