"""Export the validated native DAG for direct18-variable IBEX contraction."""
from fractions import Fraction as F
import argparse,hashlib,json,math,os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
if sys.version_info[:2]==(3,12):sys.path.insert(0,str(ROOT/'.codex-deps'))
sys.path.insert(0,str(ROOT/'experiments/global_exclusion_continue_2026_11_01/dreal'))
from native_smt import build_query,NATIVE_NAMES,rational
from risley_lattice.exact_prior import export_prior


def down(q):
    q=F(q);v=float(q)
    return math.nextafter(v,-math.inf) if F(v)>q else v
def up(q):
    q=F(q);v=float(q)
    return math.nextafter(v,math.inf) if F(v)<q else v
def parsed(name):return -F(name[3:-1]) if name.startswith('(- ') else F(name)

def check_record_binding(query,record):
    binding=query['input_binding']
    if any(binding[key]!=record[key] for key in ('model','clock')) or F(*binding['eta'])!=F(record['eta']):
        raise ValueError('Query and certificate observation contract differ')
    expected=[]
    for k in query['outputs']:
        expected.append([k,[[F(v).numerator,F(v).denominator] for v in record['positions'][k]]])
    if binding['observations']!=expected:raise ValueError('Query and certificate observations differ')


def joint_constraints(query):
    """Replay the prior-wide theorem and bind its normalized optical nodes."""
    source=ROOT/'experiments/global_joint_exclusion_2026_11_01/algebra'
    sys.path.insert(0,str(source))
    from joint_axis_bounds import replay
    path=source/'joint_bound_certificate.json';report=json.loads(path.read_text())
    for name,digest in report['source_hashes'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Changed joint-cut proof source: '+name)
    if not replay(report['certificate']):raise ValueError('Joint-cut exact replay failed')
    cap=F(report['certificate']['first_outgoing_joint_squared_upper'])
    gamma=F(report['certificate']['second_normalized_exit_root_squared_sum_lower'])
    rows=query['definitions'];by_name={row['name']:row for row in rows}
    bounds={row['name']:row for row in query['node_enclosures']}
    cache={(row['op'],tuple(row['children'])):row['name'] for row in rows}
    guards={row['label']:row for row in query['guards'] if row['label']}
    def node(op,children,lo,hi):
        key=(op,tuple(children));name=cache.get(key)
        if name is None:
            name='e'+str(len(rows));row=dict(name=name,op=op,children=tuple(children))
            rows.append(row);by_name[name]=row;cache[key]=name
            bounds[name]=dict(name=name,lower=[F(lo).numerator,F(lo).denominator],upper=[F(hi).numerator,F(hi).denominator],additional_theorem='replayed_original_prior_joint_axis_bound')
            query['node_enclosures'].append(bounds[name])
        else:
            b=bounds[name];a=max(F(*b['lower']),F(lo));z=min(F(*b['upper']),F(hi))
            if a>z:raise AssertionError('Joint cut contradicts existing node bound')
            b['lower']=[a.numerator,a.denominator];b['upper']=[z.numerator,z.denominator]
        return name
    bindings=[]
    for k in query['outputs']:
        outgoing=[];roots=[]
        for axis in range(2):
            prefix=f'axis{axis}:sample{k}:prism1'
            # Entry radicand n2² - u1² uniquely identifies the first air output.
            rad=by_name[guards[prefix+':entry:positive_radicand']['left']]
            if rad['op']!='-':raise ValueError('Entry radicand graph changed')
            sq=by_name[rad['children'][1]]
            if sq['op']!='*' or sq['children'][0]!=sq['children'][1]:raise ValueError('Incoming square graph changed')
            outgoing.append(sq['children'][0])
            e=guards[prefix+':exit:positive_root']['left']
            if by_name[e]['op']!='sqrt':raise ValueError('Exit root graph changed')
            roots.append(e)
        sx=[node('*',(u,u),0,1) for u in outgoing]
        se=[node('*',(e,e),0,1) for e in roots]
        first=node('+',sx,0,cap);second=node('+',se,gamma,2)
        bindings.append(dict(sample=k,first_outgoing=outgoing,second_normalized_roots=roots,first_sum=first,second_sum=second))
    return dict(certificate_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_hashes=report['source_hashes'],
        exact_replay_passed=True,first_upper=str(cap),second_lower=str(gamma),bindings=bindings)


def normal_gap_constraints(query):
    """Retain the exact normalized Snell difference; no auxiliary unknowns."""
    source=ROOT/'experiments/global_joint_exclusion_2026_11_01/algebra/scaling_contract.json'
    report=json.loads(source.read_text())
    for name,digest in report['source_hashes'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError('Changed scaling proof source')
    if report['native_normalized']['invariant']!='w^2+2*chi*w=n^2-1':raise ValueError('Wrong normalized invariant')
    if not report['exact_scaling_controls_passed']:raise ValueError('Scaling control failed')
    rows=query['definitions'];by_name={r['name']:r for r in rows}
    bounds={r['name']:r for r in query['node_enclosures']}
    cache={(r['op'],tuple(r['children'])):r['name'] for r in rows}
    guards={r['label']:r for r in query['guards'] if r['label']}
    def node(op,children,lo,hi):
        key=(op,tuple(children));name=cache.get(key)
        if name is None:
            name='e'+str(len(rows));r=dict(name=name,op=op,children=tuple(children));rows.append(r);by_name[name]=r;cache[key]=name
            bounds[name]=dict(name=name,lower=[F(lo).numerator,F(lo).denominator],upper=[F(hi).numerator,F(hi).denominator],additional_theorem='normalized_positive_Snell_gap')
            query['node_enclosures'].append(bounds[name])
        else:
            b=bounds[name];lo=max(F(*b['lower']),F(lo));hi=min(F(*b['upper']),F(hi))
            if lo>hi:raise AssertionError('Inconsistent normal-gap bound')
            b['lower']=[lo.numerator,lo.denominator];b['upper']=[hi.numerator,hi.denominator]
        return name
    native_prior=export_prior()['coordinates'];binding=[]
    for k in query['outputs']:
        for axis in range(2):
            for prism in range(3):
                label=f'axis{axis}:sample{k}:prism{prism}'
                D=guards[label+':intersection']['left']
                E=guards[label+':exit:positive_root']['left']
                # A=(q*x+u*B)/norm is immediately under E=sqrt(1-A²).
                er=by_name[E];rad=by_name[er['children'][0]];sq=by_name[rad['children'][1]]
                if er['op']!='sqrt' or rad['op']!='-' or sq['op']!='*' or sq['children'][0]!=sq['children'][1]:raise ValueError('Exit graph shape changed')
                A=by_name[sq['children'][0]]
                if A['op']!='/':raise ValueError('Normalized tangent graph changed')
                norm=A['children'][1];glass=NATIVE_NAMES[9+prism]
                nlo=F(*native_prior[9+prism]['native_interval'][0])
                nhi=F(*native_prior[9+prism]['native_interval'][1])
                if not (1<nlo<=nhi<2 and nhi*nhi-1<F(9,4)):raise ValueError('Normal-gap native glass cap changed')
                numerator=by_name[A['children'][0]]
                if numerator['op']!='+' or len(numerator['children'])!=2:raise ValueError('Tangent numerator changed')
                qx,uB=(by_name[name] for name in numerator['children'])
                if qx['op']!='*' or uB['op']!='*' or len(qx['children'])!=2 or len(uB['children'])!=2:raise ValueError('Tangent products changed')
                q,incoming=qx['children'];u,B=uB['children'];dd=by_name[D]
                if dd['op']!='-':raise ValueError('Intersection difference changed')
                qB,ux=(by_name[name] for name in dd['children'])
                if qB['op']!='*' or tuple(qB['children'])!=(q,B) or ux['op']!='*' or tuple(ux['children'])!=(u,incoming):raise ValueError('D and A normalization mismatch')
                if norm!=guards[f'wedge{prism}:normal:positive_root']['left'] or B!=guards[label+':entry:positive_root']['left']:raise ValueError('Prism scaling linkage changed')
                Dn=node('/',(D,norm),0,2)
                w=node('-',(Dn,E),nlo-1,F(3,2))
                w2=node('*',(w,w),0,F(9,4))
                cross=node('*',('2',E,w),0,3)
                total=node('+',(w2,cross),0,F(21,4))
                n2=node('*',(glass,glass),1,4)
                kappa=node('-',(n2,'1'),0,3)
                invariant=node('-',(total,kappa),0,0)
                lower=node('-',(w,glass),-1,1)
                binding.append(dict(sample=k,axis=axis,prism=prism,D_scaled=D,E_normalized=E,norm=norm,w_normalized=w,invariant=invariant,lower_inequality=lower))
    return dict(certificate_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),source_hashes=report['source_hashes'],
        normalized_identity='(D/norm-E)^2+2*E*(D/norm-E)=ng^2-1',lower='D/norm-E>=ng-1',bindings=binding)


def critical_second_constraints(query,record):
    """Actual-record second-exit margin, only on individually proved ports."""
    check_record_binding(query,record)
    directory=ROOT/'experiments/global_joint_exclusion_2026_11_01/spectral'
    sys.path.insert(0,str(directory))
    import critical_second_margin as theorem
    path=directory/'critical_margin.json';report=json.loads(path.read_text())
    for name,value in report['source_hashes_at_execution'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=value:raise ValueError('Changed sharp-margin source')
    def decode(value):
        if isinstance(value,dict):
            if set(value)=={'numerator','denominator'}:return F(value['numerator'],value['denominator'])
            return {k:decode(v) for k,v in value.items()}
        if isinstance(value,list):return [decode(v) for v in value]
        return value
    bounds={r['name']:r for r in query['node_enclosures']}
    rows={r['name']:r for r in query['definitions']}
    guards={r['label']:r for r in query['guards'] if r['label']}
    eps=F(1,6);horizontal=F(493007,500000)
    assert F(43,50)**2<1-eps*eps<horizontal*horizontal
    def limit(name,lo,hi):
        b=bounds[name];lo=max(F(*b['lower']),F(lo));hi=min(F(*b['upper']),F(hi))
        if lo>hi:raise ValueError('Empty sharp-margin intersection')
        b['lower']=[lo.numerator,lo.denominator];b['upper']=[hi.numerator,hi.denominator]
    binding=[]
    for axis,key in ((0,'x_axis_certificate'),(1,'y_axis_certificate')):
        certificate=decode(report[key])
        if certificate['axis']!=axis or certificate['unit_second_exit_lower']!=eps or not theorem.verify(record,certificate):raise ValueError('Sharp-margin exact replay failed')
        for k in certificate['qualified_samples']:
            if k not in query['outputs']:continue
            prefix=f'axis{axis}:sample{k}:prism1'
            E=guards[prefix+':exit:positive_root']['left'];z=guards[prefix+':forward']['left']
            rad=rows[guards[f'axis{axis}:sample{k}:prism2:entry:positive_radicand']['left']]
            if rad['op']!='-':raise ValueError('Third-entry dependency changed')
            square=rows[rad['children'][1]]
            if square['op']!='*' or square['children'][0]!=square['children'][1]:raise ValueError('Second-output square changed')
            x=square['children'][0]
            limit(E,eps,1);limit(z,eps,1);limit(x,-horizontal,horizontal)
            binding.append(dict(sample=k,axis=axis,second_exit=E,second_outgoing_x=x,second_outgoing_z=z))
    sources=dict(report['source_hashes_at_execution'])
    sources[str((directory/'fourier_cell.py').relative_to(ROOT))]=hashlib.sha256((directory/'fourier_cell.py').read_bytes()).hexdigest()
    return dict(certificate_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_hashes=sources,
        exact_record_replay_passed=True,unit_exit_lower='1/6',vertical_lower='1/6',horizontal_abs_upper=str(horizontal),
        direction_derivation='outx=(E/Dn)*incoming+(1-E/Dn)*c*q; Dn>E>=0, incoming_abs<=43/50, q^2=1-E^2, outz>0',
        third_exit_root_changed=False,qualified_port_bindings=binding)


def rotor_amplitude_constraints(query,record,ordered_prefix=False):
    """All certified record ports, with native rotor functions only."""
    check_record_binding(query,record)
    directory=ROOT/'experiments/global_joint_exclusion_2026_11_01/algebra'
    sys.path.insert(0,str(directory))
    if ordered_prefix:
        from prefix_amplitude_cuts import select_ports
    else:
        from rotor_amplitude_cuts import select_ports
    path=directory/('prefix_amplitude_certificate.json' if ordered_prefix else 'rotor_amplitude_certificate.json');wrapper=json.loads(path.read_text());certificate=wrapper['certificate']
    ports=select_ports(record,certificate,tuple(range(len(record['positions']))))
    rows=query['definitions'];cache={(r['op'],tuple(r['children'])):r['name'] for r in rows}
    bounds={r['name']:r for r in query['node_enclosures']}
    def node(op,children,lo,hi):
        key=(op,tuple(children));name=cache.get(key);lo,hi=F(lo),F(hi)
        if name is None:
            name='e'+str(len(rows));rows.append(dict(name=name,op=op,children=tuple(children)));cache[key]=name
            bounds[name]=dict(name=name,lower=[lo.numerator,lo.denominator],upper=[hi.numerator,hi.denominator],additional_theorem='record_rotor_amplitude_necessity')
            query['node_enclosures'].append(bounds[name])
        else:
            b=bounds[name];lo=max(lo,F(*b['lower']));hi=min(hi,F(*b['upper']))
            if lo>hi:raise ValueError('Inconsistent native rotor bound')
            b['lower']=[lo.numerator,lo.denominator];b['upper']=[hi.numerator,hi.denominator]
        return name
    prior=export_prior()['coordinates'];pihi=F(*query['input_binding']['pi_enclosure'][1])
    assert pihi*F(18,180)<F(1,3) and pihi*F(25,180)<F(1,2)
    wedge=[];phase0=[];contrast=[];beam=[];lower_contrast=[]
    for j in range(3):
        lo,hi=(F(*v) for v in prior[9+j]['native_interval'])
        assert lo*lo-1>=F(69,100) and hi*hi-1<F(9,4)
        angle=node('*',(NATIVE_NAMES[3+j],'degree_aux'),-F(1,3),F(1,3))
        wedge.append(node('sin',(angle,),-F(1,3),F(1,3)))
        phase0.append(node('*',(NATIVE_NAMES[6+j],'degree_aux'),-F(1,3),F(1,3)))
        n2=node('*',(NATIVE_NAMES[9+j],NATIVE_NAMES[9+j]),1,4)
        kappa=node('-',(n2,'1'),F(69,100),F(9,4))
        contrast.append(node('sqrt',(kappa,),F(83,100),F(3,2)))
        if ordered_prefix:lower_contrast.append(node('-',(NATIVE_NAMES[9+j],'1'),F(3,10),1))
    for axis in range(2):
        angle=node('*',(NATIVE_NAMES[14+axis],'degree_aux'),-F(1,2),F(1,2))
        beam.append(node('sin',(angle,),-F(1,2),F(1,2)))
    bindings=[]
    for port in ports:
        k,axis,sign=port['sample'],port['axis'],port['sign'];terms=[]
        if sign not in (-1,1) or axis not in (0,1):raise ValueError('Invalid certified amplitude port')
        terms.append(beam[axis] if sign==1 else node('*',('-1',beam[axis]),-F(1,2),F(1,2)))
        prefix=maximum=terms[0]
        for j in range(3):
            phase_bound=pihi*F(7,2)*F(k,10)
            spin=node('*',('pi_aux',NATIVE_NAMES[j],rational(F(k,10))),-phase_bound,phase_bound)
            phase=node('+',(spin,phase0[j]),-phase_bound-F(1,3),phase_bound+F(1,3))
            rotor=node('cos' if axis==0 else 'sin',(phase,),-1,1)
            projected=node('*',(wedge[j],rotor),-F(1,3),F(1,3))
            signed=projected if sign==1 else node('*',('-1',projected),-F(1,3),F(1,3))
            absolute=node('abs',(signed,),0,F(1,3))
            total=node('+',(signed,absolute),0,F(2,3))
            positive=node('/',(total,'2'),0,F(1,3))
            increment=node('*',(contrast[j],positive),0,F(1,2));terms.append(increment)
            if ordered_prefix:
                negative=node('/',(node('-',(signed,absolute),-F(2,3),0),'2'),-F(1,3),0)
                decrement=node('*',(lower_contrast[j],negative),-F(1,3),0)
                q=j+1
                prefix=node('+',(prefix,increment,decrement),-F(1,2)-F(q,3),F(1,2)+F(q,2))
                difference=node('-',(maximum,prefix),-1-F(q,2),1+F(q-1,2)+F(q,3))
                absolute_difference=node('abs',(difference,),0,max(1+F(q,2),1+F(q-1,2)+F(q,3)))
                total=node('+',(maximum,prefix,absolute_difference),-1,1+q)
                maximum=node('/',(total,'2'),-F(1,2),F(1,2)+F(q,2))
        threshold=F(port['threshold'])
        if ordered_prefix:
            z=maximum;b=bounds[z];b['lower']=[threshold.numerator,threshold.denominator]
        else:z=node('+',terms,threshold,2)
        bindings.append(dict(sample=k,axis=axis,sign=sign,threshold=str(threshold),sum_node=z))
    return dict(certificate_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_hashes=certificate['source_hashes'],
        exact_record_replay_passed=True,all_record_samples_considered=True,qualified_port_count=len(bindings),
        optical_sample_count=len(query['outputs']),no_additional_decision_variables=True,
        projected_sines='sin(ax_i)*cos/sin(pi*N_i*k/10+ay_i*degree)',
        positive_part='(s+abs(s))/2',ordered_signed_prefixes=ordered_prefix,
        physical_prism_order=[0,1,2] if ordered_prefix else None,closed_outer_relations=True,bindings=bindings)


def zero_time_rotor_constraints(query,record):
    """Sharper glass-dependent coefficients, only for the certified t0 Y port."""
    check_record_binding(query,record)
    directory=ROOT/'experiments/global_joint_exclusion_2026_11_01/algebra';sys.path.insert(0,str(directory))
    from zero_time_rotor_cut import verify
    path=directory/'zero_time_rotor_certificate.json';certificate=json.loads(path.read_text())['certificate']
    if not verify(record,certificate):raise ValueError('Sharp zero-time amplitude proof changed')
    if (certificate['sample'],certificate['axis'],certificate['sign'])!=(0,1,1):raise ValueError('Wrong sharp amplitude port')
    rows=query['definitions'];cache={(r['op'],tuple(r['children'])):r['name'] for r in rows}
    bounds={r['name']:r for r in query['node_enclosures']}
    def node(op,children,lo,hi):
        key=(op,tuple(children));name=cache.get(key);lo,hi=F(lo),F(hi)
        if name is None:
            name='e'+str(len(rows));rows.append(dict(name=name,op=op,children=tuple(children)));cache[key]=name
            bounds[name]=dict(name=name,lower=[lo.numerator,lo.denominator],upper=[hi.numerator,hi.denominator],additional_theorem='record_zero_time_sharp_amplitude')
            query['node_enclosures'].append(bounds[name])
        else:
            b=bounds[name];lo=max(lo,F(*b['lower']));hi=min(hi,F(*b['upper']))
            if lo>hi:raise ValueError('Inconsistent sharp zero-time node')
            b['lower']=[lo.numerator,lo.denominator];b['upper']=[hi.numerator,hi.denominator]
        return name
    beam_angle=node('*',('bm_ay','degree_aux'),-F(1,2),F(1,2))
    terms=[node('sin',(beam_angle,),-F(1,2),F(1,2))];deltas=[]
    for j in range(3):
        e=F(certificate['stage_exit_root_lowers'][j]);cap=F(certificate['stage_normal_gap_caps'][j])
        if not 0<e<1 or not 0<cap<F(3,2):raise ValueError('Unsupported stage coefficient envelope')
        n2=node('*',(NATIVE_NAMES[9+j],NATIVE_NAMES[9+j]),1,4)
        kappa=node('-',(n2,'1'),F(69,100),F(9,4))
        rad=node('+',(kappa,rational(e*e)),F(69,100)+e*e,F(9,4)+e*e)
        root=node('sqrt',(rad,),e,2)
        denominator=node('+',(root,rational(e)),2*e,3)
        delta=node('/',(kappa,denominator),0,cap);deltas.append(delta)
        angle=node('*',(NATIVE_NAMES[3+j],'degree_aux'),-F(1,3),F(1,3))
        phase=node('*',(NATIVE_NAMES[6+j],'degree_aux'),-F(1,3),F(1,3))
        wedge=node('sin',(angle,),-F(1,3),F(1,3));phase_sine=node('sin',(phase,),-F(1,3),F(1,3))
        projected=node('*',(wedge,phase_sine),-F(1,9),F(1,9))
        absolute=node('abs',(projected,),0,F(1,9))
        positive=node('/',(node('+',(projected,absolute),0,F(2,9)),'2'),0,F(1,9))
        terms.append(node('*',(delta,positive),0,cap/9))
    threshold=F(certificate['threshold']);z=node('+',terms,threshold,1)
    return dict(certificate_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_hashes=certificate['source_hashes'],
        exact_record_replay_passed=True,sample=0,axis=1,sign=1,threshold=str(threshold),sum_node=z,
        glass_coefficient_nodes=deltas,stage_unit_root_lowers=certificate['stage_exit_root_lowers'],
        no_later_time_application=True,no_additional_decision_variables=True)


def separate_prefix_constraints(query,record,templates,clip_native=False,stage_specific=False):
    """Conditional four-prefix positional caps, retaining native prism order."""
    check_record_binding(query,record)
    directory=ROOT/'experiments/global_joint_exclusion_2026_11_01/spectral';sys.path.insert(0,str(directory))
    if stage_specific:
        from stage_prefix_amplitude import select_ports
    else:
        from separate_prefix_amplitude import select_ports
    path=directory/('stage_prefix_certificate.json' if stage_specific else 'separate_prefix_certificate.json');certificate=json.loads(path.read_text())
    direction_proof=None;caps=(None,)*4
    if clip_native:
        from native_direction_caps import clip_caps
        cap_path=directory.parent/'algebra/native_direction_certificate.json'
        direction_proof=json.loads(cap_path.read_text());caps=clip_caps(direction_proof)
    templates=tuple(templates)
    if stage_specific and not clip_native:raise ValueError('Stage-specific prefix certificate requires recursive clipping')
    if not stage_specific and (not templates or len(set(templates))!=len(templates) or any(type(t) is not int or not 0<=t<12 for t in templates)):
        raise ValueError('A nonempty distinct subset of the12 verified templates is required')
    ports=[p for p in select_ports(record,certificate,range(len(record['positions']))) if stage_specific or p['template_index'] in templates]
    rows=query['definitions'];cache={(r['op'],tuple(r['children'])):r['name'] for r in rows}
    bounds={r['name']:r for r in query['node_enclosures']}
    def node(op,children,lo,hi):
        key=(op,tuple(children));name=cache.get(key);lo,hi=F(lo),F(hi)
        if name is None:
            name='e'+str(len(rows));rows.append(dict(name=name,op=op,children=tuple(children)));cache[key]=name
            bounds[name]=dict(name=name,lower=[lo.numerator,lo.denominator],upper=[hi.numerator,hi.denominator],additional_theorem='record_separate_prefix_necessity')
            query['node_enclosures'].append(bounds[name])
        else:
            b=bounds[name];lo=max(lo,F(*b['lower']));hi=min(hi,F(*b['upper']))
            if lo>hi:raise ValueError('Inconsistent separate prefix node')
            b['lower']=[lo.numerator,lo.denominator];b['upper']=[hi.numerator,hi.denominator]
        return name
    prior=export_prior()['coordinates'];pihi=F(*query['input_binding']['pi_enclosure'][1])
    assert pihi*F(18,180)<F(1,3) and pihi*F(25,180)<F(1,2)
    wedge=[];phase0=[];high=[];low=[];beam=[]
    for j in range(3):
        nl,nh=(F(*v) for v in prior[9+j]['native_interval']);assert nl-1>=F(3,10) and nh<2 and nh*nh-1<F(9,4)
        wedge.append(node('sin',(node('*',(NATIVE_NAMES[3+j],'degree_aux'),-F(1,3),F(1,3)),),-F(1,3),F(1,3)))
        phase0.append(node('*',(NATIVE_NAMES[6+j],'degree_aux'),-F(1,3),F(1,3)))
        n2=node('*',(NATIVE_NAMES[9+j],NATIVE_NAMES[9+j]),1,4)
        high.append(node('sqrt',(node('-',(n2,'1'),F(69,100),F(9,4)),),F(83,100),F(3,2)))
        low.append(node('-',(NATIVE_NAMES[9+j],'1'),F(3,10),1))
    for axis in range(2):beam.append(node('sin',(node('*',(NATIVE_NAMES[14+axis],'degree_aux'),-F(1,2),F(1,2)),),-F(1,2),F(1,2)))
    prefix_cache={};bindings=[]
    for port in ports:
        k,axis,sign=port['sample'],port['axis'],port['sign'];key=(k,axis,sign)
        if sign not in (-1,1) or axis not in (0,1):raise ValueError('Invalid separate-prefix port')
        if key not in prefix_cache:
            prefix=beam[axis] if sign==1 else node('*',('-1',beam[axis]),-F(1,2),F(1,2));prefixes=[prefix]
            for j in range(3):
                phase_bound=pihi*F(7,2)*F(k,10)
                spin=node('*',('pi_aux',NATIVE_NAMES[j],rational(F(k,10))),-phase_bound,phase_bound)
                phase=node('+',(spin,phase0[j]),-phase_bound-F(1,3),phase_bound+F(1,3))
                rotor=node('cos' if axis==0 else 'sin',(phase,),-1,1)
                projected=node('*',(wedge[j],rotor),-F(1,3),F(1,3))
                signed=projected if sign==1 else node('*',('-1',projected),-F(1,3),F(1,3))
                absolute=node('abs',(signed,),0,F(1,3))
                positive=node('/',(node('+',(signed,absolute),0,F(2,3)),'2'),0,F(1,3))
                negative=node('/',(node('-',(signed,absolute),-F(2,3),0),'2'),-F(1,3),0)
                inc=node('*',(high[j],positive),0,F(1,2));dec=node('*',(low[j],negative),-F(1,3),0)
                pl,ph=-F(1,2)-F(j+1,3),F(1,2)+F(j+1,2)
                prefix=node('+',(prefix,inc,dec),pl,ph)
                if caps[j+1] is not None:
                    cap=F(caps[j+1]);difference=node('-',(prefix,rational(cap)),pl-cap,ph-cap)
                    absolute=node('abs',(difference,),0,max(abs(pl-cap),abs(ph-cap)))
                    total=node('+',(prefix,rational(cap)),pl+cap,ph+cap)
                    twice_minimum=node('-',(total,absolute),2*pl,2*min(ph,cap))
                    prefix=node('/',(twice_minimum,'2'),pl,min(ph,cap))
                prefixes.append(prefix)
            prefix_cache[key]=prefixes
        shifted=[]
        active=tuple(port['active_prefix_indices']) if stage_specific else (0,1,2,3)
        if active not in ((0,1,2,3),(2,3)):raise ValueError('Unsupported verified prefix-index selection')
        for j in active:
            prefix,z=prefix_cache[key][j],port['thresholds'][j]
            z=F(z);lo=-F(1,2)-F(j,3)-z;hi=F(1,2)+F(j,2)-z
            shifted.append((node('-',(prefix,rational(z)),lo,hi),lo,hi))
        maximum,lo,hi=shifted[0]
        for value,vl,vh in shifted[1:]:
            difference=node('-',(maximum,value),lo-vh,hi-vl)
            absolute=node('abs',(difference,),0,max(abs(lo-vh),abs(hi-vl)))
            nl,nh=max(lo,vl),max(hi,vh)
            total=node('+',(maximum,value,absolute),2*nl,2*nh)
            maximum=node('/',(total,'2'),nl,nh);lo,hi=nl,nh
        b=bounds[maximum];floor=max(F(0),F(*b['lower']));assert floor<=F(*b['upper'])
        b['lower']=[floor.numerator,floor.denominator]
        bindings.append(dict(sample=k,axis=axis,sign=sign,template_index=port['template_index'],
            thresholds=port['thresholds'],active_prefix_indices=active,prefix_nodes=prefix_cache[key],max_node=maximum))
    bound_sources=dict(certificate['source_hashes'])
    if direction_proof:bound_sources.update(direction_proof['source_hashes'])
    return dict(certificate_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_hashes=bound_sources,
        exact_record_replay_passed=True,selected_templates=list(templates),selected_cuts=len(bindings),
        stage_specific_gains=bool(stage_specific),
        recursive_prefix_clipping=bool(clip_native),direction_certificate_sha256=hashlib.sha256(cap_path.read_bytes()).hexdigest() if direction_proof else None,
        unique_native_ports=len(prefix_cache),physical_order=[0,1,2],no_additional_decision_variables=True,
        closed_outer_relations=True,bindings=bindings)


def zero_time_cell_data(query,record):
    """Bind a separate t0 Y monotone contractor to the full original prior."""
    check_record_binding(query,record)
    source=ROOT/'experiments/global_joint_exclusion_2026_11_01/algebra'
    sys.path.insert(0,str(source))
    from zero_time_beam_bound import verify,GAIN_CAPS
    from zero_time_cell import sources
    from zero_time_cell_guarded import ZeroTimeCellContractor
    path=source/'zero_time_beam_certificate.json'
    certificate=json.loads(path.read_text())['certificate']
    if not verify(record,certificate):raise ValueError('Invalid t0 physical rectangle certificate')
    oracle=ZeroTimeCellContractor(record)
    degree=[F(*v) for v in query['input_binding']['degree_aux_bounds']]
    values=[down(degree[0]),up(degree[1]),down(oracle.band[0]),up(oracle.band[1]),
            down(oracle.global_beam_lower),up(oracle.facecap)]
    for j,row in enumerate(oracle.proof['prior_Y_envelope']['stages']):
        values.extend((up(row['outgoing_horizontal_abs']),down(oracle.gain_bounds[j][0]),up(GAIN_CAPS[j])))
    bound_sources=sources();guarded=source/'zero_time_cell_guarded.py'
    bound_sources[str(guarded.relative_to(ROOT))]=hashlib.sha256(guarded.read_bytes()).hexdigest()
    return 'T0Y_V1 '+' '.join(v.hex() for v in values),dict(
        source_hashes=bound_sources,certificate_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        exact_record_replay_passed=True,sample=0,axis=1,model=record['model'],clock=record['clock'],
        exact_eta=str(F(record['eta'])),exact_output_band=[str(v) for v in oracle.band],
        comparison_cube='Runtime validates all endpoint corners in |x|<=.7, |s|<=.1, 1.3<=n<=1.801',
        input_prior_unchanged=True,no_additional_decision_variables=True)


def export(indices,path,joint_cuts=False,normal_gap=False,critical_second=False,rotor_amplitude=False,zero_time_rotor=False,zero_time_cell=False,prefix_amplitude=False,separate_prefix_templates=None,clip_native_prefix=False,stage_prefix=False,actual_port_caps=False,paired_rotors=False):
    discovery=ROOT/'experiments/global_recovery_2026_11_01/discovery'
    record=json.loads((discovery/'record.json').read_text())
    x=json.loads((discovery/'candidate.json').read_text())['result']['parameters']
    query=build_query(record,x,indices=indices,encoding='equality',margin_bounds=True)
    cuts=joint_constraints(query) if joint_cuts else None
    gap_cuts=normal_gap_constraints(query) if normal_gap else None
    sharp_cuts=critical_second_constraints(query,record) if critical_second else None
    amplitude_cuts=rotor_amplitude_constraints(query,record) if rotor_amplitude else None
    prefix_cuts=rotor_amplitude_constraints(query,record,ordered_prefix=True) if prefix_amplitude else None
    if clip_native_prefix and not separate_prefix_templates and not stage_prefix:raise ValueError('Prefix clipping needs selected separate-prefix templates')
    separate_cuts=separate_prefix_constraints(query,record,separate_prefix_templates,clip_native=clip_native_prefix) if separate_prefix_templates else None
    stage_cuts=separate_prefix_constraints(query,record,(),clip_native=True,stage_specific=True) if stage_prefix else None
    port_cuts=None
    if actual_port_caps:
        sys.path.insert(0,str(HERE))
        from actual_port_caps import apply
        port_cuts=apply(query,record)
    paired_cuts=None
    if paired_rotors:
        from paired_rotor_constraints import apply as apply_paired
        paired_cuts=[apply_paired(query,record,pair=pair,sigma=sigma)
            for pair in ((0,1),(0,2),(1,2)) for sigma in (1,-1)]
    zero_cuts=zero_time_rotor_constraints(query,record) if zero_time_rotor else None
    cell_data,cell_proof=zero_time_cell_data(query,record) if zero_time_cell else (None,None)
    prior=export_prior()['coordinates'];lines=['RISLEY_IBEX_DAG_V1','18']
    ids={name:i for i,name in enumerate(NATIVE_NAMES)}
    for j,row in enumerate(prior):
        lo,hi=(F(*v) for v in row['native_interval']);center=F(x[j]);tau=F(1,1000)
        # The covered target box is rounded inward, preserving exact .001.
        lines.append(' '.join(['P',row['native_name'],down(lo).hex(),up(hi).hex(),float(x[j]).hex(),up(center-tau).hex(),down(center+tau).hex()]))
    constants=[]
    def add_constant(name,lo,hi):
        i=18+len(constants);ids[name]=i;constants.append((i,down(lo),up(hi)));return i
    for name,key in (('pi_aux','pi_enclosure'),('degree_aux','degree_aux_bounds')):
        lo,hi=(F(*v) for v in query['input_binding'][key]);add_constant(name,lo,hi)
    for row in query['definitions']:
        for name in row['children']:
            if name not in ids and not name.startswith('e'):
                value=parsed(name);add_constant(name,value,value)
    lines.append('CONSTANTS '+str(len(constants)))
    lines += [' '.join(['C',str(i),lo.hex(),hi.hex()]) for i,lo,hi in constants]
    first=18+len(constants)
    for j,row in enumerate(query['definitions']):ids[row['name']]=first+j
    bounds={row['name']:row for row in query['node_enclosures']}
    lines.append('NODES '+str(len(query['definitions'])))
    for row in query['definitions']:
        b=bounds[row['name']];lo,hi=F(*b['lower']),F(*b['upper'])
        lines.append(' '.join(['N',str(ids[row['name']]),row['op'],str(len(row['children'])),
            *[str(ids[c]) for c in row['children']],down(lo).hex(),up(hi).hex()]))
    outputs=[ids[v] for pair in query['outputs'].values() for v in pair]
    lines.append('OUTPUTS '+str(len(outputs))+' '+' '.join(map(str,outputs)))
    if cell_data:lines.append(cell_data)
    text='\n'.join(lines)+'\n'
    if path.exists():raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf8',newline='\n')
    metadata=dict(record_sha256=hashlib.sha256((discovery/'record.json').read_bytes()).hexdigest(),
        candidate_sha256=hashlib.sha256((discovery/'candidate.json').read_bytes()).hexdigest(),
        graph_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_hashes=query['source_hashes'],
        exporter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),indices=list(query['outputs']),
        native_unknowns=18,nodes=len(query['definitions']),constants=len(constants),
        all_original_physical_parameters_free=True,truth_read=False,exact_native_tolerance='1/1000',
        pi_and_degree='Outward interval constants; no additional decision variables; dependency is relaxed soundly',
        strict_physical_scope='Closed necessary outer conditions only; survivors are not physical witnesses',
        global_recovery_proved=False)
    if joint_cuts:metadata.update(joint_cuts=True,joint_proof=cuts)
    if normal_gap:metadata.update(normal_gap=True,normal_gap_proof=gap_cuts)
    if critical_second:metadata.update(critical_second=True,critical_second_proof=sharp_cuts)
    if rotor_amplitude:metadata.update(rotor_amplitude=True,rotor_amplitude_proof=amplitude_cuts)
    if prefix_amplitude:metadata.update(prefix_amplitude=True,prefix_amplitude_proof=prefix_cuts)
    if separate_cuts:metadata.update(separate_prefix_templates=list(separate_prefix_templates),clip_native_prefix=bool(clip_native_prefix),separate_prefix_proof=separate_cuts)
    if stage_cuts:metadata.update(stage_prefix=True,stage_prefix_proof=stage_cuts)
    if port_cuts:metadata.update(actual_port_caps=True,actual_port_caps_proof=port_cuts)
    if paired_cuts:metadata.update(paired_rotors=True,paired_rotor_proof=paired_cuts)
    if zero_time_rotor:metadata.update(zero_time_rotor=True,zero_time_rotor_proof=zero_cuts)
    if zero_time_cell:metadata.update(zero_time_cell=True,zero_time_cell_proof=cell_proof)
    path.with_suffix('.json').write_text(json.dumps(metadata,indent=2))
    print(json.dumps(dict(path=str(path),nodes=metadata['nodes'],bytes=len(text))))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--indices',default='0');ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--joint-cuts',action='store_true')
    ap.add_argument('--normal-gap',action='store_true')
    ap.add_argument('--critical-second',action='store_true')
    ap.add_argument('--rotor-amplitude',action='store_true')
    ap.add_argument('--zero-time-rotor',action='store_true')
    ap.add_argument('--zero-time-cell',action='store_true')
    ap.add_argument('--prefix-amplitude',action='store_true')
    ap.add_argument('--separate-prefix-templates')
    ap.add_argument('--clip-native-prefix',action='store_true')
    ap.add_argument('--stage-prefix',action='store_true')
    ap.add_argument('--actual-port-caps',action='store_true')
    ap.add_argument('--paired-rotors',action='store_true')
    a=ap.parse_args();export(None if a.indices=='all' else tuple(map(int,a.indices.split(','))),a.output,joint_cuts=a.joint_cuts,normal_gap=a.normal_gap,critical_second=a.critical_second,rotor_amplitude=a.rotor_amplitude,zero_time_rotor=a.zero_time_rotor,zero_time_cell=a.zero_time_cell,prefix_amplitude=a.prefix_amplitude,separate_prefix_templates=tuple(map(int,a.separate_prefix_templates.split(','))) if a.separate_prefix_templates else None,clip_native_prefix=a.clip_native_prefix,stage_prefix=a.stage_prefix,actual_port_caps=a.actual_port_caps,paired_rotors=a.paired_rotors)
