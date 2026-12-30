"""Original-state row coupling; numerical optical entry points remain unexecuted.

Generic rational costs require the stated analytic premises. Actual-source
compilation authenticates those formulas but does not prove data qualification.
"""
from fractions import Fraction as F
from .partial_generator_catalog_v14_2026_09_27 import _q
from .reference_face_terminal_v17_2026_09_27 import _strict_radical_sum
from . import affine_corner_minorant_v14_2026_09_27 as corners
from . import center_expression_arithmetic_2026_09_27 as arithmetic
from . import affine_baseline_support_v19_2026_09_27 as source_support
from . import flat_terminal_reference_source_v18_2026_09_27 as flat
from . import shared_flat_baseline_v18_2026_09_27 as baseline

SCHEMA='risley.row_coupling.v20'
TUBE_WEIGHTS=(F(8),F(4),F(2))
TUBE_RADIUS=F(3,20)
UPPER=(F(2011),F(890),F(196))
ORDER_LOWER=F(1,3125)


def _interval(v):
    if type(v) not in (list,tuple) or len(v)!=2:raise ValueError('Exact interval required')
    lo,hi=map(_q,v)
    if lo>hi:raise ValueError('Ordered interval required')
    return lo,hi


def coupling_cost(delta_intervals,distance,*,native_fifteen=False,anchor_half=False,endpoints_half=False):
    """Bounds on F_i-F_j from complete same-axis effective-state differences.

Boolean premises are caller obligations in this generic API, not certificates
of physical provenance. Exact equality needs neither angle nor margin premises.
"""
    dd=tuple(_interval(v) for v in delta_intervals);d=_interval(distance)
    if len(dd)!=3 or d[0]<=0:raise ValueError('Three differences and positive distance required')
    if any(type(v) is not bool for v in (native_fifteen,anchor_half,endpoints_half)):
        raise ValueError('Exact boolean premises required')
    radius=tuple(max(abs(lo),abs(hi)) for lo,hi in dd)
    tube=sum((w*r for w,r in zip(TUBE_WEIGHTS,radius)),F(0))
    out=dict(schema=SCHEMA+'.cost',delta_intervals=dd,distance=d,
        native_fifteen=native_fifteen,anchor_half=anchor_half,endpoints_half=endpoints_half,
        lower=None,upper=None,methods=(),tube_size=tube,premise_provenance_verified=False,
        physical_existence_proved=False)
    methods=[]
    if all(lo==hi==0 for lo,hi in dd):
        out.update(lower=F(0),upper=F(0));methods.append('identical_effective_states')
    else:
        if native_fifteen and (anchor_half or endpoints_half) and tube<=TUBE_RADIUS:
            cap=d[1]*sum((w*r for w,r in zip(UPPER,radius)),F(0))
            out.update(lower=-cap,upper=cap);methods.append('quarter_margin_near_segment')
        if native_fifteen and endpoints_half:
            if all(lo>=0 for lo,hi in dd):
                lower=d[0]*ORDER_LOWER*sum((lo for lo,hi in dd),F(0))
                out['lower']=lower if out['lower'] is None else max(lower,out['lower'])
                methods.append('ordered_positive_half_rectangle')
            if all(hi<=0 for lo,hi in dd):
                upper=d[0]*ORDER_LOWER*sum((hi for lo,hi in dd),F(0))
                out['upper']=upper if out['upper'] is None else min(upper,out['upper'])
                methods.append('ordered_negative_half_rectangle')
    out['methods']=tuple(methods)
    return out


def flow_certificate(row_keys,values,pair_specs,flows,*,sample_count,axis_rms):
    """Generic directed bounds, combined before one original RMS charge/axis."""
    rows=tuple(tuple(k) for k in row_keys);y=tuple(map(_q,values));eta=tuple(map(_q,axis_rms))
    if (type(sample_count) is not int or sample_count<1 or len(y)!=len(rows)
            or not rows or len(set(rows))!=len(rows) or len(eta)!=2 or min(eta)<0
            or any(len(k)!=2 or type(k[0]) is not int or not 0<=k[0]<sample_count
                   or type(k[1]) is not int or k[1] not in (0,1) for k in rows)):
        raise ValueError('Distinct actual rows, aligned values and original axis budgets required')
    if (type(pair_specs) is not dict or any(type(key) is not tuple or len(key)!=2
            or any(type(i) is not int or not 0<=i<len(rows) for i in key)
            or key[0]==key[1] or rows[key[0]][1]!=rows[key[1]][1] for key in pair_specs)):
        raise ValueError('Exact same-axis pair-specification keys required')
    stored_specs=tuple((key,pair_specs[key]) for key in sorted(pair_specs))
    lam=[F(0)]*len(rows);total=F(0);proofs=[];parsed=[];missing=False
    for edge in flows:
        if type(edge) not in (tuple,list) or len(edge)!=3:raise ValueError('Flow triple required')
        i,j,w=edge;w=_q(w)
        if (type(i) is not int or type(j) is not int or not 0<=i<len(rows)
                or not 0<=j<len(rows) or i==j or rows[i][1]!=rows[j][1] or w<=0):
            raise ValueError('Positive flow between distinct same-axis rows required')
        parsed.append((i,j,w));lam[i]+=w;lam[j]-=w
        spec=pair_specs.get((i,j))
        if spec is None:missing=True;proofs.append(None);continue
        cost=coupling_cost(**spec);proofs.append(cost)
        if cost['upper'] is None:missing=True
        else:total+=w*cost['upper']
    if not parsed:raise ValueError('At least one complete flow required')
    out=dict(schema=SCHEMA+'.flow',row_keys=rows,values=y,pair_specs=stored_specs,
        flows=tuple(parsed),sample_count=sample_count,axis_rms=eta,costs=tuple(proofs),
        row_weights=tuple(lam),excluded=False,status='unresolved',
        reason='missing_directed_cost' if missing else None,
        source_binding_verified=False,physical_existence_proved=False,
        actual_optical_exclusion_proved=False)
    if missing:return out
    gap=sum((v*t for v,t in zip(lam,y)),F(0))-total
    noise=tuple(sample_count*eta[a]**2*sum((w*w for w,k in zip(lam,rows) if k[1]==a),F(0)) for a in (0,1))
    excluded=_strict_radical_sum(gap,*noise)
    out.update(status='excluded' if excluded else 'unresolved',excluded=excluded,
        reason='strict_separate_axis_RMS_gap' if excluded else 'no_strict_gap',
        aggregate_cost=total,gap=gap,separate_axis_noise_squared=noise)
    return out


def verify_flow_certificate(row_keys,values,pair_specs,flows,certificate,*,sample_count,axis_rms):
    try:
        actual=flow_certificate(row_keys,values,pair_specs,flows,sample_count=sample_count,axis_rms=axis_rms)
        return actual==certificate and corners._digest(actual)==corners._digest(certificate)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False


def _pairs(pairs,count):
    result=[]
    for edge in pairs:
        if type(edge) not in (tuple,list) or len(edge)!=2:raise ValueError('Original row-key pair required')
        pair=tuple(tuple(v) for v in edge)
        if (any(len(k)!=2 or type(k[0]) is not int or not 0<=k[0]<count
                or type(k[1]) is not int or k[1] not in (0,1) for k in pair)
                or pair[0]==pair[1] or pair[0][1]!=pair[1][1]):
            raise ValueError('Distinct original same-axis rows required')
        result.append(pair)
    if not result or len(set(result))!=len(result):raise ValueError('Distinct nonempty pairs required')
    return tuple(result)


def compile_row_coupling_source(graph,pairs,*,max_nodes=650000):
    """Symbolic actual-state differences, with h-factor cancellation at zero speed.

The complete authenticated carrier is retained; selected difference ancestry
uses only the nine rotor/wedge coordinates. No observations are supplied.
"""
    out=dict(schema=SCHEMA+'.source',status='unresolved',reason=None,dag=None,
        actual_optical_exclusion_proved=False,physical_existence_proved=False,
        optical_expression_evaluations=0,optical_forward_calls=0,observations_instantiated=0)
    try:
        pp=_pairs(pairs,graph.n_samples)
        keys=tuple(dict.fromkeys(k for pair in pp for k in pair))
        # A pair needs both base-state components algebraically, but only its
        # caller-selected rows require values or data qualification later.
        carrier_keys=tuple(dict.fromkeys(keys+tuple((min(i[0],j[0]),a) for i,j in pp for a in (0,1))))
        carrier=source_support.compile_affine_baseline_source(graph,row_keys=carrier_keys,max_nodes=max_nodes)
        if carrier['status']!='ready':raise ValueError('Actual source:'+str(carrier['reason']))
        source=carrier['dag'];b=corners._Builder(source,max_nodes)
        outputs={n:arithmetic.Expr(b,j) for n,j in source.outputs}
        inputs={node.value:arithmetic.Expr(b,j) for j,node in enumerate(source.nodes) if node.op=='input'}
        bindings=[]
        for edge,(i,j) in enumerate(pp):
            base=min(i[0],j[0]);lag=abs(i[0]-j[0]);orient=1 if i[0]>j[0] else -1;axis=i[1]
            names=[]
            for prism in (1,2,3):
                h=inputs['h'+str(prism)];den=1+h.square()
                cm1=-2*h.square()/den;si=2*h/den;co=1+cm1
                re,im=b.constant(0),b.constant(0)
                for _ in range(lag):re,im=cm1+co*re-si*im,si+si*re+co*im
                x=outputs[f'affine_baseline_v19:xi:{base}:0:{prism}']
                y=outputs[f'affine_baseline_v19:xi:{base}:1:{prism}']
                delta=orient*(x*re-y*im if axis==0 else y*re+x*im)
                name=f'row_coupling_v20:delta:{edge}:{prism}';outputs[name]=delta;names.append(name)
            bindings.append(dict(pair=(i,j),base_sample=base,lag=lag,orientation=orient,delta_outputs=tuple(names)))
        dag=b.freeze(outputs)
        names=tuple(n for v in bindings for n in v['delta_outputs'])
        dependencies=flat.input_ancestors(dag,names)
        allowed={p+str(j) for p in ('h','p','a') for j in (1,2,3)}
        if any(not set(v)<=allowed for v in dependencies.values()):raise ValueError('Foreign state dependency')
        cd=carrier['declaration']
        declaration=dict(source_fingerprint=cd['source_fingerprint'],pairs=pp,row_keys=keys,
            row_ids=tuple(f'{k}:{a}' for k,a in keys),sample_count=graph.n_samples,sample_step=graph.dt,
            original_row_bindings=tuple(next(v for v in cd['original_row_bindings'] if (v['sample'],v['axis'])==key) for key in keys),
            candidate_input_bounds=cd['candidate_input_bounds'],bindings=tuple(bindings),dependencies=dependencies,
            original_prefix_nodes=len(source.nodes),all18_coordinates_retained=True,
            original_constraints_remain_obligations=True,original_physical_prism_order_retained=True,
            factorization='A times base rotor times (step^lag minus one)',
            duplicate_equality_requires_admitted_original_endpoints=True,
            near_cost_requires_native15_and_half_anchor=True,
            arbitrary_half_endpoint_segment_assumed=False,
            tube_weights=TUBE_WEIGHTS,tube_radius=TUBE_RADIUS,upper=UPPER,
            order_lower=ORDER_LOWER,source_formula_binding_verified=True,
            data_qualification_verified=False,actual_optical_exclusion_proved=False)
        if flat._fingerprint(graph)!=cd['source_fingerprint']:raise ValueError('Source changed during compilation')
        out.update(status='ready',dag=dag,carrier=carrier,declaration=declaration,
            settings=dict(max_nodes=max_nodes),fingerprint=corners._digest(declaration),node_count=len(dag.nodes))
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError) as error:out['reason']=str(error)
    return out


def verify_row_coupling_source(graph,pairs,compiled):
    try:
        actual=compile_row_coupling_source(graph,pairs,**compiled['settings'])
        return actual['status']=='ready' and actual==compiled and corners._digest(actual)==corners._digest(compiled)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False


def certify_row_coupling_source(graph,pairs,compiled,inputs,targets,flows,*,axis_rms,
        bits=128,max_nodes=650000,max_operations=2500000,max_rational_bits=16384):
    """Future numerical API: never executed on an optical source by controls."""
    if not verify_row_coupling_source(graph,pairs,compiled):raise ValueError('Original source replay failed')
    flows=tuple(flows)
    dec=compiled['declaration'];keys=dec['row_keys']
    box=flat.candidate_input_box(compiled['carrier']['carrier'],inputs)
    if (type(targets) is not dict or set(targets)!=set(keys)
            or any(type(k) is not tuple or len(k)!=2 or any(type(v) is not int for v in k) for k in targets)):
        raise ValueError('Exact caller-owned selected target map required')
    values=tuple(_q(targets[k]) for k in keys);eta=tuple(map(_q,axis_rms))
    settings=dict(bits=bits,max_nodes=max_nodes,max_operations=max_operations,max_rational_bits=max_rational_bits)
    proof=arithmetic.evaluate_dag(compiled['dag'],box,include_trace=False,**settings)
    out=dict(schema=SCHEMA+'.source_certificate',status='unresolved',excluded=False,
        reason='source_domain_or_resource',source_fingerprint=dec['source_fingerprint'],
        source_program_fingerprint=compiled['fingerprint'],inputs=box,row_keys=keys,values=values,
        axis_rms=eta,flows=tuple(flows),settings=settings,evaluation=proof,
        qualification=None,cost_specs=None,flow_proof=None,
        physical_existence_proved=False,actual_optical_exclusion_proved=False)
    if proof['status']!='ready':return out
    qualified=[]
    for key,value in zip(keys,values):
        qualified.append(baseline.direct_row_qualification(box,(value,),((key[0],key[1],('unused',)),),sample_count=dec['sample_count'],axis_rms=eta))
    index={k:i for i,k in enumerate(keys)};specs={}
    for binding in dec['bindings']:
        i,j=(index[k] for k in binding['pair'])
        qi,qj=qualified[i]['qualified'],qualified[j]['qualified']
        specs[i,j]=dict(delta_intervals=tuple(proof['output_intervals'][n] for n in binding['delta_outputs']),
            distance=box['d_W'],native_fifteen=qi or qj,anchor_half=qi or qj,endpoints_half=qi and qj)
    result=flow_certificate(keys,values,specs,flows,sample_count=dec['sample_count'],axis_rms=eta)
    if flat._fingerprint(graph)!=dec['source_fingerprint']:raise ValueError('Original source changed during certification')
    out.update(status=result['status'],excluded=result['excluded'],reason=result['reason'],
        qualification=tuple(qualified),cost_specs=tuple((edge,specs[edge]) for edge in sorted(specs)),flow_proof=result,
        actual_optical_exclusion_proved=result['excluded'])
    return out


def verify_row_coupling_certificate(graph,pairs,compiled,inputs,targets,flows,certificate,*,axis_rms):
    try:
        actual=certify_row_coupling_source(graph,pairs,compiled,inputs,targets,flows,axis_rms=axis_rms,**certificate['settings'])
        return actual==certificate and corners._digest(actual)==corners._digest(certificate)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False
