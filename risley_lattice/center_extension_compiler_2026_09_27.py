"""Source-bound expression DAG for a globally defined optical extension.

Compilation is symbolic. Numerical entry points are provided for subsequent
authorized use and are not used by the symbolic source controls. The extension
retains a full four-coordinate affine hardware fiber and is not a physical
admissibility certificate.
"""
from fractions import Fraction as F

from .center_expression_arithmetic_2026_09_27 import (
    ExpressionBuilder,dag_fingerprint,evaluate_dag,verify_evaluation)
from .output_transmission_margins_2026_09_27 import _recognized_cell,_fingerprint,_q
from .output_transmission_refinement_2026_09_27 import (
    exit_margins_from_amplitude,SECOND_THRESHOLD)
from .affine_fiber_profile_2026_09_27 import _digest
from .reduced_transfer_graph import ReducedTransferGraph

SCHEMA='risley.clipped_center_extension.v1'
NONLINEAR=tuple(range(12))+(14,15)
AFFINE=(12,13,16,17)
INPUT_NAMES=('h1','h2','h3','a1','a2','a3','p1','p2','p3',
             'n1','n2','n3','b_x','b_y')
GAIN=F(11,8)
TAU=(F(51,100),F(9,100),F(27,10000))
GLASS_OFFSET_CAP=(F(33,64),F(99,80),F(33,20))
SLOPE_CAP=(F(17,10),F(166,15),F(10000,27))
UNIFORM_PROFILE_MODULUS=F(112960000033)
NATIVE_AFFINE_BOX=((F(50),F(200)),(F(2),F(15)),(F(-5),F(5)),(F(-5),F(5)))
THEOREM_PRIOR_BOUNDS=((F(-2,3),F(2,3)),)*3+((F(-1,3),F(1,3)),)*3+\
    ((F(-1,6),F(1,6)),)*3+((F(1.3),F(1.8)),)*3+NATIVE_AFFINE_BOX[:2]+\
    ((F(-1,2),F(1,2)),)*2+NATIVE_AFFINE_BOX[2:]


def _rows(n_samples,row_keys):
    keys=tuple((k,axis) for k in range(n_samples) for axis in range(2)) if row_keys is None else tuple(tuple(x) for x in row_keys)
    if (not keys or len(set(keys))!=len(keys) or any(len(x)!=2 or
        any(type(v) is not int for v in x) or not 0<=x[0]<n_samples or x[1] not in (0,1) for x in keys)):
        raise ValueError('Distinct (sample,axis) row keys required')
    return keys


def _radius(value):
    if value is None:return None
    value=_q(value)
    if not 0<=value<SECOND_THRESHOLD:raise ValueError('Data extension requires a justified cap in [0,165063/3125)')
    return value


def compile_center_extension(graph,*,row_keys=None,data_radius=None,max_nodes=250000):
    """Compile the actual source; data_radius is a premise, never an observation.

    The universal variant agrees at transmitted points on the outer prior.
    The data variant agrees on its stated required-root-margin subset only.
    Neither agreement nor source reconstruction proves physical existence.
    """
    meta=dict(optical_record_evaluations=0,physical_state_evaluations=0,
        optical_forward_calls=0,optical_contractor_visits=0,physical_existence_proved=False,
        optical_expression_evaluations=0)
    try:
        if (not isinstance(graph,ReducedTransferGraph) or type(graph.n_samples) is not int or
            not 1<=graph.n_samples<=200):raise ValueError('Actual source with one to200 exact-grid samples required')
        if type(max_nodes) is not int or max_nodes<0:raise ValueError('Nonnegative node cap required')
        cell=_recognized_cell(graph,None);source=_fingerprint(graph)
        if len(graph.priors)!=18 or any(prior.variable!=j or
            prior.lower.kind!='rational' or prior.upper.kind!='rational' or
            prior.lower.sign!=1 or prior.upper.sign!=1 or
            (prior.lower.value,prior.upper.value)!=THEOREM_PRIOR_BOUNDS[j]
            for j,prior in enumerate(graph.priors)):
            raise ValueError('Source priors differ from the fixed whole-domain extension theorem')
        rows=_rows(graph.n_samples,row_keys);radius=_radius(data_radius)
        margins=(F(0),F(0),F(0))
        if radius is not None:
            required=exit_margins_from_amplitude(radius)
            margins=(F(0),required['second_chi_lower'],required['third_chi_lower'])
        builder=ExpressionBuilder();inputs={name:builder.input(name) for name in INPUT_NAMES}
        q=tuple(inputs[name] for name in INPUT_NAMES)
        zero=builder.constant(0);one=builder.constant(1)
        clip=builder.clip
        rotors=[];normalizers=[]
        for i in range(3):
            h,a,p=q[i],q[3+i],q[6+i]
            h2=h.square();p2=p.square()
            cstep=(one-h2)/(one+h2);sstep=2*h/(one+h2)
            U=a*(one-p2)/(one+p2);W=2*a*p/(one+p2)
            U=clip(U,-F(1,3),F(1,3));W=clip(W,-F(1,3),F(1,3))
            states=[(U,W)]
            for k in range(1,graph.n_samples):
                U,W=clip(cstep*U-sstep*W,-F(1,3),F(1,3)),clip(sstep*U+cstep*W,-F(1,3),F(1,3))
                states.append((U,W))
            rotors.append(tuple(states))
            normalizers.append(clip((one+a.square()).sqrt(),1,F(211,200)))
        beams=[]
        for axis in range(2):
            beam=q[12+axis]
            norm=clip((one+beam.square()).sqrt(),1,F(9,8))
            beams.append(clip(beam/norm,-F(1,2),F(1,2)))
        cutoffs=tuple((one-builder.constant(m*m)).sqrt() for m in margins)
        outputs={};bindings=[];diagnostics=[]
        g=GAIN;G=GLASS_OFFSET_CAP;S=SLOPE_CAP
        for k,axis in rows:
            x=beams[axis];gains=[];offsets=[];slopes=[]
            for i in range(3):
                U,W=rotors[i][k];V,secondary=(U,W) if axis==0 else (W,U)
                R=normalizers[i]
                Q=clip((one+secondary.square()).sqrt(),1,F(211,200))
                c=clip(Q/R,0,1);s=clip(V/R,-F(1,3),F(1,3))
                B=clip(builder.maximum(zero,q[9+i].square()-x.square()).sqrt(),F(4,5),F(1801,1000))
                raw_tangent=c*x+s*B
                tangent=clip(raw_tangent,-cutoffs[i],cutoffs[i])
                root=clip(builder.maximum(zero,one-tangent.square()).sqrt(),0,1)
                raw_u=clip(c*tangent-s*root,-1,1)
                raw_t=clip(s*tangent+c*root,-1,1)
                D=Q*B-V*x
                E=Q*raw_t-V*raw_u
                td=clip(raw_t,TAU[i],1);Dd=clip(D,F(83,100),F(19,10))
                A=clip(B*E/(td*Dd),0,g)
                Bg=clip(A*x/B,-G[i],G[i])
                T=clip(raw_u/td,-S[i],S[i])
                prefix=f'guard_{k}_{axis}_{i}'
                names=(prefix+'_raw_tangent',prefix+'_raw_t',prefix+'_raw_D',prefix+'_E',prefix+'_chi')
                for name,value in zip(names,(raw_tangent,raw_t,D,E,root)):outputs[name]=value
                diagnostics.append(dict(sample=k,axis=axis,prism=i,outputs=names))
                gains.append(A);offsets.append(Bg);slopes.append(T)
                x=raw_u
            A1,A2,A3=gains;B1,B2,B3=offsets;T1,T2,T3=slopes
            K2=clip(A2*A1,0,g*g);K=clip(A3*K2,0,g**3)
            h2cap=g*G[0]+G[1];hcap=g*h2cap+G[2]
            H2=clip(A2*B1+B2,-h2cap,h2cap);H=clip(A3*H2+B3,-hcap,hcap)
            j2cap=g*S[0]+S[1];jcap=g*j2cap
            J2=clip(A2*T1+T2,-j2cap,j2cap);J=clip(A3*J2,-jcap,jcap)
            beta=6*q[12+axis]*K+3*H
            beta_name=f'beta_{k}_{axis}'
            matrix_names=tuple(f'A_{k}_{axis}_{j}' for j in range(4))
            outputs[beta_name]=beta
            for name,value in zip(matrix_names,(T3,J,K if axis==0 else zero,K if axis==1 else zero)):
                outputs[name]=value
            bindings.append(dict(row_id=f'sample:{k}:axis:{axis}',sample=k,axis=axis,
                actual_output_index=graph.output_indices[k][axis],beta=beta_name,matrix=matrix_names))
        dag=builder.freeze(outputs)
        if len(dag.nodes)>max_nodes:return dict(meta,status='unresolved',reason='node_cap',dag=None)
        declaration=dict(schema=SCHEMA,source_fingerprint=source,source_cell=cell,
            row_keys=rows,data_radius=radius,required_normalized_root_margins=margins,
            input_names=INPUT_NAMES,nonlinear_indices=NONLINEAR,affine_indices=AFFINE,
            input_bounds=tuple(cell[j] for j in NONLINEAR),affine_bounds=NATIVE_AFFINE_BOX,
            source_affine_bounds=tuple(cell[j] for j in AFFINE),full_native_affine_box_retained=True,
            source_extra_constraints_not_certified_by_profile_upper=True,
            row_bindings=tuple(bindings),diagnostic_bindings=tuple(diagnostics),
            dag_fingerprint=dag_fingerprint(dag),sample_count=graph.n_samples,
            rational_sample_step=graph.dt,raw_unit_propagation=True,
            prior_degrees_converted_to_native_membership=False,
            universal_profile_modulus=UNIFORM_PROFILE_MODULUS,
            agreement_scope='transmitted outer-prior points' if radius is None else 'transmitted outer-prior points satisfying required normalized root margins',
            data_cap_verified=False,all18_parameters_retained=True)
        if _fingerprint(graph)!=source:raise ValueError('Source graph changed during compilation')
        return dict(meta,declaration=declaration,fingerprint=_digest(declaration),
            status='ready',dag=dag,node_count=len(dag.nodes))
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError) as error:
        return dict(meta,status='unresolved',reason=str(error),dag=None)


def verify_center_extension(graph,compiled,*,row_keys=None,data_radius=None):
    """Caller binds rows and extension mode; replay reconstructs the actual DAG."""
    try:
        if compiled['status']!='ready':return False
        actual=compile_center_extension(graph,row_keys=row_keys,data_radius=data_radius,
            max_nodes=compiled['node_count'])
        return (actual['status']=='ready' and compiled['declaration']==actual['declaration'] and
            compiled['fingerprint']==actual['fingerprint'] and compiled['node_count']==actual['node_count'] and
            dag_fingerprint(compiled['dag'])==actual['declaration']['dag_fingerprint'] and
            all(compiled[key]==actual[key] for key in ('optical_record_evaluations','physical_state_evaluations',
                'optical_forward_calls','optical_contractor_visits','physical_existence_proved','optical_expression_evaluations')))
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):return False


def _inputs(compiled,inputs):
    declaration=compiled['declaration']
    if not isinstance(inputs,dict) or set(inputs)!=set(INPUT_NAMES):raise ValueError('All fourteen named rational input intervals required')
    result={}
    for name,(lo,hi) in zip(INPUT_NAMES,declaration['input_bounds']):
        supplied=inputs[name]
        pair=tuple(_q(v) for v in supplied) if isinstance(supplied,(list,tuple)) else (_q(supplied),_q(supplied))
        if len(pair)!=2 or not lo<=pair[0]<=pair[1]<=hi:raise ValueError('Input interval leaves source nonlinear bounds: '+name)
        result[name]=pair
    return result


def enclose_extension_coefficients(graph,inputs,*,row_keys=None,data_radius=None,bits=128,
                                   compiled=None,max_nodes=250000,max_operations=1000000,max_rational_bits=16384):
    """Callable validated center/cell oracle; never infer optical membership.

    This is a numerical evaluation entry point. Symbolic-only work must not
    call it on an optical expression program, even at an unphysical center.
    """
    try:
        if compiled is None:compiled=compile_center_extension(graph,row_keys=row_keys,data_radius=data_radius,max_nodes=max_nodes)
        if not verify_center_extension(graph,compiled,row_keys=row_keys,data_radius=data_radius):raise ValueError('Invalid actual-source extension')
        actual_inputs=_inputs(compiled,inputs)
        evaluated=evaluate_dag(compiled['dag'],actual_inputs,bits=bits,max_nodes=max_nodes,
            max_operations=max_operations,max_rational_bits=max_rational_bits)
        if evaluated['status']!='ready':return dict(status='unresolved',reason=evaluated['reason'],coefficient_intervals=None)
        out=evaluated['output_intervals'];bindings=compiled['declaration']['row_bindings']
        coefficients=dict(beta=tuple(out[b['beta']] for b in bindings),
            matrix=tuple(tuple(out[name] for name in b['matrix']) for b in bindings),
            row_ids=tuple(b['row_id'] for b in bindings),
            affine_bounds=compiled['declaration']['affine_bounds'])
        return dict(status='ready',compiled=compiled,evaluation=evaluated,inputs=actual_inputs,
            coefficient_intervals=coefficients,coefficient_fingerprint=_digest(coefficients),
            physical_existence_proved=False,data_cap_verified=False,
            domain='clipped extension over declared nonlinear input intervals',
            original_physical_agreement=compiled['declaration']['agreement_scope'])
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError) as error:
        return dict(status='unresolved',reason=str(error),coefficient_intervals=None)


def verify_extension_enclosure(graph,inputs,certificate,*,row_keys=None,data_radius=None,bits=None):
    """Rebind the numerical proof to caller-owned optical source, inputs and rows."""
    try:
        if certificate['status']!='ready':return False
        compiled=certificate['compiled']
        if not verify_center_extension(graph,compiled,row_keys=row_keys,data_radius=data_radius):return False
        actual_inputs=_inputs(compiled,inputs)
        if actual_inputs!=certificate['inputs'] or not verify_evaluation(compiled['dag'],actual_inputs,certificate['evaluation'],bits=bits):return False
        out=certificate['evaluation']['output_intervals'];bindings=compiled['declaration']['row_bindings']
        coefficients=dict(beta=tuple(out[b['beta']] for b in bindings),
            matrix=tuple(tuple(out[name] for name in b['matrix']) for b in bindings),
            row_ids=tuple(b['row_id'] for b in bindings),affine_bounds=compiled['declaration']['affine_bounds'])
        return (certificate['coefficient_intervals']==coefficients and certificate['coefficient_fingerprint']==_digest(coefficients) and
            certificate['physical_existence_proved'] is False and certificate['data_cap_verified'] is False and
            certificate['domain']=='clipped extension over declared nonlinear input intervals' and
            certificate['original_physical_agreement']==compiled['declaration']['agreement_scope'])
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):return False
