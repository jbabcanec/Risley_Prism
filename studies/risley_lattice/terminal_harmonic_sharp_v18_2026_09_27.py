"""Sharper v18 terminal harmonic cuts; derived from the frozen v17 kernel.

The v18 reverse-flattening theorem supplies the two changed gain constants.
No optical source is evaluated by this module's controls. The caller's
correlation expression is enclosed over its entire declared input box.
"""
from fractions import Fraction as F

from . import center_expression_arithmetic_2026_09_27 as arithmetic
from . import partial_inner_minorant_v13_2026_09_27 as partial
from . import affine_corner_minorant_v14_2026_09_27 as corners
from . import joint_row_minorant_v15_2026_09_27 as joint

SCHEMA='risley.terminal_harmonic_sharp.v18'
LOWER_GAIN=F(8337,88000)
UPPER_GAIN=F(6)
LOWER_GAP='terminal_harmonic:lower_gap'
UPPER_GAP='terminal_harmonic:upper_gap'


def _context(source,correlation_output,affine_names,distance_name,amplitude_interval,
             sector,selected_samples,original_sample_count,axis_rms):
    names=corners._names(affine_names,source.input_names,4)
    if type(correlation_output) is not str or correlation_output not in dict(source.outputs):
        raise ValueError('Actual correlation output required')
    if type(distance_name) is not str or distance_name not in names:
        raise ValueError('Distance must be one of the four affine coordinates')
    amplitude=partial._pair(amplitude_interval)
    if not 0<=amplitude[0]<=amplitude[1]<=1:raise ValueError('Nonnegative sine-amplitude interval required')
    if type(sector) is not int or sector not in (-1,1):raise ValueError('Closed amplitude-sign sector must be -1 or1')
    if type(original_sample_count) is not int or original_sample_count<1:raise ValueError('Original sample count required')
    samples=tuple(selected_samples)
    if not samples or len(set(samples))!=len(samples) or any(type(k) is not int or not 0<=k<original_sample_count for k in samples):
        raise ValueError('Distinct actual selected sample indices required')
    rms=tuple(partial._q(v) for v in axis_rms)
    if len(rms)!=2 or any(v<0 for v in rms):raise ValueError('Two nonnegative per-axis RMS allowances required')
    return dict(correlation_output=correlation_output,affine_names=names,distance_name=distance_name,
        amplitude_interval=amplitude,sector=sector,selected_samples=samples,
        original_sample_count=original_sample_count,axis_rms=rms,
        noise_squared=original_sample_count*len(samples)*sum(v*v for v in rms))


def compile_terminal_harmonic_gaps(dag,*,correlation_output,affine_names,distance_name,
        amplitude_interval,sector,selected_samples,original_sample_count,axis_rms,max_nodes=650000):
    """Input correlation is C=sum u*(y-F0), WITHOUT sector; we form P=sector*C."""
    source=arithmetic._normalize_dag(dag)
    context=_context(source,correlation_output,affine_names,distance_name,amplitude_interval,
                     sector,selected_samples,original_sample_count,axis_rms)
    out=dict(schema=SCHEMA+'.compile',status='unresolved',reason=None,dag=None,context=context,
        source_dag_fingerprint=arithmetic.dag_fingerprint(source),source_binding_verified=False,
        optical_association_verified=False,physical_existence_proved=False)
    try:
        if type(max_nodes) is not int or max_nodes<0:raise ValueError('Nonnegative node cap required')
        if any(name in dict(source.outputs) for name in (LOWER_GAP,UPPER_GAP)):
            raise ValueError('Reserved harmonic output name collision')
        builder=corners._Builder(source,max_nodes)
        outputs={name:arithmetic.Expr(builder,j) for name,j in source.outputs}
        d=builder.input(distance_name);count=len(context['selected_samples'])
        P=sector*outputs[correlation_output]
        low,high=context['amplitude_interval']
        outputs[LOWER_GAP]=LOWER_GAIN*count*low*d-P
        outputs[UPPER_GAP]=P-UPPER_GAIN*count*high*d
        program=builder.freeze(outputs)
        # The correlation must be jointly affine in the same four inputs.
        # Merely declaring names does not establish this property.
        proof_builder=corners._Builder(program,max_nodes)
        for name in (LOWER_GAP,UPPER_GAP):
            corners._extract(proof_builder,program,dict(program.outputs)[name],context['affine_names'])
        out.update(status='ready',dag=program,node_count=len(program.nodes),
            dag_fingerprint=arithmetic.dag_fingerprint(program),original_prefix_retained=True,
            four_coordinate_affinity_verified=True,
            amplitude_elimination='lower_gap_at_amplitude_lower; upper_gap_at_amplitude_upper',
            settings=dict(max_nodes=max_nodes))
    except (ValueError,TypeError,KeyError,AttributeError,ArithmeticError) as error:
        out['reason']=str(error)
    out['fingerprint']=corners._digest(out)
    return out


def certify_terminal_harmonic(dag,inputs,*,correlation_output,affine_names,distance_name,
        amplitude_interval,sector,selected_samples,original_sample_count,axis_rms,
        bits=128,max_nodes=650000,max_operations=2500000,max_rational_bits=16384,
        max_corner_variants=4,max_terms=8192,max_source_terms=256,
        max_polynomial_operations=1500000,max_degree=64):
    """Enclose gaps from unpolarized C; optical row/output premises stay external."""
    source=arithmetic._normalize_dag(dag);box=partial._box(source,inputs)
    settings=dict(bits=bits,max_nodes=max_nodes,max_operations=max_operations,max_rational_bits=max_rational_bits,
        max_corner_variants=max_corner_variants,max_terms=max_terms,max_source_terms=max_source_terms,
        max_polynomial_operations=max_polynomial_operations,max_degree=max_degree)
    if type(max_corner_variants) is not int or max_corner_variants<0:raise ValueError('Nonnegative whole-variant cap required')
    program=compile_terminal_harmonic_gaps(source,correlation_output=correlation_output,
        affine_names=affine_names,distance_name=distance_name,amplitude_interval=amplitude_interval,
        sector=sector,selected_samples=selected_samples,original_sample_count=original_sample_count,
        axis_rms=axis_rms,max_nodes=max_nodes)
    context=program['context']
    if box[distance_name][0]<=0:raise ValueError('Distance must be strictly positive over the whole box')
    out=dict(schema=SCHEMA+'.certificate',status='unresolved',reason=None,inputs=box,settings=settings,
        context=context,compiled=program,variant_certificates=(),gap_lower_bounds={},relaxation_excluded=False,
        optical_association_verified=False,source_binding_verified=False,
        data_margin_hypotheses_verified=False,actual_optical_exclusion_proved=False,
        full18_recovery_proved=False,physical_existence_proved=False)
    if program['status']!='ready':out['reason']=program['reason'];return out
    names=context['affine_names'];affine_box={name:box[name] for name in names}
    variants=[];lower={};spent=0
    for gap in (LOWER_GAP,UPPER_GAP):
        collected=joint.compile_weighted_rows(program['dag'],row_outputs=(gap,),row_weights=(F(1),),
            max_nodes=max_nodes,max_terms=max_terms,max_source_terms=max_source_terms,
            max_polynomial_operations=max_polynomial_operations,max_rational_bits=max_rational_bits,
            max_degree=max_degree)
        if collected['status']!='ready':
            variants.append(dict(gap=gap,status='unresolved',reason=collected['reason']));continue
        for name in collected['available_outputs']:
            if spent>=max_corner_variants:
                variants.append(dict(gap=gap,variant=name,status='unresolved',reason='whole_variant_cap'));continue
            spent+=1
            variant=collected['factored_dag'] if name==joint.FACTORED else collected['dag']
            cp=corners.compile_affine_corner_program(variant,output_name=name,affine_names=names,
                affine_box=affine_box,retained_affine_names=names[-2:],max_nodes=max_nodes)
            record=dict(gap=gap,variant=name,collection=collected,corner_program=cp,
                        status='unresolved',reason=cp['reason'],evaluation=None)
            if cp['status']=='ready':
                evaluation=arithmetic.evaluate_dag(cp['dag'],box,bits=bits,max_nodes=max_nodes,
                    max_operations=max_operations,max_rational_bits=max_rational_bits)
                record.update(evaluation=evaluation,reason=evaluation['reason'])
                if evaluation['status']=='ready':
                    values=tuple(evaluation['output_intervals'][r['output_name']][0]
                                 for r in cp['declaration']['corner_bindings'])
                    bound=min(values)
                    record.update(status='ready',corner_lower_bounds=values,whole_box_lower=bound)
                    lower[gap]=max(bound,lower.get(gap,bound))
            variants.append(record)
    excluded=any(value>0 and value*value>context['noise_squared'] for value in lower.values())
    out.update(status='ready' if lower else 'unresolved',reason=None if lower else 'no_complete_corner_variant',
        variant_certificates=tuple(variants),gap_lower_bounds=lower,whole_corner_variants_attempted=spent,
        relaxation_excluded=excluded,algebraic_enclosure_verified=bool(lower),
        both_axes_use_original_sample_count=True,amplitude_zero_branch_retained=True)
    return out


def verify_terminal_harmonic(dag,inputs,certificate,*,correlation_output,affine_names,distance_name,
        amplitude_interval,sector,selected_samples,original_sample_count,axis_rms):
    try:
        actual=certify_terminal_harmonic(dag,inputs,correlation_output=correlation_output,
            affine_names=affine_names,distance_name=distance_name,amplitude_interval=amplitude_interval,
            sector=sector,selected_samples=selected_samples,original_sample_count=original_sample_count,
            axis_rms=axis_rms,**certificate['settings'])
        return actual==certificate and corners._digest(actual)==corners._digest(certificate)
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):return False
