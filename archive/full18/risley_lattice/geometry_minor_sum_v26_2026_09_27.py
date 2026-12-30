"""Source-bound finite squared geometry-minor guards; no optical evaluator.

The numerical enclosure interface is for unrelated generic controls. Optical
compilation only authenticates the source and its agreement obligations.
"""
from fractions import Fraction as F

from . import center_expression_arithmetic_2026_09_27 as arithmetic
from . import center_extension_compiler_2026_09_27 as extension
from . import hardware_weighted_affine_rank_v24_2026_09_27 as prior
from .rms_curvature_source_v24_2026_09_27 import _collect_many
from .affine_corner_minorant_v14_2026_09_27 import _Builder, _digest
from .output_transmission_margins_2026_09_27 import _fingerprint

SCHEMA='risley.geometry_minor_sum.v26'
ERRORS=(ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError)


def four_axis_pairs(terminal_samples,middle_samples):
    """All four axis choices for two distinct fixed undirected sample pairs."""
    t,m=tuple(terminal_samples),tuple(middle_samples)
    if any(len(e)!=2 or any(type(i) is not int or i<0 for i in e) or e[0]==e[1] for e in (t,m)):
        raise ValueError('Two nontrivial typed sample pairs required')
    if frozenset(t)==frozenset(m):raise ValueError('Distinct undirected sample pairs required')
    return tuple((tuple((i,a) for i in t),tuple((i,b) for i in m)) for a in range(2) for b in range(2))


def _proposal(keys,edge_pairs,axis_weights,column_scales,mass_lower,mass_upper,determinant_lower,trace_upper):
    weights=prior._weights(axis_weights);scales=prior._scales(column_scales)
    if min(weights)<=0 or min(scales)<=0:
        raise ValueError('Positive weights and scales required for a full four-column floor')
    pairs=[]
    for pair in edge_pairs:
        pair=tuple(pair)
        if len(pair)!=2:raise ValueError('Each minor needs exactly two edges')
        normalized=[]
        for edge in pair:
            edge=tuple(tuple(key) for key in edge)
            if len(edge)!=2 or edge[0]==edge[1]:raise ValueError('Nontrivial two-endpoint edges required')
            if any(len(k)!=2 or any(type(v) is not int for v in k) or k not in keys for k in edge):
                raise ValueError('Typed selected original row keys required')
            if edge[0][1]!=edge[1][1]:raise ValueError('Each edge must remain within one axis')
            normalized.append(tuple(sorted(edge)))
        normalized=tuple(sorted(normalized))
        if normalized[0]==normalized[1]:raise ValueError('Distinct undirected edges required within a minor')
        if normalized in pairs:raise ValueError('Repeated unordered pair of undirected edges would double count')
        pairs.append(normalized)
    if not pairs:raise ValueError('Nonempty finite minor selection required')
    pairs=tuple(sorted(pairs))
    lower=tuple(map(prior._q,mass_lower));upper=tuple(map(prior._q,mass_upper))
    if len(lower)!=2 or len(upper)!=2 or any(not 0<x<=y for x,y in zip(lower,upper)):
        raise ValueError('Two positive ordered source-mass proposals required')
    delta=prior._q(determinant_lower);trace=prior._q(trace_upper)
    if delta<=0 or trace<=0:raise ValueError('Positive determinant and trace proposals required')
    axes=tuple(tuple(edge[0][1] for edge in pair) for pair in pairs)
    coefficients=tuple(weights[0]**2*weights[1]**2 if a!=b else lower[1-a]*weights[a]**4/upper[a] for a,b in axes)
    return dict(edge_pairs=pairs,pair_axes=axes,pair_coefficients=coefficients,
        axis_weights=weights,column_scales=scales,mass_lower=lower,mass_upper=upper,
        determinant_lower=delta,trace_upper=trace,proposed_gram_floor=27*delta/trace**3)


def compile_minor_sum_program(source,row_outputs,row_keys,*,sample_count,edge_pairs,
        axis_weights=(F(1,2),F(1,2)),column_scales=(1,1,1,1),
        mass_lower=(F(1,16),F(1,16)),mass_upper=(1000,1000),
        determinant_lower=F(1,1024),trace_upper=10000,max_nodes=300000):
    fail=dict(schema=SCHEMA+'.program',status='unresolved',reason=None,
        source_binding_verified=False,rank_proved=False,physical_existence_proved=False)
    try:
        if type(max_nodes) is not int or max_nodes<0:raise ValueError('Nonnegative typed node cap required')
        source=arithmetic._normalize_dag(source);keys=prior._keys(row_keys,sample_count)
        rows=tuple(tuple(row) for row in row_outputs);outs=dict(source.outputs)
        if len(rows)!=len(keys) or any(len(row)!=4 or any(type(n) is not str or n not in outs for n in row) for row in rows):
            raise ValueError('Four named coefficient outputs per original selected row required')
        for row,key in zip(rows,keys):
            node=source.nodes[outs[row[3-key[1]]]]
            if node.op!='constant' or node.value!=0:raise ValueError('Opposite-axis source column must be structurally zero')
        p=_proposal(keys,edge_pairs,axis_weights,column_scales,mass_lower,mass_upper,determinant_lower,trace_upper)
        b=_Builder(source,max_nodes);zero=b.constant(0)
        A=tuple(tuple(arithmetic.Expr(b,outs[n])*scale for n,scale in zip(row,p['column_scales'])) for row in rows)
        lookup=dict(zip(keys,A))
        masses=tuple(sum((p['axis_weights'][a]*row[2+a].square() for row,key in zip(A,keys) if key[1]==a),zero) for a in range(2))
        trace=sum((p['axis_weights'][key[1]]*sum((x.square() for x in row),zero) for row,key in zip(A,keys)),zero)
        edge_vectors={}
        for pair in p['edge_pairs']:
            for edge in pair:
                if edge in edge_vectors:continue
                a=edge[0][1];i,j=map(lookup.__getitem__,edge)
                edge_vectors[edge]=tuple(i[2+a]*j[k]-j[2+a]*i[k] for k in range(2))
        minors=[]
        for e,f in p['edge_pairs']:
            ve,vf=edge_vectors[e],edge_vectors[f]
            minors.append(ve[0]*vf[1]-ve[1]*vf[0])
        weighted=sum((coeff*minor.square() for coeff,minor in zip(p['pair_coefficients'],minors)),zero)
        added={SCHEMA+':weighted_minor_sum':weighted,SCHEMA+':trace':trace}
        added.update({SCHEMA+':minor:'+str(i):minor for i,minor in enumerate(minors)})
        guards=[]
        for a in range(2):
            added[SCHEMA+':mass:'+str(a)]=masses[a]
            for side,expr in (('lower',masses[a]-p['mass_lower'][a]),('upper',p['mass_upper'][a]-masses[a])):
                name=SCHEMA+':guard:mass:'+str(a)+':'+side;added[name]=expr;guards.append(name)
        for label,expr in (('sum',weighted-p['determinant_lower']),('trace',p['trace_upper']-trace)):
            name=SCHEMA+':guard:'+label;added[name]=expr;guards.append(name)
        outputs={n:arithmetic.Expr(b,i) for n,i in source.outputs}
        if set(added)&set(outputs):raise ValueError('Reserved output collision')
        outputs.update(added);dag=b.freeze(outputs)
        context=dict(p,row_outputs=rows,row_keys=keys,sample_count=sample_count,
            source_fingerprint=arithmetic.dag_fingerprint(source),original_prefix_nodes=len(source.nodes),
            guard_names=tuple(guards),new_output_names=tuple(added),coefficient_minor_degree=4,
            weighted_sum_coefficient_degree=8,distinct_unordered_edge_pairs=True,
            orientation_independent=True,no_new_divisions=True,source_binding_verified=False,rank_proved=False,
            full_floor_requires='All six guards nonnegative on the complete original domain')
        return dict(fail,status='ready',dag=dag,context=context,settings=dict(max_nodes=max_nodes),fingerprint=_digest(context))
    except ERRORS as error:fail['reason']=str(error);return fail


def verify_minor_sum_program(source,program,row_outputs,row_keys,**kwargs):
    try:
        fresh=compile_minor_sum_program(source,row_outputs,row_keys,**kwargs,**program['settings'])
        return fresh['status']=='ready' and fresh==program and _digest(fresh)==_digest(program)
    except ERRORS:return False


def enclose_generic_minor_sum(source,inputs,row_outputs,row_keys,*,sample_count,edge_pairs,
        axis_weights=(F(1,2),F(1,2)),column_scales=(1,1,1,1),
        mass_lower=(F(1,16),F(1,16)),mass_upper=(1000,1000),
        determinant_lower=F(1,1024),trace_upper=10000,compiled=None,
        bits=128,max_nodes=300000,max_operations=2000000,max_rational_bits=32768,
        max_collection_terms=256,max_collection_operations=200000):
    """Unrelated generic families only; no numerical optical wrapper exists."""
    fail=dict(status='unresolved',reason=None,rank_proved=False,gram_floor=F(0),
        source_binding_verified=False,actual_optical_rank_proved=False,
        physical_existence_proved=False,full18_recovery_proved=False)
    try:
        source=arithmetic._normalize_dag(source)
        kwargs=dict(sample_count=sample_count,edge_pairs=edge_pairs,axis_weights=axis_weights,column_scales=column_scales,
            mass_lower=mass_lower,mass_upper=mass_upper,determinant_lower=determinant_lower,trace_upper=trace_upper)
        if compiled is None:compiled=compile_minor_sum_program(source,row_outputs,row_keys,max_nodes=max_nodes,**kwargs)
        if not verify_minor_sum_program(source,compiled,row_outputs,row_keys,**kwargs):raise ValueError('Fresh complete source reconstruction failed')
        if type(inputs) is not dict or set(inputs)!=set(source.input_names):raise ValueError('Complete original input map required')
        if any(type(x) is not int or x<0 for x in (max_collection_terms,max_collection_operations)):
            raise ValueError('Nonnegative typed collection limits required')
        names=compiled['context']['guard_names']
        collected=_collect_many(compiled['dag'],names,max_nodes=max_nodes,max_collection_terms=max_collection_terms,
            max_collection_operations=max_collection_operations,max_rational_bits=max_rational_bits)
        ev=arithmetic.evaluate_dag(collected['dag'],inputs,bits=bits,max_nodes=max_nodes,
            max_operations=max_operations,max_rational_bits=max_rational_bits,include_trace=False)
        if ev['status']!='ready':raise ArithmeticError(ev['reason'])
        alternate=dict(collected['outputs']);bounds={}
        for name in names:
            choices=[ev['output_intervals'][name]]
            if name in alternate:choices.append(ev['output_intervals'][alternate[name]])
            lo=max(x[0] for x in choices);hi=min(x[1] for x in choices)
            if lo>hi:raise ArithmeticError('Inconsistent equivalent-expression enclosures')
            bounds[name]=(lo,hi)
        proved=all(lo>=0 for lo,hi in bounds.values())
        return dict(fail,status='ready',rank_proved=proved,
            gram_floor=compiled['context']['proposed_gram_floor'] if proved else F(0),
            compiled=compiled,collection=collected,evaluation=ev,guard_intervals=bounds,inputs=dict(inputs),
            whole_cell_guards_checked=True,enclosure_settings=dict(bits=bits,max_nodes=max_nodes,
                max_operations=max_operations,max_rational_bits=max_rational_bits,
                max_collection_terms=max_collection_terms,max_collection_operations=max_collection_operations))
    except ERRORS as error:fail['reason']=str(error);return fail


def verify_generic_enclosure(source,inputs,proof,row_outputs,row_keys,**kwargs):
    try:
        fresh=enclose_generic_minor_sum(source,inputs,row_outputs,row_keys,compiled=proof['compiled'],
            **kwargs,**proof['enclosure_settings'])
        return fresh['status']=='ready' and fresh==proof and _digest(fresh)==_digest(proof)
    except ERRORS:return False


def compile_optical_minor_sum(graph,*,edge_pairs,row_keys=None,data_radius=None,
        axis_weights=(F(1,2),F(1,2)),column_scales=(1,1,1,1),
        mass_lower=(F(1,16),F(1,16)),mass_upper=(1000,1000),
        determinant_lower=F(1,1024),trace_upper=10000,max_nodes=300000):
    """Actual-source symbolic construction only; agreement premises persist."""
    fail=dict(schema=SCHEMA+'.optical',status='unresolved',reason=None,rank_proved=False,
        actual_optical_rank_proved=False,physical_existence_proved=False,full18_recovery_proved=False)
    try:
        src=extension.compile_center_extension(graph,row_keys=row_keys,data_radius=data_radius,max_nodes=max_nodes)
        if src['status']!='ready':raise ValueError(src['reason'])
        d=src['declaration'];rows=tuple(r['matrix'] for r in d['row_bindings'])
        program=compile_minor_sum_program(src['dag'],rows,d['row_keys'],sample_count=d['sample_count'],edge_pairs=edge_pairs,
            axis_weights=axis_weights,column_scales=column_scales,mass_lower=mass_lower,mass_upper=mass_upper,
            determinant_lower=determinant_lower,trace_upper=trace_upper,max_nodes=max_nodes)
        if program['status']!='ready':raise ValueError(program['reason'])
        declaration=dict(d,all18_parameters_retained=True,source_binding_verified=True,
            full_native_affine_box_retained=True,rank_proved=False,data_cap_verified=False,
            phase_uniform_minor_selection_supported=True,actual_return_premises_verified=False,
            proposal={k:program['context'][k] for k in ('edge_pairs','pair_coefficients','axis_weights','column_scales',
                'mass_lower','mass_upper','determinant_lower','trace_upper','proposed_gram_floor')})
        if _fingerprint(graph)!=d['source_fingerprint']:raise ValueError('Source changed during compilation')
        return dict(fail,status='ready',source=src,program=program,declaration=declaration,
            settings=dict(max_nodes=max_nodes),fingerprint=_digest(declaration))
    except ERRORS as error:fail['reason']=str(error);return fail


def verify_optical_minor_sum(graph,compiled,**kwargs):
    try:
        fresh=compile_optical_minor_sum(graph,**kwargs,**compiled['settings'])
        return fresh['status']=='ready' and fresh==compiled and _digest(fresh)==_digest(compiled)
    except ERRORS:return False
