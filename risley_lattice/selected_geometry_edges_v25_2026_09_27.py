"""Source-bound two-edge affine rank guards, without optical evaluation.

The generic enclosure API is for unrelated controls. No numerical optical
wrapper is provided. Symbolic optical compilation proves neither rank nor
the truth of a proposed bound. All original domain nodes survive collection.
"""
from fractions import Fraction as F

from . import center_expression_arithmetic_2026_09_27 as arithmetic
from . import center_extension_compiler_2026_09_27 as extension
from . import hardware_weighted_affine_rank_v24_2026_09_27 as prior
from .rms_curvature_source_v24_2026_09_27 import _collect_many
from .affine_corner_minorant_v14_2026_09_27 import _Builder, _digest
from .output_transmission_margins_2026_09_27 import _fingerprint

SCHEMA='risley.selected_geometry_edges.v25'
ERRORS=(ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError)


def _proposal(keys,edges,axis_weights,column_scales,mass_lower,mass_upper,minor_lower,orientation,trace_upper):
    weights=prior._weights(axis_weights);scales=prior._scales(column_scales)
    if min(weights)<=0 or min(scales)<=0:raise ValueError('Positive weights and column scales required for a full floor proposal')
    edges=tuple(tuple(tuple(k) for k in edge) for edge in edges)
    if len(edges)!=2 or any(len(e)!=2 or e[0]==e[1] for e in edges):raise ValueError('Two nontrivial edges required')
    if any(len(k)!=2 or any(type(v) is not int for v in k) or k not in keys for e in edges for k in e):
        raise ValueError('Edge endpoints must be typed original selected row keys')
    if any(e[0][1]!=e[1][1] for e in edges):raise ValueError('Each edge must lie within one axis')
    if frozenset(edges[0])==frozenset(edges[1]):raise ValueError('Distinct undirected edges required')
    lower=tuple(map(prior._q,mass_lower));upper=tuple(map(prior._q,mass_upper))
    if len(lower)!=2 or len(upper)!=2 or any(not 0<a<=b for a,b in zip(lower,upper)):
        raise ValueError('Two positive ordered mass bounds required')
    omega=prior._q(minor_lower);trace=prior._q(trace_upper)
    if omega<=0 or trace<=0:raise ValueError('Positive minor and trace bounds required')
    if type(orientation) is not int or orientation not in (-1,1):raise ValueError('Typed signed minor orientation required')
    axes=tuple(e[0][1] for e in edges)
    # The cross-axis masses cancel EXACTLY; no artificial denominator remains.
    if axes[0]!=axes[1]:det_lower=weights[0]**2*weights[1]**2*omega**2
    else:
        a=axes[0];det_lower=lower[1-a]*weights[a]**4*omega**2/upper[a]
    floor=27*det_lower/trace**3
    return dict(edges=edges,edge_axes=axes,axis_weights=weights,column_scales=scales,
        mass_lower=lower,mass_upper=upper,minor_lower=omega,orientation=orientation,
        trace_upper=trace,determinant_lower=det_lower,proposed_gram_floor=floor)


def compile_edge_program(source,row_outputs,row_keys,*,sample_count,edges,
        axis_weights=(F(1,2),F(1,2)),column_scales=(1,1,1,1),
        mass_lower=(F(1,16),F(1,16)),mass_upper=(1000,1000),
        minor_lower=F(1,1024),orientation=1,trace_upper=10000,max_nodes=300000):
    fail=dict(schema=SCHEMA+'.program',status='unresolved',reason=None,
        source_binding_verified=False,rank_proved=False,physical_existence_proved=False)
    try:
        if type(max_nodes) is not int or max_nodes<0:raise ValueError('Nonnegative node cap required')
        source=arithmetic._normalize_dag(source);keys=prior._keys(row_keys,sample_count)
        rows=tuple(tuple(r) for r in row_outputs);outs=dict(source.outputs)
        if len(rows)!=len(keys) or any(len(r)!=4 or any(type(n) is not str or n not in outs for n in r) for r in rows):
            raise ValueError('Four named original coefficient outputs required per row')
        for row,key in zip(rows,keys):
            node=source.nodes[outs[row[3-key[1]]]]
            if node.op!='constant' or node.value!=0:raise ValueError('Opposite-axis source column must be structurally zero')
        p=_proposal(keys,edges,axis_weights,column_scales,mass_lower,mass_upper,minor_lower,orientation,trace_upper)
        b=_Builder(source,max_nodes);zero=b.constant(0)
        A=tuple(tuple(arithmetic.Expr(b,outs[n])*r for n,r in zip(row,p['column_scales'])) for row in rows)
        S=tuple(sum((p['axis_weights'][a]*row[2+a].square() for row,key in zip(A,keys) if key[1]==a),zero) for a in range(2))
        trace=sum((p['axis_weights'][key[1]]*sum((x.square() for x in row),zero) for row,key in zip(A,keys)),zero)
        lookup=dict(zip(keys,A));vectors=[]
        for e,a in zip(p['edges'],p['edge_axes']):
            i,j=map(lookup.__getitem__,e)
            vectors.append(tuple(i[2+a]*j[k]-j[2+a]*i[k] for k in range(2)))
        minor=vectors[0][0]*vectors[1][1]-vectors[0][1]*vectors[1][0]
        added={SCHEMA+':minor':minor,SCHEMA+':trace':trace}
        guards=[]
        for a in range(2):
            added[SCHEMA+':mass:'+str(a)]=S[a]
            for side,expr in (('lower',S[a]-p['mass_lower'][a]),('upper',p['mass_upper'][a]-S[a])):
                name=SCHEMA+':guard:mass:'+str(a)+':'+side;added[name]=expr;guards.append(name)
        for label,expr in (('minor',p['orientation']*minor-p['minor_lower']),('trace',p['trace_upper']-trace)):
            name=SCHEMA+':guard:'+label;added[name]=expr;guards.append(name)
        outputs={n:arithmetic.Expr(b,i) for n,i in source.outputs}
        if set(added)&set(outputs):raise ValueError('Reserved output name collision')
        outputs.update(added);dag=b.freeze(outputs)
        context=dict(p,row_outputs=rows,row_keys=keys,sample_count=sample_count,
            source_fingerprint=arithmetic.dag_fingerprint(source),original_prefix_nodes=len(source.nodes),
            guard_names=tuple(guards),new_output_names=tuple(added),minor_coefficient_degree=4,
            no_new_divisions=True,source_binding_verified=False,rank_proved=False,
            full_floor_requires='All six guards nonnegative on the complete original domain')
        return dict(fail,status='ready',dag=dag,context=context,
            settings=dict(max_nodes=max_nodes),fingerprint=_digest(context))
    except ERRORS as error:fail['reason']=str(error);return fail


def verify_edge_program(source,program,row_outputs,row_keys,**kwargs):
    try:
        fresh=compile_edge_program(source,row_outputs,row_keys,**kwargs,**program['settings'])
        return fresh['status']=='ready' and fresh==program and _digest(fresh)==_digest(program)
    except ERRORS:return False


def enclose_generic_edges(source,inputs,row_outputs,row_keys,*,sample_count,edges,
        axis_weights=(F(1,2),F(1,2)),column_scales=(1,1,1,1),
        mass_lower=(F(1,16),F(1,16)),mass_upper=(1000,1000),
        minor_lower=F(1,1024),orientation=1,trace_upper=10000,compiled=None,
        bits=128,max_nodes=300000,max_operations=2000000,max_rational_bits=32768,
        max_collection_terms=256,max_collection_operations=200000):
    """Unrelated generic families ONLY in the authorized v25 controls."""
    fail=dict(status='unresolved',reason=None,rank_proved=False,gram_floor=F(0),
        source_binding_verified=False,actual_optical_rank_proved=False,
        physical_existence_proved=False,full18_recovery_proved=False)
    try:
        kwargs=dict(sample_count=sample_count,edges=edges,axis_weights=axis_weights,column_scales=column_scales,
            mass_lower=mass_lower,mass_upper=mass_upper,minor_lower=minor_lower,orientation=orientation,trace_upper=trace_upper)
        if compiled is None:compiled=compile_edge_program(source,row_outputs,row_keys,max_nodes=max_nodes,**kwargs)
        if not verify_edge_program(source,compiled,row_outputs,row_keys,**kwargs):raise ValueError('Fresh source reconstruction failed')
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
            if lo>hi:raise ArithmeticError('Inconsistent exact-expression enclosures')
            bounds[name]=(lo,hi)
        ready=all(lo>=0 for lo,hi in bounds.values())
        return dict(fail,status='ready',rank_proved=ready,
            gram_floor=compiled['context']['proposed_gram_floor'] if ready else F(0),
            compiled=compiled,collection=collected,evaluation=ev,guard_intervals=bounds,inputs=dict(inputs),
            whole_cell_guards_checked=True,enclosure_settings=dict(bits=bits,max_nodes=max_nodes,
                max_operations=max_operations,max_rational_bits=max_rational_bits,
                max_collection_terms=max_collection_terms,max_collection_operations=max_collection_operations))
    except ERRORS as error:fail['reason']=str(error);return fail


def verify_generic_enclosure(source,inputs,proof,row_outputs,row_keys,**kwargs):
    try:
        fresh=enclose_generic_edges(source,inputs,row_outputs,row_keys,compiled=proof['compiled'],
            **kwargs,**proof['enclosure_settings'])
        return fresh['status']=='ready' and fresh==proof and _digest(fresh)==_digest(proof)
    except ERRORS:return False


def compile_optical_edges(graph,*,edges,row_keys=None,data_radius=None,
        axis_weights=(F(1,2),F(1,2)),column_scales=(1,1,1,1),
        mass_lower=(F(1,16),F(1,16)),mass_upper=(1000,1000),
        minor_lower=F(1,1024),orientation=1,trace_upper=10000,max_nodes=300000):
    """Actual-source symbolic compiler. No observations or physical evaluation."""
    fail=dict(schema=SCHEMA+'.optical',status='unresolved',reason=None,rank_proved=False,
        actual_optical_rank_proved=False,physical_existence_proved=False,full18_recovery_proved=False)
    try:
        src=extension.compile_center_extension(graph,row_keys=row_keys,data_radius=data_radius,max_nodes=max_nodes)
        if src['status']!='ready':raise ValueError(src['reason'])
        d=src['declaration'];rows=tuple(r['matrix'] for r in d['row_bindings'])
        p=compile_edge_program(src['dag'],rows,d['row_keys'],sample_count=d['sample_count'],edges=edges,
            axis_weights=axis_weights,column_scales=column_scales,mass_lower=mass_lower,mass_upper=mass_upper,
            minor_lower=minor_lower,orientation=orientation,trace_upper=trace_upper,max_nodes=max_nodes)
        if p['status']!='ready':raise ValueError(p['reason'])
        declaration=dict(d,all18_parameters_retained=True,source_binding_verified=True,
            full_native_affine_box_retained=True,rank_proved=False,data_cap_verified=False,
            proposal={k:p['context'][k] for k in ('edges','axis_weights','column_scales','mass_lower','mass_upper',
                'minor_lower','orientation','trace_upper','proposed_gram_floor')})
        if _fingerprint(graph)!=d['source_fingerprint']:raise ValueError('Source changed during compilation')
        return dict(fail,status='ready',source=src,program=p,declaration=declaration,
            settings=dict(max_nodes=max_nodes),fingerprint=_digest(declaration))
    except ERRORS as error:fail['reason']=str(error);return fail


def verify_optical_edges(graph,compiled,**kwargs):
    try:
        fresh=compile_optical_edges(graph,**kwargs,**compiled['settings'])
        return fresh['status']=='ready' and fresh==compiled and _digest(fresh)==_digest(compiled)
    except ERRORS:return False
