"""Joint-weight proposals followed by correlated whole-product verification.

The proposal is untrusted. Both original grouping and exact polynomial
collection are tested, with every original value-domain node retained.
"""
from fractions import Fraction as F
from itertools import product

from . import center_expression_arithmetic_2026_09_27 as arithmetic
from . import partial_inner_minorant_v13_2026_09_27 as partial
from . import affine_corner_minorant_v14_2026_09_27 as corners
from . import cofactor_expression_2026_09_27 as collection

SCHEMA='risley.joint_row_minorant.v15'
FACTORED='joint_weighted:factored'
COLLECTED='joint_weighted:collected'


def _rows(source,row_outputs):
    rows=tuple(row_outputs)
    if not rows or len(rows)>400 or len(set(rows))!=len(rows) or any(type(n) is not str or n not in dict(source.outputs) for n in rows):
        raise ValueError('One to400 distinct actual scalar row outputs required')
    return rows


def compile_multirow_corners(dag,*,row_outputs,affine_names,affine_box,
        retained_affine_names,max_nodes=650000):
    """One original shared DAG plus all16 raw corners of every selected row."""
    out=dict(schema=SCHEMA+'.multirow',status='unresolved',reason=None,dag=None,
        source_binding_verified=False,physical_existence_proved=False)
    try:
        source=arithmetic._normalize_dag(dag);rows=_rows(source,row_outputs)
        if type(max_nodes) is not int or max_nodes<0:raise ValueError('Nonnegative node cap required')
        names,box,retained=corners._affine_context(source,affine_names,affine_box,retained_affine_names)
        builder=corners._Builder(source,max_nodes);outputs={n:arithmetic.Expr(builder,j) for n,j in source.outputs}
        bindings=[]
        for row_index,row in enumerate(rows):
            source_index=dict(source.outputs)[row]
            parts=corners._extract(builder,source,source_index,names)
            plan=corners._substitution_plan(source,source_index,names)
            row_bindings=[]
            for c,bits in enumerate(product((0,1),repeat=4)):
                point=tuple(box[n][bit] for n,bit in zip(names,bits))
                name=f'joint_row_corner:{row_index}:{c}'
                if name in outputs:raise ValueError('Reserved multirow output collision')
                value=corners._substitute_corner(builder,source,source_index,names,point,plan)
                outputs[name]=value
                row_bindings.append(dict(index=c,corner_bits=bits,affine_corner=point,
                    source_corner=tuple(point[names.index(n)] for n in retained),output_name=name,output_node=value.index))
            bindings.append(dict(row_output=row,row_index=row_index,
                affinity_coefficient_nodes=tuple(v.index for v in parts),corners=tuple(row_bindings)))
        program=builder.freeze(outputs)
        d=dict(original_dag_fingerprint=arithmetic.dag_fingerprint(source),row_outputs=rows,
            affine_names=names,affine_box=box,retained_affine_names=retained,
            row_corner_bindings=tuple(bindings),original_node_count=len(source.nodes),
            original_prefix_retained=True,all_rows_share_one_affine_box=True,
            all16_corners_per_row=True,weights_uninstantiated=True,
            dag_fingerprint=arithmetic.dag_fingerprint(program))
        out.update(status='ready',dag=program,node_count=len(program.nodes),declaration=d,
            settings=dict(max_nodes=max_nodes),fingerprint=corners._digest(d))
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError) as error:out['reason']=str(error)
    return out


def compile_weighted_rows(dag,*,row_outputs,row_weights,max_nodes=650000,max_terms=8192,
        max_source_terms=256,max_polynomial_operations=1500000,max_rational_bits=16384,max_degree=64):
    """Compile one exact rational proposal, preserving grouped and collected forms.

    Source expansion may use exact-node atoms. Global collection failure
    leaves the complete factored expression available, never a partial sum.
    """
    source=arithmetic._normalize_dag(dag);rows=_rows(source,row_outputs)
    weights=tuple(partial._q(v) for v in row_weights)
    if len(weights)!=len(rows) or sum(abs(v) for v in weights)>1:raise ValueError('Aligned exact row weights with L1 norm<=1 required')
    settings=collection._settings(max_nodes,max_terms,max_source_terms,max_polynomial_operations,max_rational_bits,max_degree)
    out=dict(schema=SCHEMA+'.weighted',status='unresolved',reason=None,dag=None,
        row_outputs=rows,row_weights=weights,settings=settings,
        source_dag_fingerprint=arithmetic.dag_fingerprint(source),
        collection_status='unresolved',collection_reason=None,
        source_binding_verified=False,physical_existence_proved=False)
    try:
        if FACTORED in dict(source.outputs) or COLLECTED in dict(source.outputs):raise ValueError('Reserved weighted output collision')
        emit=collection._Emitter(source.nodes,settings)
        if len(source.nodes)>max_nodes:raise collection._Limit('node_limit')
        total=emit.constant(0);indices=tuple(dict(source.outputs)[name] for name in rows)
        for weight,index in zip(weights,indices):
            term=emit.mul(emit.constant(weight),index)
            total=emit.add(total,term)
        outputs=source.outputs+((FACTORED,total),)
        raw=arithmetic._normalize_dag(arithmetic.ExpressionDAG(tuple(emit.nodes),source.input_names,outputs))
        # Collection occurs in a separate emitter and is transactional.
        engine=collection._PolynomialEngine(settings)
        try:
            required=tuple(index for weight,index in zip(weights,indices) if weight)
            cache=engine.source_polynomials(source.nodes,required);polynomial={}
            for weight,index in zip(weights,indices):
                if weight:polynomial=engine.add(polynomial,engine.scale(cache[index],weight))
            collected_emit=collection._Emitter(raw.nodes,settings)
            collected_index=collected_emit.polynomial(polynomial)
            program=arithmetic._normalize_dag(arithmetic.ExpressionDAG(tuple(collected_emit.nodes),raw.input_names,raw.outputs+((COLLECTED,collected_index),)))
            out.update(collection_status='ready',collected_polynomial=tuple(sorted(polynomial.items())),
                source_atom_fallbacks=tuple(engine.fallbacks),polynomial_operations=engine.operations)
        except collection._Limit as error:
            program=raw
            out.update(collection_reason=str(error),collected_polynomial=None,
                source_atom_fallbacks=tuple(engine.fallbacks),polynomial_operations=engine.operations)
        out.update(status='ready',dag=program,factored_dag=raw,node_count=len(program.nodes),
            factored_node_count=len(raw.nodes),
            available_outputs=tuple(name for name in (FACTORED,COLLECTED) if name in dict(program.outputs)),
            original_prefix_retained=True,dag_fingerprint=arithmetic.dag_fingerprint(program))
    except (collection._Limit,ValueError,TypeError,KeyError,ArithmeticError) as error:out['reason']=str(error)
    out['fingerprint']=corners._digest(out)
    return out


def _proposal(row_ids,proposal):
    ids=tuple(row_ids)
    if not ids or len(set(ids))!=len(ids) or any(type(s) is not str for s in ids):raise ValueError('Distinct caller-owned row IDs required')
    if not isinstance(proposal,dict) or tuple(proposal.get('row_ids',()))!=ids or any(type(s) is not str for s in proposal['row_ids']):
        raise ValueError('Proposal row IDs differ from actual ordered row mapping')
    weights=tuple(partial._q(v) for v in proposal['row_weights'])
    slopes=tuple(partial._q(v) for v in proposal['common_slopes'])
    if len(weights)!=len(ids) or len(slopes)!=5 or sum(abs(v) for v in weights)>1:
        raise ValueError('Normalized exact row weights and five common slopes required')
    return dict(row_ids=ids,row_weights=weights,common_slopes=slopes)


def certify_joint_row_proposal(dag,inputs,proposal,*,row_ids,row_outputs,
        affine_names,retained_affine_names,wedge_names,wedge_anchor,
        bits=128,max_nodes=650000,max_operations=2200000,max_rational_bits=16384,
        max_jet_entries=4500000,max_corner_calls=32,max_terms=8192,max_source_terms=256,
        max_polynomial_operations=1500000,max_degree=64):
    """Fresh whole-product checking; proposal objectives/statuses are ignored."""
    source=arithmetic._normalize_dag(dag);box=partial._box(source,inputs)
    rows=_rows(source,row_outputs);chosen=_proposal(row_ids,proposal)
    if len(rows)!=len(chosen['row_ids']):raise ValueError('Row IDs and outputs must align')
    wedge=corners._names(wedge_names,source.input_names,3)
    retained=corners._names(retained_affine_names,source.input_names,2)
    if type(max_corner_calls) is not int or max_corner_calls<0:raise ValueError('Nonnegative corner-call budget required')
    settings=dict(bits=bits,max_nodes=max_nodes,max_operations=max_operations,max_rational_bits=max_rational_bits,
        max_jet_entries=max_jet_entries,max_corner_calls=max_corner_calls,max_terms=max_terms,
        max_source_terms=max_source_terms,max_polynomial_operations=max_polynomial_operations,max_degree=max_degree)
    program=compile_weighted_rows(source,row_outputs=rows,row_weights=chosen['row_weights'],max_nodes=max_nodes,
        max_terms=max_terms,max_source_terms=max_source_terms,max_polynomial_operations=max_polynomial_operations,
        max_rational_bits=max_rational_bits,max_degree=max_degree)
    out=dict(schema=SCHEMA+'.certificate',status='unresolved',reason=None,
        proposal=chosen,inputs=box,row_outputs=rows,wedge_names=wedge,retained_affine_names=retained,
        affine_names=tuple(affine_names),wedge_anchor=wedge_anchor,settings=settings,
        weighted_program=program,variant_certificates=(),minorant=None,corner_calls=0,
        source_binding_verified=False,physical_existence_proved=False,
        rowwise_proposal_bound_used_as_proof=False,whole_original_product_required=True)
    if program['status']!='ready':out['reason']=program['reason'];return out
    a=dict(zip(wedge,chosen['common_slopes'][:3]));s=dict(zip(retained,chosen['common_slopes'][3:]))
    variants=[];accepted=[];spent=0
    for name in program['available_outputs']:
        if spent+16>max_corner_calls:
            variants.append(dict(output_name=name,status='unresolved',reason='insufficient remaining all16-corner budget',certificate=None))
            continue
        variant_dag=program['factored_dag'] if name==FACTORED else program['dag']
        proof=corners.certify_affine_corner_minorant(variant_dag,box,output_name=name,
            affine_names=affine_names,retained_affine_names=retained,inner_names=wedge,
            anchor=wedge_anchor,wedge_slopes=a,source_slopes=s,bits=bits,max_nodes=max_nodes,
            max_operations=max_operations,max_rational_bits=max_rational_bits,max_jet_entries=max_jet_entries)
        spent+=len(proof['corner_proofs'])
        variants.append(dict(output_name=name,status=proof['status'],reason=proof['reason'],certificate=proof))
        if proof['status']=='ready':accepted.append((proof['combination']['constant'],name))
    out.update(variant_certificates=tuple(variants),corner_calls=spent)
    if accepted:
        constant,name=max(accepted)
        slopes=dict(a);slopes.update(s)
        lower=constant+sum(min(slopes[n]*box[n][0],slopes[n]*box[n][1]) for n in wedge+retained)
        out.update(status='ready',minorant=dict(constant=constant,coefficients=slopes,
            whole_box_lower=lower,selected_variant=name),enclosure_provenance_verified=True)
    else:out.update(reason='no complete verified variant',enclosure_provenance_verified=False)
    return out


def verify_joint_row_proposal(dag,inputs,proposal,certificate,*,row_ids,row_outputs,
        affine_names,retained_affine_names,wedge_names,wedge_anchor,bits=None):
    try:
        settings=certificate['settings']
        if bits is not None and (type(bits) is not int or settings['bits']!=bits):return False
        actual=certify_joint_row_proposal(dag,inputs,proposal,row_ids=row_ids,row_outputs=row_outputs,
            affine_names=affine_names,retained_affine_names=retained_affine_names,
            wedge_names=wedge_names,wedge_anchor=wedge_anchor,**settings)
        return actual==certificate and corners._digest(actual)==corners._digest(certificate)
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):return False
