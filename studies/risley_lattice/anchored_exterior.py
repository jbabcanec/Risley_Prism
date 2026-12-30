"""Exact source-position elimination in full-prior optical exterior queries.

For each prism L_j p_j=M_j p_(j-1)+O_j with M_j=r_j E_j B_j>0.
Composition gives L z=M source+Q. One bounded observed output per axis
therefore reconstructs source=(L_anchor*z_anchor-Q_anchor)/M_anchor.
The positive denominator follows from the existing strict roots; there is no
rank-zero exceptional branch. Internal positions and both source variables
are eliminated, while their full priors and accuracy predicates remain.

Only angular prior/accuracy caps use the sound rational outer/inner relaxation
from exterior_relaxation. UNSAT is sufficient; SAT remains relaxation-only.
This module never asserts candidate compatibility or complete recovery.
"""
from fractions import Fraction as F
import hashlib
from pathlib import Path
import re

from . import exact_smt_graph as optical
from . import exact_native_accuracy as native
from . import exact_real_backend as backend
from . import exterior_relaxation as relaxation
from .global_decision import _inputs, _pair, GRID, MODEL


def _source_hashes():
    result=relaxation._source_hashes()
    path=Path(__file__).resolve()
    result['risley_lattice/anchored_exterior.py']=hashlib.sha256(path.read_bytes()).hexdigest()
    return result


class _Expressions:
    def __init__(self):
        self.rows=[]
        self.used=set()
    def expression(self,op,*children):
        if len(children)==1 and op in ('+','*'):
            return children[0]
        name=f'anchored_expression_{len(self.rows)}'
        self.rows.append(dict(name=name,op=op,children=children,
                             body=f'({op} {" ".join(children)})'))
        self.used.update(children)
        return name
    def add(self,*args):return self.expression('+',*args)
    def mul(self,*args):return self.expression('*',*args)
    def sub(self,a,b):return self.expression('-',a,b)


def _transfer_parts(meta):
    """Extract the three exact affine coefficients from exporter DAG shapes.

    Structural assertions fail closed if the frozen exporter's formulas change.
    Nothing is fitted or differentiated numerically.
    """
    definitions={row['name']:row for row in meta['definitions']}
    constraints={row['label']:row for row in meta['constraints']}
    def children(name,op,length):
        row=definitions[name]
        if row['op']!=op or len(row['children'])!=length:
            raise AssertionError('Unexpected exact transfer expression shape')
        return row['children']
    result={}
    for record in meta['records']:
        k=record['index']
        for axis_record in record['axes']:
            axis=axis_record['axis']
            parts=[]
            for j in range(1,4):
                row=constraints[f'{axis}_{k}_{j}:local_transfer']
                z,d,position=children(row['left'],'*',3)
                first,second=children(row['right'],'+',2)
                r,e,inner=children(first,'*',3)
                b_position,three_x=children(inner,'+',2)
                b,previous=children(b_position,'*',2)
                three,x=children(three_x,'*',2)
                geometry,xnext,d_again=children(second,'*',3)
                mapping=meta['physical_symbol_mapping']
                if j==1:
                    initial_source,initial_beam=children(previous,'+',2)
                    six,beam=children(initial_beam,'*',2)
                    if (initial_source!=mapping['source_'+axis] or six!='6'
                            or beam!=mapping['b_'+axis] or x!=beam):
                        raise AssertionError('Unexpected initial source/beam transfer binding')
                elif previous!=axis_record['local_positions'][j-2]:
                    raise AssertionError('Unexpected predecessor position in transfer chain')
                if (three!='3' or d_again!=d or position!=axis_record['local_positions'][j-1]
                        or b!=axis_record['positive_roots'][(j-1)*3+1]
                        or e!=axis_record['positive_roots'][(j-1)*3+2]
                        or z!=constraints[f'{axis}_{k}_{j}:forward']['left']
                        or d!=constraints[f'{axis}_{k}_{j}:intersection']['left']
                        or geometry!=mapping['d_W' if j==3 else 'gap']):
                    raise AssertionError('Unexpected exact transfer coefficient binding')
                parts.append(dict(r=r,E=e,B=b,X=x,Xnext=xnext,Z=z,D=d,
                                  geometry=geometry,position=position,previous=previous))
            result[(axis,k)]=parts
    return result


def _compose(meta, expressions, geometry_explicit=True):
    coefficients={}
    for (axis,k),parts in _transfer_parts(meta).items():
        stage=[];offsets=[];slopes=[]
        for part in parts:
            L=expressions.mul(part['Z'],part['D'])
            M=expressions.mul(part['r'],part['E'],part['B'])
            constant=expressions.mul('3',part['r'],part['E'],part['X'])
            slope=expressions.mul(part['Xnext'],part['D'])
            O=expressions.add(constant,expressions.mul(part['geometry'],slope)) if geometry_explicit else None
            offsets.append(constant);slopes.append(slope)
            stage.append((L,M,O))
        (l1,m1,o1),(l2,m2,o2),(l3,m3,o3)=stage
        L=expressions.mul(l1,l2,l3)
        M=expressions.mul(m1,m2,m3)
        C=expressions.add(expressions.mul(m2,m3,offsets[0]),expressions.mul(l1,m3,offsets[1]),
                          expressions.mul(l1,l2,offsets[2]),
                          expressions.mul('6',meta['physical_symbol_mapping']['b_'+axis],M))
        G=expressions.add(expressions.mul(m2,m3,slopes[0]),expressions.mul(l1,m3,slopes[1]))
        W=expressions.mul(l1,l2,slopes[2])
        Q=expressions.add(C,expressions.mul(G,meta['physical_symbol_mapping']['gap']),
                          expressions.mul(W,meta['physical_symbol_mapping']['d_W'])) if geometry_explicit else None
        coefficients[(axis,k)]=dict(L=L,M=M,Q=Q,C=C,G=G,W=W,output=parts[-1]['position'],stage=stage)
    return coefficients


def build_anchored_exterior_query(observations,*,eta,candidate,tolerance,
        sample_indices=None,exterior_sample_indices=None,anchors=None,side=None,
        bits=48,grid=GRID,lift_definitions=True,shared_rotors=True,
        geometry_mode='source_only',geometry_rows=None):
    """Export an exact source-eliminated, angularly relaxed exterior query.

    anchors is a pair of sample indices (x,y), both among the queried samples.
    Each anchor output remains free in its actual observation interval. Sixteen
    original physical coordinates remain explicitly free; the other two are
    reconstructed exactly with their original priors, never calibrated.
    """
    context=_inputs(observations,eta,candidate,tolerance,sample_indices,exterior_sample_indices,grid)
    if type(lift_definitions) is not bool or type(shared_rotors) is not bool:
        raise TypeError('Encoding options must be boolean')
    if side is not None and (not isinstance(side,(tuple,list)) or len(side)!=2
            or type(side[0]) is not int or not 0<=side[0]<18 or side[1] not in ('lower','upper')):
        raise ValueError('side must be None or (coordinate, lower/upper)')
    side=None if side is None else tuple(side)
    anchors=(context['exterior'][0],)*2 if anchors is None else tuple(anchors)
    if len(anchors)!=2 or any(type(k) is not int or k not in context['exterior'] for k in anchors):
        raise ValueError('Both axis anchors must belong to the queried sample set')
    if geometry_mode not in ('source_only','nonsingular','singular'):
        raise ValueError('geometry_mode must be source_only, nonsingular, or singular')
    if geometry_mode!='source_only':
        available=[(axis,k) for axis,anchor in zip(('x','y'),anchors)
                   for k in context['exterior'] if k!=anchor]
        geometry_rows=tuple(available[:2]) if geometry_rows is None else tuple(tuple(v) for v in geometry_rows)
        if len(geometry_rows)!=2 or len(set(geometry_rows))!=2 or any(v not in available for v in geometry_rows):
            raise ValueError('Two distinct nonanchor observation rows are required for geometry elimination')
    graph=optical.export_graph(context['exterior'],prefix='anchored_',
        observations={k:context['record'][k] for k in context['exterior']},eta=context['eta'])
    meta=graph['metadata'];mapping=meta['physical_symbol_mapping']
    if meta['coordinate_prior']!=context['prior']:
        raise AssertionError('Original-prior binding changed')
    bounds=relaxation.rational_prior_bounds(bits)
    expressions=_Expressions()
    coefficients=_compose(meta,expressions,geometry_explicit=geometry_mode!='nonsingular')
    reconstruction={}
    added=[]
    geometry=None;linear_rows={}
    if geometry_mode!='source_only':
        for axis,anchor in zip(('x','y'),anchors):
            a=coefficients[(axis,anchor)]
            for k in context['exterior']:
                if k==anchor:continue
                r=coefficients[(axis,k)]
                A=expressions.sub(expressions.mul(a['M'],r['W']),expressions.mul(r['M'],a['W']))
                B=expressions.sub(expressions.mul(a['M'],r['G']),expressions.mul(r['M'],a['G']))
                C=expressions.sub(expressions.add(expressions.mul(a['M'],r['L'],r['output']),
                                                   expressions.mul(r['M'],a['C'])),
                                   expressions.add(expressions.mul(r['M'],a['L'],a['output']),
                                                   expressions.mul(a['M'],r['C'])))
                linear_rows[(axis,k)]=(A,B,C)
        a1,b1,c1=linear_rows[geometry_rows[0]]
        a2,b2,c2=linear_rows[geometry_rows[1]]
        det=expressions.sub(expressions.mul(a1,b2),expressions.mul(a2,b1))
        geometry=dict(mode=geometry_mode,selected_rows=geometry_rows,determinant=det,
                      complementary_branch_required=True)
        if geometry_mode=='singular':
            added.append(f'(assert (= {det} 0))')
        else:
            added.append(f'(assert (not (= {det} 0)))')
            dnum=expressions.sub(expressions.mul(c1,b2),expressions.mul(c2,b1))
            gnum=expressions.sub(expressions.mul(a1,c2),expressions.mul(a2,c1))
            det2=expressions.mul(det,det)
            geometry.update(distance_numerator=dnum,gap_numerator=gnum,determinant_squared=det2)
            for index,numerator in ((12,dnum),(13,gnum)):
                lo,hi=(F(*q) for q in context['prior']['coordinates'][index]['native_interval'])
                added.extend((f'(assert (>= (* {numerator} {det}) (* {native.rational(lo)} {det2})))',
                              f'(assert (<= (* {numerator} {det}) (* {native.rational(hi)} {det2})))'))
            for A,B,C in linear_rows.values():
                added.append(f'(assert (= (+ (* {A} {dnum}) (* {B} {gnum})) (* {C} {det})))')
    for axis,anchor in zip(('x','y'),anchors):
        row=coefficients[(axis,anchor)]
        denominator=row['M']
        added.append(f'(assert (> {denominator} 0))')
        source_index=16 if axis=='x' else 17
        source_lo,source_hi=(F(*q) for q in context['prior']['coordinates'][source_index]['native_interval'])
        if geometry_mode=='nonsingular':
            remainder=expressions.sub(expressions.mul(row['L'],row['output']),row['C'])
            numerator=expressions.sub(expressions.mul(remainder,det),
                                      expressions.add(expressions.mul(row['G'],gnum),expressions.mul(row['W'],dnum)))
            comparison_numerator=expressions.mul(numerator,det)
            comparison_denominator=expressions.mul(denominator,det2)
            reconstruction[axis]=dict(numerator=numerator,denominator_factors=[denominator,det],
                comparison_numerator=comparison_numerator,positive_comparison_denominator=comparison_denominator,
                anchor_index=anchor,anchor_output=row['output'])
        else:
            numerator=expressions.sub(expressions.mul(row['L'],row['output']),row['Q'])
            comparison_numerator=numerator;comparison_denominator=denominator
            reconstruction[axis]=dict(numerator=numerator,positive_denominator=denominator,
                comparison_numerator=numerator,positive_comparison_denominator=denominator,
                anchor_index=anchor,anchor_output=row['output'])
            for k in context['exterior']:
                if k==anchor:continue
                current=coefficients[(axis,k)]
                left=expressions.mul(denominator,current['L'],current['output'])
                right=expressions.add(expressions.mul(current['M'],numerator),
                                      expressions.mul(denominator,current['Q']))
                added.append(f'(assert (= {left} {right}))')
        added.extend((f'(assert (>= {comparison_numerator} (* {native.rational(source_lo)} {comparison_denominator})))',
                      f'(assert (<= {comparison_numerator} (* {native.rational(source_hi)} {comparison_denominator})))'))
    predicates,clauses=[],[]
    for j,(x,tau,row) in enumerate(zip(context['candidate'],context['tolerance'],context['prior']['coordinates'])):
        lo,hi=(F(*q) for q in row['native_interval'])
        for direction,value,active,op,endpoint in (
                ('lower',x-tau,x-tau>lo,'<',1),('upper',x+tau,x+tau<hi,'>',0)):
            if not active or (side is not None and side!=(j,direction)):continue
            enclosure=relaxation.native_bounds(j,value,bits)
            threshold=enclosure[endpoint]
            if j in (12,13) and geometry_mode=='nonsingular':
                geo_numerator=dnum if j==12 else gnum
                clause=f'({op} (* {geo_numerator} {det}) (* {native.rational(threshold)} {det2}))'
            elif j in (16,17):
                rec=reconstruction['x' if j==16 else 'y']
                clause=f'({op} {rec["comparison_numerator"]} (* {native.rational(threshold)} {rec["positive_comparison_denominator"]}))'
            else:
                clause=f'({op} {mapping[row["transformed_name"]]} {native.rational(threshold)})'
            clauses.append(clause)
            predicates.append(dict(coordinate=j,native_name=row['native_name'],direction=direction,
                original_strict_native_threshold=_pair(value),
                transformed_threshold_enclosure=[_pair(q) for q in enclosure],
                relaxed_strict_transformed_threshold=_pair(threshold),source_reconstructed=j in (16,17)))
    exterior='false' if not clauses else clauses[0] if len(clauses)==1 else '(or '+' '.join(clauses)+')'
    added.append(f'(assert {exterior})')

    removed_symbols={name for name,role in meta['declarations'].items()
                     if role=='shared_algebraic_prior_constant'}
    removed_symbols.update((mapping['source_x'],mapping['source_y']))
    if geometry_mode=='nonsingular':removed_symbols.update((mapping['d_W'],mapping['gap']))
    for record in meta['records']:
        for axis in record['axes']:removed_symbols.update(axis['local_positions'][:-1])
    declarations=[f'(declare-fun {name} () Real)' for name in meta['declarations'] if name not in removed_symbols]
    cap_labels={name+':'+suffix for name in ('wedge','phase_half','speed_step','beam')
                for suffix in ('defining_polynomial','isolating_lower','isolating_upper')}
    required={token for line in added for token in re.findall(r'[A-Za-z_][A-Za-z_0-9]*',line)}
    for row in reversed(expressions.rows):
        if row['name'] in required:required.update(row['children'])
    retained,removed_prior,removed_transfer,removed_rotor=[],[],[],[]
    assertions=[]
    for row in meta['constraints']:
        label=row['label']
        if label in cap_labels or label.endswith((':prior_lower',':prior_upper')):
            removed_prior.append(label)
        elif label.endswith(':local_transfer'):
            removed_transfer.append(label)
        elif shared_rotors and (label.endswith(':rotor') or label.startswith('rotor_denominator_')):
            removed_rotor.append(label)
        else:
            retained.append(label)
            assertions.append(f'(assert {row["smt_expression"]})')
            required.update((row['left'],row['right']))
    if len(removed_prior)!=48 or len(removed_transfer)!=6*len(context['exterior']):
        raise AssertionError('Unexpected original graph deletion set')
    if shared_rotors and len(removed_rotor)!=9*len(context['exterior']):
        raise AssertionError('Unexpected original rotor deletion set')
    for row in reversed(meta['definitions']):
        if row['name'] in required:required.update(row['children'])
    if required & removed_symbols:
        raise AssertionError('Source or internal-position dependence escaped exact elimination')
    definitions,lifted=[],[]
    for row in meta['definitions']:
        if row['name'] not in required:continue
        if lift_definitions:
            declarations.append(f'(declare-fun {row["name"]} () Real)')
            lifted.append(f'(assert (= {row["name"]} {row["smt_body"]}))')
        else:
            definitions.append(f'(define-fun {row["name"]} () Real {row["smt_body"]})')
    for row in expressions.rows:
        if row['name'] not in required:continue
        if lift_definitions:
            declarations.append(f'(declare-fun {row["name"]} () Real)')
            lifted.append(f'(assert (= {row["name"]} {row["body"]}))')
        else:
            definitions.append(f'(define-fun {row["name"]} () Real {row["body"]})')
    if shared_rotors:
        rd,ra=relaxation._shared_rotors(meta,bounds)
        declarations.extend(rd);assertions.extend(ra)
    for j,(row,(lo,hi)) in enumerate(zip(context['prior']['coordinates'],bounds)):
        if j in (16,17) or (geometry_mode=='nonsingular' and j in (12,13)):continue
        name=mapping[row['transformed_name']]
        assertions.extend((f'(assert (>= {name} {native.rational(lo)}))',
                           f'(assert (<= {name} {native.rational(hi)}))'))
    text='\n'.join(['(set-logic QF_NRA)']+declarations+definitions+lifted+assertions+added)+'\n'
    if 'cap_' in text or mapping['source_x'] in text or mapping['source_y'] in text:
        raise AssertionError('An eliminated symbol escaped')
    output_names=[reconstruction[a]['anchor_output'] for a in ('x','y')]
    if geometry_mode=='nonsingular':
        output_names.extend(coefficients[row]['output'] for row in geometry_rows)
    return dict(smt2=text,model_names=[n for n in graph['physical_variables'] if n not in removed_symbols]
        +list(dict.fromkeys(output_names)),
        query_sha256=hashlib.sha256(text.encode()).hexdigest(),
        input_binding=dict(context['binding'],anchor_indices=anchors,selected_side=side,
                           relaxation_bits=bits,lift_definitions=lift_definitions,shared_rotors=shared_rotors,
                           geometry_mode=geometry_mode,geometry_rows=geometry_rows),
        original_input_sha256=context['input_sha256'],source_hashes=_source_hashes(),
        graph_source_hashes=meta['source_hashes'],model=MODEL,clock=GRID,
        full_original_prior=True,physical_parameters_fixed=0,physical_unknowns=18,
        explicitly_retained_physical_coordinates=14 if geometry_mode=='nonsingular' else 16,
        exactly_reconstructed_source_coordinates=2,geometry_reconstruction=geometry,
        source_reconstruction=reconstruction,native_exterior_sides=predicates,
        empty_selected_exterior=not predicates,prior_containment_only=not predicates and side is None,
        sample_indices=list(context['exterior']),
        graph_audit=dict(removed_prior_constraints=removed_prior,
            exactly_eliminated_transfer_constraints=removed_transfer,
            exactly_replaced_rotor_constraints=removed_rotor,preserved_original_constraints=retained,
            eliminated_declared_symbols=sorted(removed_symbols),declarations=len(declarations),
            definitions=len(definitions),assertions=len(lifted)+len(assertions)+len(added),
            positive_anchor_denominator='Product of three r*E*B factors, each strictly positive',
            omitted_determinant_or_rank_branches=geometry_mode!='source_only',
            branch_coverage='Both nonsingular and singular queries required' if geometry_mode!='source_only' else 'No exceptional branch'),
        interpretation='UNSAT excludes only this determinant branch when split; both branches required. SAT is angular-relaxation only; candidate existence is separate')


def exclude_anchored_exterior(observations,*,timeout_ms=5000,memory_mb=512,hard_wall_seconds=10,**kwargs):
    query=build_anchored_exterior_query(observations,**kwargs)
    if query['empty_selected_exterior']:
        result=dict(status='unsat',method='empty_native_exterior_by_prior')
    else:
        result=backend.solve_smt2(query['smt2'],logic='QF_NRA',model_names=query['model_names'],
            timeout_ms=timeout_ms,memory_mb=memory_mb,hard_wall_seconds=hard_wall_seconds)
    return dict(status='excluded' if result['status']=='unsat' else 'unresolved',
        original_native_exterior_excluded=result['status']=='unsat' and query['geometry_reconstruction'] is None,
        selected_geometry_branch_excluded=result['status']=='unsat',
        candidate_compatibility_checked=False,global_recovery_proved=False,
        backend=result,query={k:v for k,v in query.items() if k!='smt2'})


def build_geometry_split_exterior_queries(observations,**kwargs):
    """Return BOTH branches; a single branch UNSAT is not a global exclusion."""
    if 'geometry_mode' in kwargs:
        raise ValueError('The split builder owns geometry_mode')
    return {mode:build_anchored_exterior_query(observations,geometry_mode=mode,**kwargs)
            for mode in ('nonsingular','singular')}
