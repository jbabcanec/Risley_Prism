"""Quadratic shared-energy extension of a source-checked optical graph.

Only exact symbolic graph construction and whole-cell interval bounds occur.
This does not evaluate observations, optical states, or the forward model.
Every source obligation and all eighteen unknown physical coordinates remain.
"""
from copy import deepcopy
from fractions import Fraction as F
import hashlib
import json

from .algebraic_graph import Polynomial as P, Constraint
from .reduced_transfer_graph import ReducedTransferGraph
from .optical_shared_cut_2026_09_27 import PHYSICAL, shared_optical_energy_cuts


def _q(value):
    if isinstance(value,bool) or not isinstance(value,(int,F)):
        raise ValueError('Exact integer/Fraction endpoints required')
    return F(value)


def _fingerprint(graph):
    data=dict(names=graph.variable_names,physical=graph.physical_names,
        samples=graph.n_samples,dt=str(graph.dt),outputs=graph.output_indices,
        bounds=[(j,str(a),str(b)) for j,(a,b) in sorted(graph.rational_bounds.items())],
        priors=[(p.variable,p.lower.kind,str(p.lower.value),p.lower.sign,
                 p.upper.kind,str(p.upper.value),p.upper.sign) for p in graph.priors],
        constraints=[(c.label,c.relation,[(m,str(a)) for m,a in sorted(c.polynomial.terms.items())])
                     for c in tuple(graph.equalities)+tuple(graph.inequalities)])
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


def _cell(graph,bounds):
    if (not isinstance(graph,ReducedTransferGraph) or tuple(graph.variable_names[:18])!=PHYSICAL or
        tuple(graph.physical_names)!=PHYSICAL):
        raise ValueError('Full eighteen-coordinate reduced graph required')
    count=len(graph.variable_names)
    if len(set(graph.variable_names))!=count or set(graph.rational_bounds)!=set(range(count)):
        raise ValueError('Unique names and complete original bounds required')
    source=graph.rational_bounds if bounds is None else bounds
    if len(source)!=count:
        raise ValueError('One interval for every original coordinate required')
    cell=tuple(tuple(_q(x) for x in source[j]) for j in range(count))
    if any(len(p)!=2 or not graph.rational_bounds[j][0]<=p[0]<=p[1]<=graph.rational_bounds[j][1]
           for j,p in enumerate(cell)):
        raise ValueError('Cell must be inside original graph bounds')
    return cell


def build_shared_energy_graph(graph,bounds=None,*,ports,pairs=(),
                              max_ports=96,max_pairs=512,max_rational_bits=16384):
    """Add energy variables and necessary quadratic inequalities.

    ``ports`` contains distinct (physical_prism_index,sample_index) pairs.
    ``pairs`` contains distinct (physical_prism_index,k,l) triples and adds
    (n+1)*e_l-(n-1)*e_k>=0. Both energy ports must be selected. Reversing k,l
    supplies the other ordered inequality. No equality of energies is assumed.
    Source bounds must already be valid; returned bounds are local to that cell.
    """
    try:
        if any(type(v) is not int or v<0 for v in (max_ports,max_pairs,max_rational_bits)) or max_rational_bits<1:
            raise ValueError('Nonnegative caps and a positive rational bit cap required')
        cell=_cell(graph,bounds)
        ports=tuple(tuple(p) for p in ports);pairs=tuple(tuple(p) for p in pairs)
        if (not ports or len(set(ports))!=len(ports) or any(len(p)!=2 or
            any(type(v) is not int for v in p) or not 0<=p[0]<3 or not 0<=p[1]<graph.n_samples for p in ports)):
            raise ValueError('Distinct valid prism/sample energy ports required')
        if (len(set(pairs))!=len(pairs) or any(len(p)!=3 or any(type(v) is not int for v in p) or
            p[1]==p[2] or (p[0],p[1]) not in ports or (p[0],p[2]) not in ports for p in pairs)):
            raise ValueError('Distinct valid ordered energy pairs required')
        before=_fingerprint(graph)
        base=dict(source_fingerprint=before,source_cell=cell,ports=ports,pairs=pairs,
            retained_physical_coordinates=18,physical_existence_claimed=False,
            optical_record_evaluations=0,optical_states_evaluated=0,optical_forward_calls=0,
            actual_optical_graph_contracted=False,zero_wedge_branch_retained=True,
            critical_transmission_closure_retained=True,sample_energy_equality_assumed=False)
        if len(ports)>max_ports or len(pairs)>max_pairs:
            return dict(base,status='unresolved',reason='construction_cap',graph=None)
        source_constraints=tuple(graph.equalities)+tuple(graph.inequalities)
        if len({c.label for c in source_constraints})!=len(source_constraints):
            raise ValueError('Unique source constraint labels required')
        source_proofs={}
        hypotheses={}
        for prism in sorted({p[0] for p in ports}):
            samples=tuple(k for i,k in ports if i==prism)
            certificate=shared_optical_energy_cuts(graph,cell,prism_index=prism,sample_indices=samples)
            if certificate['status']!='ready':
                return dict(base,status='unresolved',reason='source_hypotheses: '+certificate['reason'],graph=None)
            source_proofs[prism]=certificate
            for k,directions,interval in zip(samples,certificate['paired_axis_ports'],certificate['energy_intervals']):
                hypotheses[prism,k]=(directions,interval)
        extended=deepcopy(graph)
        extended.rational_bounds={j:p for j,p in enumerate(cell)}
        index={name:j for j,name in enumerate(graph.variable_names)}
        energy_ports={};definitions=[];envelopes=[];cross_proofs=[]
        for prism,k in ports:
            name=f'seg_{prism}_{k}_energy'
            if name in index:
                raise ValueError('Shared-energy namespace collision')
            directions,interval=hypotheses[prism,k]
            if any(max(x.numerator.bit_length(),x.denominator.bit_length())>max_rational_bits for x in interval):
                return dict(base,status='unresolved',reason='rational_bit_limit',graph=None)
            differences=tuple(P.variable(p['outgoing'])-P.variable(p['incoming']) for p in directions)
            squared=differences[0]*differences[0]+differences[1]*differences[1]
            energy=extended._assign_bounded(name,squared,interval)
            energy_index=extended._index(energy)
            n=P.variable(9+prism);aa=P.variable(index[f'a2_{prism}']);kap=P.variable(index[f'kappa_{prism}'])
            lower=energy*(1+aa)-aa*(kap-2*n+2)
            upper=aa*kap-energy*(1+aa)
            lower_label=name+':lower_envelope';upper_label=name+':upper_envelope'
            extended.inequalities.extend((Constraint(lower_label,lower,'ge'),Constraint(upper_label,upper,'ge')))
            definitions.append(dict(index=energy_index,label=name+':value',polynomial=squared,interval=interval))
            envelopes.append(dict(prism=prism,sample=k,lower=lower_label,upper=upper_label,
                                  source_fingerprint=source_proofs[prism]['source_fingerprint']))
            energy_ports[prism,k]=dict(energy=energy,index=energy_index,lower=lower,upper=upper,
                                      lower_label=lower_label,upper_label=upper_label)
        for prism,k,l in pairs:
            n=P.variable(9+prism);aa=P.variable(index[f'a2_{prism}']);kap=P.variable(index[f'kappa_{prism}'])
            high,low=energy_ports[prism,k],energy_ports[prism,l]
            cut=(n+1)*low['energy']-(n-1)*high['energy']
            material_identity=kap-n*n+1
            residual=(1+aa)*cut-(n+1)*low['lower']-(n-1)*high['upper']-2*aa*material_identity
            if residual.terms:
                raise AssertionError('Failed division-free cross-sample polynomial identity')
            label=f'seg_{prism}_{k}_{l}:cross_sample'
            extended.inequalities.append(Constraint(label,cut,'ge'))
            cross_proofs.append(dict(label=label,lower=low['lower_label'],upper=high['upper_label'],
                                     kappa_identity=f'kappa_{prism}:value',prism=prism,k=k,l=l))
        added=extended.equalities[len(graph.equalities):]+extended.inequalities[len(graph.inequalities):]
        if any(c.polynomial.degree>2 for c in added):
            raise AssertionError('Shared-energy extension must remain quadratic')
        if _fingerprint(graph)!=before:
            return dict(base,status='unresolved',reason='source_graph_changed',graph=None)
        return dict(base,status='ready',reason='necessary_shared_energy_extension',graph=extended,
            extended_fingerprint=_fingerprint(extended),source_proofs=source_proofs,
            definitions=tuple(definitions),envelopes=tuple(envelopes),cross_proofs=tuple(cross_proofs),
            energy_ports=energy_ports,all_source_constraints_retained=True,
            added_variables=len(ports),added_equalities=len(ports),
            added_inequalities=2*len(ports)+len(pairs),all_added_relations_quadratic=True)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError) as error:
        return dict(status='unresolved',reason=str(error),graph=None,
            optical_record_evaluations=0,optical_states_evaluated=0,optical_forward_calls=0,
            actual_optical_graph_contracted=False,physical_existence_claimed=False)


def verify_shared_energy_graph(graph,bounds,certificate):
    """Rebuild actual source-bound rows and intervals; ignore proof metadata."""
    try:
        if certificate['status']!='ready' or _fingerprint(graph)!=certificate['source_fingerprint']:
            return False
        cell=_cell(graph,bounds)
        if cell!=certificate['source_cell']:
            return False
        rebuilt=build_shared_energy_graph(graph,cell,ports=certificate['ports'],pairs=certificate['pairs'],
            max_ports=len(certificate['ports']),max_pairs=len(certificate['pairs']))
        return (rebuilt['status']=='ready' and certificate['extended_fingerprint']==rebuilt['extended_fingerprint'] and
                _fingerprint(certificate['graph'])==rebuilt['extended_fingerprint'])
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):
        return False


def energy_graph_for_cell(graph,bounds,certificate):
    """Attach only on the complete original source cell or a contained child."""
    try:
        source=certificate['source_cell']
        if not verify_shared_energy_graph(graph,source,certificate):
            return dict(status='unresolved',reason='invalid_extension',graph=None)
        target=_cell(graph,bounds)
        if any(not a<=lo<=hi<=b for (lo,hi),(a,b) in zip(target,source)):
            return dict(status='unresolved',reason='outside_source_cell',graph=None)
        extended=deepcopy(certificate['graph'])
        extended.rational_bounds.update({j:p for j,p in enumerate(target)})
        return dict(status='ready',graph=extended,
            bounds=tuple(extended.rational_bounds[j] for j in range(len(extended.variable_names))),
            all_source_constraints_retained=True,physical_existence_claimed=False,
            optical_record_evaluations=0,optical_states_evaluated=0,optical_forward_calls=0)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):
        return dict(status='unresolved',reason='invalid_cell_or_extension',graph=None)
