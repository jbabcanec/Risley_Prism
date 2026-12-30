"""Symbolic optical layer composition; no optical evaluation or propagation."""
from copy import deepcopy
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.algebraic_graph import Polynomial as P, Constraint
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph, build_reduced_transfer_graph
from risley_lattice.optical_relaxation_2026_09_27 import (
    compile_optical_relaxation,verify_optical_relaxation,relaxation_for_cell,_fingerprint)


def main():
    checks=[]
    def check(name,value):
        if not value: raise AssertionError(name)
        checks.append(name)
    options=dict(cone_port_limit=None,
        energy_ports=tuple((i,k) for i in range(3) for k in range(3)),
        energy_pairs=tuple((i,k,l) for i in range(3) for k in range(3) for l in range(3) if k!=l),
        output_pairs=((0,0,1),(1,0,1),(0,1,2),(1,1,2)),output_pivots=((0,1),(2,3)))
    forbidden=AssertionError('Optical evaluation is outside this symbolic control')
    with patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbidden), \
         patch.object(P,'evaluate',side_effect=forbidden):
        graph=build_reduced_transfer_graph(3)
        before=_fingerprint(graph)
        result=compile_optical_relaxation(graph,**options)
        check('all layers compile on actual symbolic optical source',result['status']=='ready')
        extended=result['graph']
        check('source fingerprint and object unchanged',before==_fingerprint(graph))
        check('full reconstruction verifier accepts',verify_optical_relaxation(graph,None,result))
        check('complete cone sweep selected',result['stage_counts']['cone_ports']==56)
        check('all18 physical intervals retained',all(extended.rational_bounds[j]==graph.rational_bounds[j] for j in range(18)))
        check('original names remain original prefix',extended.variable_names[:len(graph.variable_names)]==graph.variable_names)
        check('all physical names and exact native priors retained',extended.physical_names==graph.physical_names and extended.priors==graph.priors)
        row=lambda c:(c.label,c.relation,c.polynomial.terms)
        check('original equalities unchanged',all(row(a)==row(b) for a,b in zip(graph.equalities,extended.equalities)))
        check('original guards unchanged',all(row(a)==row(b) for a,b in zip(graph.inequalities,extended.inequalities)))
        check('all rows remain degree2',max(c.polynomial.degree for c in extended.equalities+extended.inequalities)<=2)
        check('all labels unique',len({c.label for c in extended.equalities+extended.inequalities})==len(extended.equalities+extended.inequalities))
        check('zero wedges retained',all(extended.rational_bounds[j][0]<0<extended.rational_bounds[j][1] for j in (3,4,5)))
        check('all speed magnitudes/collisions retained',all(extended.rational_bounds[j]==graph.rational_bounds[j] for j in (0,1,2)))
        check('geometry and energy auxiliaries both added',len(extended.variable_names)-len(graph.variable_names)==27)
        check('source output ports retained',extended.output_indices==graph.output_indices)
        check('native angular descriptor not applied',not result['native18_25_descriptor_applied'])
        check('all optical state/record/contractor counts zero',all(result[k]==0 for k in
              ('optical_record_evaluations','physical_state_evaluations','optical_forward_calls','optical_contractor_visits')))
        # A nested symbolic source cell constrains free variables, not an optical
        # assignment. Its envelopes cannot be attached to its original hull.
        narrow=dict(graph.rational_bounds);narrow[9]=(F(7,5),F(8,5))
        local=compile_optical_relaxation(graph,narrow,**options)
        check('local source compiles',local['status']=='ready')
        child=dict(narrow);child[9]=(F(29,20),F(31,20))
        check('child attachment keeps cuts',relaxation_for_cell(graph,child,local)['status']=='ready')
        check('parent hull refuses child-local envelopes',relaxation_for_cell(graph,None,local)['status']=='unresolved')
        check('changed source cell invalidates claimed compilation',not verify_optical_relaxation(graph,None,local))
        # Extra source constraints are obligations even though no propagation
        # or feasibility decision is attempted here.
        with_extra=deepcopy(graph)
        with_extra.inequalities.append(Constraint('external_free_hardware_relation',P.variable(9)-F(7,5),'ge'))
        extra=compile_optical_relaxation(with_extra,cone_port_limit=0)
        check('external supplied source obligation retained',extra['status']=='ready' and
              any(c.label=='external_free_hardware_relation' for c in extra['graph'].inequalities))
        for key,change in [('max_energy_ports',1),('max_energy_pairs',1),('max_output_pairs',1),('max_output_pivots',1),('max_syzygies',1)]:
            capped=compile_optical_relaxation(graph,**dict(options,**{key:change}))
            check('cap returns unresolved without replacement:'+key,capped['status']=='unresolved' and capped['graph'] is None)
        check('zero cone budget omits only cuts',compile_optical_relaxation(graph,cone_port_limit=0)['status']=='ready')
        for name,mutate in (
            ('final inequality',lambda g:g.inequalities.__setitem__(-1,Constraint(g.inequalities[-1].label,P.constant(-1),'ge'))),
            ('derived auxiliary bound',lambda g:g.rational_bounds.__setitem__(len(g.variable_names)-1,(F(0),F(0)))),
            ('original prior',lambda g:g.priors.pop()),
            ('output map',lambda g:g.output_indices[0].reverse())):
            bad=deepcopy(result);mutate(bad['graph'])
            check('corrupt compiled '+name+' rejected',not verify_optical_relaxation(graph,None,bad))
        for name,mutate in (
            ('root equation',lambda g:g.equalities.__setitem__(20,Constraint(g.equalities[20].label,P.constant(0),'eq'))),
            ('guard',lambda g:g.inequalities.pop()),
            ('output map',lambda g:g.output_indices[-1].reverse())):
            bad=deepcopy(graph);mutate(bad)
            check('corrupt source '+name+' unresolved',compile_optical_relaxation(bad,cone_port_limit=0)['status']=='unresolved')
        bad=deepcopy(result);bad['stage_counts']={'invented':-999}
        check('reported metadata not proof authority',verify_optical_relaxation(graph,None,bad))
        # Full200-row symbolic compilation with bounded selected cuts. No
        # physical values are ever instantiated in these17k coordinates.
        large=build_reduced_transfer_graph(200)
        large_options=dict(cone_port_limit=32,
            energy_ports=tuple((i,k) for i in range(3) for k in (0,99,199)),
            energy_pairs=tuple((i,k,l) for i in range(3) for k,l in ((0,99),(99,199),(199,0))),
            output_pairs=((0,0,99),(1,0,99),(0,99,199),(1,99,199)),output_pivots=((0,1),(2,3)))
        compiled=compile_optical_relaxation(large,**large_options)
        check('full200 source compiles',compiled['status']=='ready')
        check('all200 source coordinates plus27 auxiliaries retained',len(compiled['graph'].variable_names)==17270)
        check('full200 margins and bounded cone selection',compiled['stage_counts']['margin_inequalities']==4800 and
              compiled['stage_counts']['cone_ports']==32 and compiled['stage_counts']['all_cone_ports']==3602)
        check('full200 preserves all physical intervals',all(compiled['graph'].rational_bounds[j]==large.rational_bounds[j] for j in range(18)))
    sources=['risley_lattice/optical_relaxation_2026_09_27.py',
        'experiments/optical_relaxation_control_2026_09_27.py',
        'risley_lattice/optical_margin_sharpening_2026_09_27.py',
        'risley_lattice/optical_cone_envelopes_2026_09_27.py',
        'risley_lattice/optical_shared_cut_2026_09_27.py',
        'risley_lattice/optical_shared_energy_graph_2026_09_27.py',
        'risley_lattice/output_geometry_bridge_2026_09_27.py',
        'risley_lattice/reduced_transfer_graph.py','risley_lattice/algebraic_graph.py',
        'paper/OPTICAL_RELAXATION_COMPOSITION_2026_09_27.md']
    report=dict(status='PASS',checks=len(checks),check_names=checks,
        small_counts=result['stage_counts'],full200_counts=compiled['stage_counts'],
        full200_variables=len(compiled['graph'].variable_names),
        full200_equalities=len(compiled['graph'].equalities),full200_inequalities=len(compiled['graph'].inequalities),
        optical_record_evaluations=0,physical_state_evaluations=0,optical_forward_calls=0,
        optical_contractor_visits=0,full18_inverse_proved=False,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources})
    path=ROOT/'experiments/results/universal_attack_2026_09_27/optical_relaxation_control.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),full200=compiled['stage_counts'],report=str(path))))


if __name__=='__main__':main()
