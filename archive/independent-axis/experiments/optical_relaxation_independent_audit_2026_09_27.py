"""Independent symbolic composition audit; all evaluators/contractors forbidden."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.algebraic_graph import Polynomial as P,Constraint
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph
from risley_lattice.polynomial_contractors import PolynomialContractorNetwork
from risley_lattice.verified_lp_contractor_2026_09_27 import VerifiedLPContractor
from risley_lattice.optical_margin_sharpening_2026_09_27 import build_outer_margin_overlay
from risley_lattice.optical_cone_envelopes_2026_09_27 import build_envelopes
from risley_lattice.optical_shared_energy_graph_2026_09_27 import build_shared_energy_graph
from risley_lattice.output_geometry_bridge_2026_09_27 import build_output_geometry_bridge,_fingerprint
import risley_lattice.optical_relaxation_2026_09_27 as composition


def main():
    checks=[]
    def check(name,condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)
    options=dict(cone_port_limit=8,sqrt_bits=48,
                 energy_ports=((0,0),(0,1),(1,0),(1,1),(2,0),(2,1)),
                 energy_pairs=((0,0,1),(0,1,0),(1,0,1),(1,1,0),(2,0,1),(2,1,0)),
                 output_pairs=((0,0,1),(1,0,1)),output_pivots=((0,1),))
    forbidden=AssertionError('An evaluator or contractor was called in a symbolic audit')
    with patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'output',side_effect=forbidden), \
         patch.object(P,'evaluate',side_effect=forbidden), \
         patch.object(PolynomialContractorNetwork,'contract',side_effect=forbidden), \
         patch.object(VerifiedLPContractor,'contract',side_effect=forbidden):
        graph=build_reduced_transfer_graph(2)
        # An extra original obligation must survive every individual layer.
        graph.inequalities.append(Constraint('audit:extra_shared_obligation',P.variable(9)-F(7,5),'ge'))
        fingerprint=_fingerprint(graph)
        bounds=dict(graph.rational_bounds)
        bounds[9]=(F(7,5),F(8,5));bounds[16]=(F(0),F(1))
        incoming=graph.variable_names.index('beam_X_0')
        bounds[incoming]=(-F(1,4),F(1,4))
        compiled=composition.compile_optical_relaxation(graph,bounds,**options)
        check('all layers compile on a whole symbolic cell',compiled['status']=='ready')
        check('source object unchanged',_fingerprint(graph)==fingerprint)
        check('fresh whole-source replay accepts',composition.verify_optical_relaxation(graph,bounds,compiled))
        # Independently compose stages and compare full exact outputs.
        margin=build_outer_margin_overlay(graph,bounds)
        stage=deepcopy(graph);stage.rational_bounds=dict(margin['bounds']);stage.inequalities.extend(margin['extra_constraints'])
        cone=build_envelopes(stage,port_limit=8,sqrt_bits=48)
        stage.inequalities.extend(cone['constraints'])
        energy=build_shared_energy_graph(stage,ports=options['energy_ports'],pairs=options['energy_pairs'])
        geometry=build_output_geometry_bridge(energy['graph'],pairs=options['output_pairs'],pivots=options['output_pivots'])
        check('manual four-layer composition matches compiler exactly',_fingerprint(geometry['graph'])==compiled['extended_fingerprint'])
        check('local corner planes built on retained rectangles',bool(cone['local_certificates']) and all(
            compiled['graph'].rational_bounds[j]==pair for cert in cone['local_certificates']
            for j,pair in zip(cert['source_coordinate_indices'],cert['source_rectangle'])))
        extended=compiled['graph']
        row=lambda c:(c.label,c.relation,c.polynomial.terms)
        check('every original equality preserved in order',list(map(row,extended.equalities[:len(graph.equalities)]))==list(map(row,graph.equalities)))
        check('every original guard and extra obligation preserved in order',list(map(row,extended.inequalities[:len(graph.inequalities)]))==list(map(row,graph.inequalities)))
        check('original priors and output map copied exactly',extended.priors==graph.priors and extended.output_indices==graph.output_indices)
        check('all18 physical coordinates retain supplied whole-cell ranges',all(extended.rational_bounds[j]==bounds[j] for j in range(18)))
        check('all original graph coordinates retain their indices',extended.variable_names[:len(graph.variable_names)]==graph.variable_names)
        check('combined relations remain quadratic and uniquely named',max(c.polynomial.degree for c in extended.equalities+extended.inequalities)<=2 and
              len({c.label for c in extended.equalities+extended.inequalities})==len(extended.equalities+extended.inequalities))
        check('unselected cone ports omitted without dropping source constraints',compiled['stage_counts']['cone_ports']==8 and compiled['stage_counts']['all_cone_ports']==38)
        child=dict(bounds);child[9]=(F(29,20),F(31,20));child[incoming]=(-F(1,8),F(1,8))
        attached=composition.relaxation_for_cell(graph,child,compiled)
        check('contained target accepts all layers',attached['status']=='ready')
        check('attached graph never broadens any compiled bound',all(
            a<=lo<=hi<=b for j,(lo,hi) in attached['graph'].rational_bounds.items()
            for a,b in (extended.rational_bounds[j],)))
        for coordinate in (9,16,incoming):
            broad=dict(bounds);broad[coordinate]=graph.rational_bounds[coordinate]
            check('broader target rejects local cuts coordinate'+str(coordinate),
                  composition.relaxation_for_cell(graph,broad,compiled)['status']=='unresolved')
        narrowed_out=dict(bounds);terminal=graph.variable_names.index('prism_0_1_2_t')
        narrowed_out[terminal]=(graph.rational_bounds[terminal][0],F(1,1000))
        check('attachment proves exclusion only from incompatible derived bound',
              composition.relaxation_for_cell(graph,narrowed_out,compiled)['status']=='excluded')
        for cap in ({'max_energy_ports':1},{'max_energy_pairs':1},{'max_output_pairs':1},
                    {'max_output_pivots':0},{'max_syzygies':0,'output_pairs':((0,0,1),(1,0,1),(0,1,0))}):
            answer=composition.compile_optical_relaxation(graph,bounds,**dict(options,**cap))
            check('exhausted construction cap returns no replacement:'+str(cap),answer['status']=='unresolved' and answer['graph'] is None)
        check('zero cone budget still preserves full source',composition.compile_optical_relaxation(graph,bounds,cone_port_limit=0)['status']=='ready')
        check('negative cone budget unresolved',composition.compile_optical_relaxation(graph,bounds,cone_port_limit=-1)['status']=='unresolved')
        for settings in ({'energy_pairs':((0,0,1),)},{'output_pivots':((0,1),)}):
            check('orphaned requested coupling unresolved:'+str(settings),composition.compile_optical_relaxation(graph,bounds,cone_port_limit=0,**settings)['status']=='unresolved')
        # Forgers update the claimed hash too: replay must still reject them.
        for name,mutate in (
            ('corner cut',lambda g:g.inequalities.__setitem__(next(j for j,c in enumerate(g.inequalities) if ':corner_lower:' in c.label),Constraint('forged_corner',P.constant(-1),'ge'))),
            ('missing source guard',lambda g:g.inequalities.__delitem__(0)),
            ('broadened local material bound',lambda g:g.rational_bounds.__setitem__(9,graph.rational_bounds[9])),
            ('new auxiliary bound',lambda g:g.rational_bounds.__setitem__(len(g.variable_names)-1,(F(0),F(0)))),
            ('native prior',lambda g:g.priors.pop()),
            ('output metadata',lambda g:g.output_indices[0].reverse())):
            bad=deepcopy(compiled);mutate(bad['graph']);bad['extended_fingerprint']=_fingerprint(bad['graph'])
            check('fresh replay rejects self-hashed forgery:'+name,not composition.verify_optical_relaxation(graph,bounds,bad))
        metadata=deepcopy(compiled);metadata['stage_counts']={'fake':-1};metadata['physical_existence_claimed']=True
        check('proof claims and counts are not accepted as authority',composition.verify_optical_relaxation(graph,bounds,metadata))
        bad_source=deepcopy(graph);bad_source.output_indices[0].reverse()
        check('source output metadata mutation rejected',composition.compile_optical_relaxation(bad_source,cone_port_limit=0)['status']=='unresolved')
        bad_source=deepcopy(graph)
        bad_source.inequalities.append(Constraint('prism_0_0_0:prior_forward_support',P.constant(0),'ge'))
        check('derived namespace collision returns unresolved',composition.compile_optical_relaxation(bad_source,cone_port_limit=0)['status']=='unresolved')
        moving=deepcopy(graph)
        def mutate_source_during_energy(*args,**kwargs):
            moving.equalities.append(Constraint('audit:mid_compilation_change',P.constant(0),'eq'))
            return build_shared_energy_graph(*args,**kwargs)
        with patch.object(composition,'build_shared_energy_graph',side_effect=mutate_source_during_energy):
            changed=composition.compile_optical_relaxation(moving,cone_port_limit=0,energy_ports=((0,0),))
        check('mid-compilation source mutation discards result',changed['status']=='unresolved' and changed['graph'] is None)
        check('no existence or recovery verdict emitted',not compiled['physical_existence_claimed'] and not compiled['full18_recovery_claimed'])
    sources=['risley_lattice/optical_relaxation_2026_09_27.py',
             'paper/OPTICAL_RELAXATION_COMPOSITION_2026_09_27.md',
             'risley_lattice/optical_margin_sharpening_2026_09_27.py',
             'risley_lattice/optical_cone_envelopes_2026_09_27.py',
             'risley_lattice/optical_shared_energy_graph_2026_09_27.py',
             'risley_lattice/output_geometry_bridge_2026_09_27.py',
             'experiments/optical_relaxation_independent_audit_2026_09_27.py']
    note='paper/OPTICAL_RELAXATION_COMPOSITION_INDEPENDENT_AUDIT_2026_09_27.md'
    if (ROOT/note).exists():sources.append(note)
    report=dict(status='PASS',check_count=len(checks),checks=checks,source_fingerprint=fingerprint,
        extended_fingerprint=compiled['extended_fingerprint'],optical_records_instantiated=0,
        optical_states_evaluated=0,optical_forward_calls=0,optical_contractor_visits=0,
        evaluator_and_contractor_entrypoints_forbidden=True,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources})
    path=ROOT/'experiments/results/constructive_turbo_2026_09_27/optical_relaxation_independent_audit.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'independent symbolic composition/source/scope checks')


if __name__=='__main__':
    main()
