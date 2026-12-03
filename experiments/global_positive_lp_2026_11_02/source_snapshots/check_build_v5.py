"""Exact conversion, coverage and full-record construction controls; no solves."""
import argparse
from dataclasses import FrozenInstanceError
from decimal import Decimal
from fractions import Fraction as F
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch
from types import SimpleNamespace

for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from risley_lattice import global_positive_lp as build
from risley_lattice.validated_arithmetic import DyadicContext
from risley_lattice.recoverability_prior_cuts import RECORD


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Refusing to overwrite controls')
    checks = {}
    def check(name,value):
        if not value: raise AssertionError(name)
        checks[name] = True
    def reject(name,call):
        try: call()
        except (TypeError,ValueError,FrozenInstanceError): checks[name] = True
        else: raise AssertionError('Accepted '+name)

    started = time.monotonic()
    high = DyadicContext(256)
    for index in range(18):
        prior = build.transformed_prior()[index]
        lo,hi = build.transformed_outer_interval(index,prior.native_lower,prior.native_upper)
        roundtrip = build.native_outer_interval(index,lo,hi)
        check('whole original prior roundtrip '+str(index),roundtrip == (prior.native_lower,prior.native_upper))
        if build._turn_scale(index) is None:
            continue
        for value in (F(-1,10),F(0),F(1,10)):
            a,b = build.native_outer_interval(index,value,value)
            scale = build._turn_scale(index)
            sl,cl = high.sincos_turns(a*scale); su,cu = high.sincos_turns(b*scale)
            lower,upper = sl/cl,su/cu
            check('inverse endpoint independent trig '+str((index,value)),
                  lower.upper <= value <= upper.lower if value else a==b==0)
            check('inverse endpoint narrow '+str((index,value)),b-a < F(1,10**25))
    check('exact identity nonbinary conversion',build.native_outer_interval(9,Decimal('1.4'),F(3,2)) == (F(7,5),F(3,2)))
    check('empty original prior intersection',build.native_outer_interval(12,201,202) is None)
    reject('wrong coordinate index',lambda:build.native_outer_interval(True,0,1))
    reject('reversed transformed bounds',lambda:build.native_outer_interval(0,1,0))
    reject('native endpoint outside prior',lambda:build.transformed_outer_interval(0,-4,3))
    reject('unsupported precision',lambda:build.native_outer_interval(0,0,0,precision_bits=63))
    raw = [[F(1,3),0] for _ in range(200)];raw[0] = [2**53+1,0.0]
    exact,_ = build._record(raw,Decimal('0.1'))
    check('mixed int float survives exact input conversion',exact[0][0] == 2**53+1 and exact[1][0] == F(1,3))
    reject('boolean observation',lambda:build._record([[True,0]]*200,0))
    reject('nonfinite observation',lambda:build._record([[float('inf'),0]]*200,0))
    reject('negative allowance',lambda:build._record([[0,0]]*200,-1))
    reject('missing observations',lambda:build._record([[0,0]]*199,0))
    reject('imported plan rejected',lambda:build.PreparedGlobalLP({}))

    record = json.loads(RECORD.read_text())
    with patch('subprocess.Popen',side_effect=AssertionError('Unexpected backend launch')), \
         patch('scipy.optimize.linprog',side_effect=AssertionError('Unexpected LP optimization')), \
         patch('risley_lattice.highs_proposals.PersistentLP.__init__',side_effect=AssertionError('Unexpected optimizer')), \
         patch('risley_lattice.reduced_transfer_graph.ReducedTransferGraph.witness_from_theta',side_effect=AssertionError('Unexpected candidate evaluation')):
        plan = build.prepare_global_positive_lp(record['positions'],eta=record['eta'])
        evidence = plan.inspection
        check('six complete joint components',plan.component_count==6)
        check('all retained labels represented',sum(c['retained_labels'] for c in evidence['components'])==432554)
        check('all dependency evidence retained',evidence['cover_evidence']['dependencies_checked']==433)
        check('authenticated global phase wedge beam hull included',
              evidence['native_cover_envelope']['status']=='CERTIFIED_GLOBAL_ERROR_BOUND'
              and evidence['native_cover_envelope']['bound']['all_compatible_systems_enclosed'])
        check('observations only and no fixed parameters',evidence['candidate_or_truth_read'] is False and evidence['original_unknown_coordinates']==18)
        check('fresh source binding',evidence['source_hashes']==build._sources())
        check('original binary64 glass endpoints',F(*evidence['original_native_lower_exact'][9])==F.from_float(1.3))
        for label,mutate in (
            ('wrong input binding',lambda p:p['input_binding'].update(eta_exact=[0,1])),
            ('missing component union',lambda p:p.update(joint_assignments=[])),
            ('duplicate component union',lambda p:p['joint_assignments'].__setitem__(1,p['joint_assignments'][0])),
            ('missing necessity obligation',lambda p:p.update(constraints_are_necessary_data_consequences=False))):
            altered = json.loads(json.dumps(evidence['cover_evidence']))
            mutate(altered)
            with patch.object(build,'prepare_necessary_speed_cuts',return_value=SimpleNamespace(evidence=altered)):
                reject('corrupt cover '+label,lambda:build.prepare_global_positive_lp(record['positions'],eta=record['eta']))
        for component in evidence['components']:
            bounds = [(F(*lo),F(*hi)) for lo,hi in component['transformed_outer_bounds_exact']]
            check('all18 positive widths component '+str(component['index']),all(lo<hi for lo,hi in bounds))
            check('no hidden geometry glass source restriction '+str(component['index']),
                  all(bounds[j] == (p.native_lower,p.native_upper)
                      for j,p in enumerate(build.transformed_prior()) if j in (9,10,11,12,13,16,17)))
            check('only certified nonzero wedges retained '+str(component['index']),
                  all(not lo<=0<=hi for lo,hi in bounds[3:6])
                  and component['zero_wedge_removed_only_by_authenticated_amplitude_bounds'])
        evidence['components'].clear()
        check('inspection cannot mutate authenticated plan',plan.component_count==6)
        reject('plan frozen',lambda:setattr(plan,'_payload_json','{}'))
        reject('component omission by invalid index',lambda:plan.build_component(6))
        with patch.object(build,'_sources',return_value={}):
            reject('changed source rejected before build',lambda:plan.build_component(0))
        graph,lp,audit = plan.build_component(0)
        check('all original physical variables retained',tuple(lp.names[:18])==build.TRANSFORMED_NAMES)
        check('all200 observations all800 band rows',audit['observations_included']==200 and audit['explicit_observation_rows']==800)
        check('prior wide margin constraints included',audit['margin_overlay_constraints']==4800)
        check('temporal constraints use entire speed bands',audit['temporal_overlay']['applied']
              and audit['temporal_overlay']['added_variables']==54
              and audit['temporal_overlay']['added_equalities']==54
              and audit['temporal_overlay']['added_inequalities']==2388)
        check('exact component helper boxes used',audit['component_helper_propagation']['changed_count']>=25)
        check('nonzero component amplitude squares retained',all(
            lp.centers[graph.variable_names.index('a2_'+str(j))]
            -lp.scales[graph.variable_names.index('a2_'+str(j))]>0 for j in range(3)))
        check('all initial rotor U ports exclude zero',all(not
            lp.centers[graph.variable_names.index('U_'+str(j)+'_0')]
            -lp.scales[graph.variable_names.index('U_'+str(j)+'_0')]<=0<=
            lp.centers[graph.variable_names.index('U_'+str(j)+'_0')]
            +lp.scales[graph.variable_names.index('U_'+str(j)+'_0')] for j in range(3)))
        check('shared physical factor identities included',audit['shared_factor_minors']['applied']
              and audit['shared_factor_minors']['added_equalities']>0
              and audit['shared_factor_minors']['certificate']['original_columns_and_constraints_retained'])
        check('all graph equalities retained',len(lp.eq_rows)==len(graph.equalities)
              +audit['shared_factor_minors']['added_equalities'])
        check('exact lp binding replays',audit['lp_sha256']==build.lp_fingerprint(lp))
        lp.eq_rhs.append(F(0))
        reject('orphan right hand side rejected by fingerprint',lambda:build.lp_fingerprint(lp))
        lp.eq_rhs.pop()
        check('no recovery or existence claimed',not audit['physical_feasibility_proved'] and not audit['requested_accuracy_proved'])
        check('normalized native full component conversion',all(build.normalized_native_interval(lp,j,-1,1) is not None for j in range(18)))
        # A coefficient change must be visible even when status/metadata remains.
        column = next(iter(lp.eq_rows[0]));old = lp.eq_rows[0][column]
        lp.eq_rows[0][column] += 1
        check('changed coefficient changes binding',audit['lp_sha256']!=build.lp_fingerprint(lp))
        lp.eq_rows[0][column] = old
    report = dict(status='PASS',checks=checks,check_count=len(checks),component_build=audit,
        component_count=plan.component_count,plan_sha256=build._digest(plan.inspection),
        numerical_optimizer_calls=0,smt_calls=0,candidate_or_truth_read=False,
        elapsed_seconds=time.monotonic()-started,source_hashes=build._sources(),
        test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf8') as stream:
        json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status='PASS',checks=len(checks),component_count=plan.component_count,
                         lp=audit['lp'],seconds=report['elapsed_seconds'])),flush=True)


if __name__ == '__main__':
    main()
