"""Capped parity/structure check; no inversion or population replay."""
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import sys, json, hashlib, time, threading
from pathlib import Path
from fractions import Fraction as F
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'.codex-deps'))
import numpy as np
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph
from risley_lattice.projective_graph import build_projective_graph


def main():
    started=time.monotonic()
    folder=ROOT/'experiments/results/algebraic_2026_09_16'
    saved=json.loads((folder/'graph_check.json').read_text())
    fixtures=[(r['case'],r['theta_native']) for r in saved['comparisons']]
    flat=np.asarray(fixtures[0][1],float).copy();flat[3:6]=0
    fixtures.append(('all_flat',flat.tolist()))
    graph=build_reduced_transfer_graph(10)
    baseline=build_projective_graph(10)
    rational_data=np.full((10,2),F(1,3),dtype=object)
    rational_constraint=graph.observation_constraints(rational_data,F(1,1000000))[0]
    assert rational_constraint.polynomial.terms[()] == -F(1,3)+F(1,1000000)
    results=[]
    for name,theta in fixtures:
        witness=graph.witness_from_theta(theta)
        check=graph.evaluate(witness)
        y=graph.output(witness)
        reference=baseline.output(baseline.witness_from_theta(theta))
        difference=float(np.max(np.abs(y-reference)))
        if check['max_scaled_equality_residual']>1e-12 or difference>1e-9:
            raise AssertionError((name,check,difference))
        if check['failed_closed_guards'] or check['max_numeric_bound_violation']>1e-12:
            raise AssertionError((name,'guard/bound',check))
        results.append(dict(case=name,theta_native=theta,output_difference_from_projective=difference,
                            **check))
        if name=='all_flat':
            if float(np.max(np.ptp(y,axis=0)))>1e-12:
                raise AssertionError('Zero wedges must give constant output')
    sources=['risley_lattice/reduced_transfer_graph.py','risley_lattice/projective_graph.py',
             'risley_lattice/algebraic_graph.py','risley_lattice/model.py',
             'experiments/reduced_transfer_graph_check.py']
    report=dict(passed=True,seconds=time.monotonic()-started,hard_wall_seconds=30,
                samples=10,ideal_dt=[1,20],comparisons=results,
                reduced_statistics=graph.statistics(),baseline_statistics=baseline.statistics(),
                source_hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources},
                scope='Numerical parity and structural controls only; no inverse recovery or existence proof',
                physical_parameters_fixed=0,population_runs=0)
    report['rational_observation_preserved']=True
    report['previous_diagnostics']=['reduced_transfer_graph_check.json: before rational-observation API correction',
                                    'reduced_transfer_graph_check_v2.json: before uniform transfer-gain bound and gain invariant']
    path=folder/'reduced_transfer_graph_check_v3.json'
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,seconds=report['seconds'],fixtures=len(results),
                         reduced=graph.statistics(),baseline_variables=len(baseline.variable_names),
                         max_output_difference=max(r['output_difference_from_projective'] for r in results),
                         output=str(path))))


if __name__=='__main__':
    watchdog=threading.Timer(30,lambda:os._exit(124));watchdog.daemon=True;watchdog.start()
    try: main()
    finally: watchdog.cancel()
