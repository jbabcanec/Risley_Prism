"""Targeted checks for deterministic LP proposals and hardware labels."""
from experiments.minimax_bounds import *
from unittest.mock import patch
from risley_lattice.hardware import hardware_verdict,formula_sheet2_at
from risley_lattice.certify_det2 import certify_det2
from risley_lattice.ivx import _up,U


def validate():
    # Analytic bounded-noise example: min |c1|+|c2| s.t. c1+2c2=1 is 1/2.
    J=np.array([[1.],[2.]])
    C,directions,_=minimax_left_inverse(J)
    assert abs(np.sum(abs(C))-.5)<1e-10
    assert np.max(abs(C@J-np.eye(1)))<1e-10
    assert np.max(abs(J@directions[0]))<=1+1e-10
    assert abs(directions[0,0]-.5)<1e-10
    with patch('risley_lattice.hardware.pair_merge_frontier',return_value={}),patch('risley_lattice.hardware.minimax_floors',return_value={}):
        sheet=dict(ok=True,A=np.zeros(18),B=np.ones(18),eta_star=.1)
        good=hardware_verdict(np.zeros(18),np.zeros((200,2)),1e-4,sheet=sheet,tol=1e-3)
        poor=hardware_verdict(np.zeros(18),np.zeros((200,2)),1e-2,sheet=sheet,tol=1e-3)
        assert good['verdict']=='SOLVED'
        assert poor['verdict']=='INCREASE_T' and len(poor['accuracy_unproven'])==18
        assert poor['T_prescribe'] is None
    for bad in [-1.,float('nan'),float('inf'),[1.,2.]]:
        for fun in [hardware_verdict,formula_sheet2_at,certify_det2]:
            try:fun(np.zeros(18),np.zeros((200,2)),bad)
            except ValueError:pass
            else:raise AssertionError(f'{fun.__name__} accepted invalid noise {bad}')
    # Reclassify the existing sheets, not fresh simulation or new eta* runs.
    old=[json.loads(l) for l in (ROOT/'experiments/results/hardware_map2.jsonl').read_text().splitlines()]
    audit=[]
    for eps in [1e-11,1e-9,1e-7,1e-5,1e-4,1e-3]:
        counts={'SOLVED':0,'IMPOSSIBLE':0,'INCREASE_T':0};changed=[]
        for row in old:
            if not row.get('sheet'):continue
            verdict=row['verdicts'][f'{eps:.0e}']
            bound=_up((np.array(row['A'])+eps*np.array(row['B']))*(1+8*U))
            if verdict=='SOLVED' and np.max(bound)>1e-3:
                verdict='INCREASE_T';changed.append(row['case'])
            counts[verdict]+=1
        audit.append(dict(eps=eps,counts=counts,reclassified_cases=changed))
    out=dict(analytic_lp_check=True,hardware_accuracy_check=True,
             stored_sheet_reclassification=audit,scaled_tolerance=1e-3)
    (ROOT/'experiments/results/hardware_accuracy_audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out),flush=True)


if __name__=='__main__':validate()
