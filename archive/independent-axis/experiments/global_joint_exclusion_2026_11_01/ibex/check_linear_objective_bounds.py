"""Exact support controls, including deliberately nonstationary duals."""
from fractions import Fraction as F
from copy import deepcopy
from pathlib import Path
import json,hashlib
import linear_objective_bounds as b


def main():
    rows=[dict(coefficients=[(0,F(1)),(1,F(1))],rhs=F(1)),
          dict(coefficients=[(0,F(-1)),(1,F(2))],rhs=F(2))]
    bounds=((-2,2),(-2,2));checked=0
    for objective in (((0,F(1)),),((1,F(-1)),),((0,F(2,3)),(1,F(-4,7)))):
        for weights in ((F(0),F(0)),(F(1,3),F(7,5)),(F(0),F(2))):
            proof=b.certificate(rows,bounds,objective,weights);assert b.verify(rows,bounds,proof)
            for i in range(-12,13):
                for j in range(-12,13):
                    point=(F(i,6),F(j,6))
                    if all(sum(c*point[k] for k,c in row['coefficients'])<=row['rhs'] for row in rows):
                        assert proof['lower']<=sum(c*point[k] for k,c in objective);checked+=1
            bad=deepcopy(proof);bad['lower']+=1;assert not b.verify(rows,bounds,bad)
    try:b.certificate(rows,bounds,((0,F(1)),),(-1,0))
    except ValueError:pass
    else:raise AssertionError('Negative dual weight accepted')
    out=Path(__file__).with_suffix('.json');assert not out.exists()
    result=dict(status='PASS',exact_feasible_objective_checks=checked,nonstationary_dual_supported=True,
        changed_support_and_negative_weight_rejected=True,source_sha256=hashlib.sha256(Path(b.__file__).read_bytes()).hexdigest(),
        controls_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),global_recovery_proved=False)
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
