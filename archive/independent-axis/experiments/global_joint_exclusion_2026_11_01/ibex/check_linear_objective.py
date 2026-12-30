"""Exact deterministic controls for bounded linear objective certificates."""
from fractions import Fraction as F
from pathlib import Path
from copy import deepcopy
import hashlib
import json
import time
import linear_objective as objective
from linear_dual import canonical


def main():
    started = time.perf_counter()
    rows = [dict(coefficients=[(0, F(-1))], rhs=F(-2)),
            dict(coefficients=[(0, F(1))], rhs=F(3))]
    bounds = [(F(0), F(5))]
    c = [(0, F(1))]
    proofs = {}
    proofs['exact_stationary_lower'] = objective.certificate(rows, bounds, c, [1, 0])
    assert proofs['exact_stationary_lower']['exact_lower_bound'] == 2
    proofs['nonstationary_positive_residual'] = objective.certificate(rows, bounds, c, [F(1, 2), 0])
    assert proofs['nonstationary_positive_residual']['exact_lower_bound'] == 1
    assert proofs['nonstationary_positive_residual']['combined_coefficients'] == [(0, F(1, 2))]
    proofs['nonstationary_negative_residual'] = objective.certificate(rows, bounds, c, [F(3, 2), 0])
    assert proofs['nonstationary_negative_residual']['exact_lower_bound'] == F(1, 2)
    assert proofs['nonstationary_negative_residual']['combined_coefficients'] == [(0, F(-1, 2))]
    proofs['zero_multiplier'] = objective.certificate(rows, bounds, c, [0, 0])
    assert proofs['zero_multiplier']['exact_lower_bound'] == 0
    # Full feasible segment has endpoints2 and3; the displayed bounds hold
    # exactly at both vertices, without any sampled or numerical evidence.
    for proof in proofs.values():
        assert objective.verify(rows, bounds, c, proof)
        assert objective.verify(rows, bounds, c, json.loads(json.dumps(canonical(proof))))
        assert all(proof['exact_lower_bound'] <= x for x in (F(2), F(3)))
    upper = objective.coordinate_certificate(rows, bounds, 0, 'upper', [0, 1])
    lower = objective.coordinate_certificate(rows, bounds, 0, 'lower', [1, 0])
    assert objective.coordinate_bound(rows, bounds, 0, 'upper', upper) == 3
    assert objective.coordinate_bound(rows, bounds, 0, 'lower', lower) == 2
    assert objective.verify_coordinate(rows, bounds, 0, 'upper', json.loads(json.dumps(canonical(upper))))
    assert not objective.verify_coordinate(rows, bounds, 0, 'lower', upper)
    # Coupled2D feasible triangle: x,y>=0, x+y>=2, x+y<=4.
    coupled = [dict(coefficients=[(0, F(-1)), (1, F(-1))], rhs=F(-2)),
               dict(coefficients=[(0, F(1)), (1, F(1))], rhs=F(4))]
    box2 = [(F(0), F(4)), (F(0), F(4))]
    c2 = [(0, F(2)), (1, F(1))]
    cp = objective.certificate(coupled, box2, c2, [1, 0])
    assert cp['exact_lower_bound'] == 2
    assert objective.verify(coupled, box2, c2, cp)
    assert all(cp['exact_lower_bound'] <= 2*x+y for x,y in ((0,2),(0,4),(4,0),(2,0)))
    # Duplicate coefficients and objectives are accumulated, not overwritten.
    repeated = [dict(coefficients=[(0, F(-1,2)), (0, F(-1,2))], rhs=F(-2))]
    dp = objective.certificate(repeated, bounds, [(0,F(2)),(0,F(-1))], [1])
    assert dp['exact_lower_bound'] == 2 and objective.verify(repeated,bounds,c,dp)
    empty = objective.certificate([], bounds, [], [])
    assert empty['exact_lower_bound'] == 0 and objective.verify([],bounds,[],empty)
    # Float proposal weights are exact stored-binary values in the proof.
    fp = objective.certificate(rows,bounds,c,[0.1,0])
    assert fp['exact_lower_bound'] == 2*F(0.1)
    rounding = []
    for value in (F(1,3),F(-1,3),F(1,10),F(-1,10),F(1,2**1075),F(-1,2**1075)):
        lo = objective.outer_float(value,'lower'); hi = objective.outer_float(value,'upper')
        assert F(lo) <= value <= F(hi)
        rounding.append(dict(value=value,lower_hex=lo.hex(),upper_hex=hi.hex()))
    rejected = []
    base = proofs['exact_stationary_lower']
    for name in ('tiny_bound','weighted_rhs','box_minimum','objective','weight','duplicate_weight',
                 'negative_weight','source','stationarity','promotion','coefficient','weights_binding'):
        changed = deepcopy(base)
        if name == 'tiny_bound': changed['exact_lower_bound'] += F(1,10**100)
        elif name == 'weighted_rhs': changed['exact_weighted_rhs'] += 1
        elif name == 'box_minimum': changed['exact_box_minimum'] += 1
        elif name == 'objective': changed['objective'] = [(0,F(-1))]
        elif name == 'weight': changed['active_weights'] = [(0,F(1,2))]
        elif name == 'duplicate_weight': changed['active_weights'] += changed['active_weights']
        elif name == 'negative_weight': changed['active_weights'] = [(0,F(-1))]
        elif name == 'source': changed['source_hashes']['fake'] = '0'*64
        elif name == 'stationarity': changed['requires_stationarity'] = True
        elif name == 'promotion': changed['native_contraction_claimed'] = True
        elif name == 'coefficient': changed['combined_coefficients'] = [(0,F(1))]
        else: changed['weights_binding'] = '0'*64
        assert not objective.verify(rows,bounds,c,changed),name
        rejected.append(name)
    assert not objective.verify(rows,[(F(0),F(6))],c,base)
    assert not objective.verify(rows,bounds,[(0,F(-1))],base)
    altered = deepcopy(rows); altered[1]['rhs'] += 1
    assert not objective.verify(altered,bounds,c,base)  # Even the inactive row is bound.
    invalid = [
        ('negative_multiplier',lambda: objective.certificate(rows,bounds,c,[-1,0])),
        ('missing_multiplier',lambda: objective.certificate(rows,bounds,c,[1])),
        ('bad_inactive_row',lambda: objective.certificate([dict(coefficients=[(1,F(1))],rhs=1)],bounds,c,[0])),
        ('reversed_box',lambda: objective.certificate(rows,[(2,1)],c,[1,0])),
        ('empty_box',lambda: objective.certificate([],[],[],[])),
        ('nonfinite_weight',lambda: objective.certificate(rows,bounds,c,[float('inf'),0])),
        ('nonfinite_bound',lambda: objective.certificate(rows,[(0,float('nan'))],c,[1,0])),
        ('boolean_index',lambda: objective.certificate(rows,bounds,[(True,1)],[1,0])),
        ('boolean_coefficient',lambda: objective.certificate(rows,bounds,[(0,True)],[1,0])),
        ('invalid_side',lambda: objective.outer_float(F(1,3),'nearest')),
    ]
    for name,call in invalid:
        try:call()
        except (ValueError,TypeError):pass
        else:raise AssertionError(name)
    report = dict(status='PASS',source_hashes=objective.sources(),
        mathematical_rule='min c*x >= min_box (c+A.T*lambda)*x-lambda*b for any lambda>=0',
        exact_controls=proofs,coupled_control=cp,coordinate_lower=lower,coordinate_upper=upper,
        algebraic_control_groups=9,serialized_replay=True,rounding_controls=rounding,
        tampering_rejected=rejected,changed_caller_box_objective_and_inactive_row_rejected=True,
        invalid_inputs_rejected=[name for name,_ in invalid],
        numerical_optimality_assumed=False,native_contraction_claimed=False,
        global_recovery_proved=False,seconds=time.perf_counter()-started)
    path=Path(__file__).with_suffix('.json')
    path.write_text(json.dumps(canonical(report),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=report['status'],source_sha256=hashlib.sha256(Path(objective.__file__).read_bytes()).hexdigest(),
        output=str(path),algebraic_groups=9,tamper_controls=len(rejected),invalid_controls=len(invalid),seconds=report['seconds'])))


if __name__ == '__main__':main()
