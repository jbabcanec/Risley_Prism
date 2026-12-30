"""Per-port qualification for the same scalar optical comparison domain.

Both independent axes obey the identical scalar three-prism transfer map;
they differ only in the beam/source coordinates and projected face sines.
Those coordinates have identical original bounds. Consequently a uniform
derivative inequality over the displayed ray/index domain is axis-free.

This module independently proves E2>1/6 and E3>2/5 for EACH listed actual
port. A pair can use this domain only when both of its ports are listed on
the same axis. The physical order-box argument then retains both floors:
q stays between ordered endpoint q values, so its absolute value cannot
exceed the larger endpoint absolute value. This is not a relabeling of an
X-only recovery result, and no derivative proof is asserted here.
"""
from fractions import Fraction as F
from pathlib import Path
from copy import deepcopy
import json,hashlib
import comparison_direction_caps as comparison
from comparison_direction_caps import ROOT,HERE,plain,digest,second,terminal


def derive(record,*,bits=128):
    comparison_proof=comparison.derive(record,bits=bits)
    terminal_proof=terminal.derive(record,bits=bits)
    prior=comparison_proof['original_prior']
    if prior[14]!=prior[15] or prior[16]!=prior[17]:raise ValueError('Axis-independent beam/source ranges required')
    terminal_bound=terminal.output_lower(F(2,5),prior,terminal_proof['stage_gain_caps'],bits=bits)
    terminal_threshold=terminal_bound['reflected_output_lower'];axes=[]
    hashes=dict(comparison_proof['source_hashes']);hashes.update(terminal_proof['source_hashes'])
    for axis in (0,1):
        proof=second.certify_record(record,axis=axis,epsilon=F(1,6),bits=bits)
        second_threshold=proof['theorem']['absolute_output_lower_if_unit_second_root_at_most_threshold']
        radii=proof['compatible_output_abs_uppers']
        qualified=tuple(k for k in proof['qualified_samples'] if radii[k]<terminal_threshold)
        ports=tuple(dict(sample=k,compatible_output_abs_upper=radii[k],
            second_root_strict_lower=F(1,6),terminal_root_strict_lower=F(2,5),
            second_contradiction_gap=second_threshold-radii[k],
            terminal_contradiction_gap=terminal_threshold-radii[k]) for k in qualified)
        axes.append(dict(axis=axis,qualified_samples=qualified,qualified_count=len(qualified),ports=ports,
            second_margin_certificate_binding=second.fc.digest(proof)))
        hashes.update(proof['source_hashes'])
    hashes[str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return dict(schema='qualified_scalar_order_comparison_ports.v1',bits=bits,
        record_binding=digest(record),source_hashes=hashes,original_prior=prior,
        comparison_direction_binding=digest(comparison_proof),
        terminal_margin_binding=digest(terminal_proof),terminal_pointwise_threshold=terminal_threshold,
        terminal_threshold_proof=terminal_bound,axis_qualifications=tuple(axes),
        normal_root_closed_lowers=comparison_proof['normal_root_closed_lowers'],
        outgoing_abs_caps=comparison_proof['outgoing_abs_caps'],
        outgoing_vertical_lowers=comparison_proof['outgoing_vertical_lowers'],
        scalar_kernel_domain_is_identical_for_qualified_axes=True,
        each_pair_requires_two_qualified_same_axis_endpoints=True,
        unknown_native_parameters=18,original_broad_priors_retained=True,
        all_face_partials_proved=False,temporal_order_disjunction_proved=False,
        candidate_read=False,truth_read=False,global_recovery_proved=False)


def verify(record,certificate):
    try:return digest(derive(record,bits=certificate['bits']))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError):return False


def main():
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    proof=derive(record);assert verify(record,proof)
    high=derive(record,bits=192)
    assert [r['qualified_samples'] for r in high['axis_qualifications']]==[r['qualified_samples'] for r in proof['axis_qualifications']]
    rejected=[]
    for kind in ('source','record','unqualified_Y','terminal_floor','threshold'):
        bad=deepcopy(proof)
        if kind=='source':bad['source_hashes']['fake']='0'*64
        elif kind=='record':bad['record_binding']='0'*64
        elif kind=='unqualified_Y':
            row=bad['axis_qualifications'][1];extra=next(k for k in range(200) if k not in row['qualified_samples'])
            row['qualified_samples']=(*row['qualified_samples'],extra)
        elif kind=='terminal_floor':bad['normal_root_closed_lowers']=(F(0),F(1,6),F(1,2))
        else:bad['terminal_pointwise_threshold']+=1
        assert not verify(record,bad);rejected.append(kind)
    changed=deepcopy(record);changed['eta']*=2;assert not verify(changed,proof)
    path=HERE/'qualified_order_ports_certificate.json';path.write_text(json.dumps(plain(proof),indent=2)+'\n')
    assert verify(record,json.loads(path.read_text()))
    counts=[row['qualified_count'] for row in proof['axis_qualifications']]
    controls=dict(status='pass',certificate_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        qualified_counts=counts,qualified_unordered_pairs=sum(n*(n-1)//2 for n in counts),
        same_terminal_root_floor_for_both_axes='2/5',terminal_output_threshold=float(proof['terminal_pointwise_threshold']),
        precisions_replayed=[128,192],tampering_rejected=rejected,changed_eta_rejected=True,
        temporal_order_disjunction_proved=False)
    (HERE/'qualified_order_ports_controls.json').write_text(json.dumps(controls,indent=2)+'\n')
    print(json.dumps(controls))


if __name__=='__main__':main()
