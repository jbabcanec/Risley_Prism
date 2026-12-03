"""Compose the isolated1024/512/512 theorem and exercise its strict gate."""
from pathlib import Path
from copy import deepcopy
import argparse,hashlib,json,tempfile,time
import directed_output_magnitude_v3 as gate
from native_direction_caps import ROOT,HERE,plain,digest


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--recheck-ancestor',action='store_true');args=parser.parse_args()
    out=HERE/'directed_magnitude_v3_proved'
    if (out/'optical_certificate.json').exists() or (out/'summary.json').exists():raise FileExistsError(out)
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json';record=json.loads(record_path.read_text())
    ancestor=json.loads(gate.ANCESTOR_SUMMARY.read_text());paths=[ROOT/p for p in ancestor['ordered_partial_certificate_paths']]
    paths[1]=HERE/'second_partial_upper_512_v4_checkpoint_01.json';partials=[json.loads(p.read_text()) for p in paths]
    start=time.monotonic();proof=gate.derive(record,partials,recheck_ancestor=args.recheck_ancestor);seconds=time.monotonic()-start
    assert gate.verify(record,partials,json.loads(json.dumps(proof)))
    # Cached return objects are never the authoritative cache objects.
    mutated=gate.derive(record,partials);mutated['partial_caps'][0]='1';mutated['source_hashes']['invented']='0'*64
    assert digest(gate.derive(record,partials))==digest(proof)
    rejected=[]
    for kind in ('promotion','changed_cap','changed_strip','changed_prior','changed_qualification','ancestor_binding','old_inequality_only'):
        bad=deepcopy(proof)
        if kind=='promotion':bad['global_recovery_proved']=True
        elif kind=='changed_cap':bad['partial_caps'][1]='511'
        elif kind=='changed_strip':bad['output_strip_abs_upper']='100'
        elif kind=='changed_prior':bad['original_prior'][0][0]='0'
        elif kind=='changed_qualification':bad['qualified_samples_by_axis'][0]['qualified_samples'].pop()
        elif kind=='ancestor_binding':bad['ancestor_optical_receipt_sha256']='0'*64
        else:bad['inference_from_old_directed_inequality_alone']=True
        assert not gate.verify(record,partials,bad),kind;rejected.append(kind)
    for j in range(3):
        bad=deepcopy(partials);bad[j]['complete']=False
        assert not gate.verify(record,bad,proof);rejected.append('incomplete_face_'+str(j))
    for j in (0,2):
        bad=deepcopy(partials);bad[j]['unverified_extra']='changed child object'
        assert not gate.verify(record,bad,proof);rejected.append('changed_reused_child_'+str(j))
    bad=deepcopy(partials);bad[1]['source_hashes']['fake']='0'*64
    assert not gate.verify(record,bad,proof);rejected.append('changed_new_transitive_source')
    assert not gate.verify(record,partials[:2],proof);rejected.append('missing_face')
    # Never alter a frozen receipt: redirect the reader to an explicitly bad
    # temporary copy, checking that warm-cache authorization still fails.
    original_path=gate.ANCESTOR_RECEIPT
    with tempfile.TemporaryDirectory(prefix='directed_v3_controls_') as temporary:
        altered=Path(temporary)/'receipt.json';altered.write_bytes(original_path.read_bytes()+b'\n')
        try:
            gate.ANCESTOR_RECEIPT=altered
            assert not gate.verify(record,partials,proof)
        finally:gate.ANCESTOR_RECEIPT=original_path
    rejected.append('changed_ancestor_receipt_on_warm_cache')
    assert gate.verify(record,partials,proof)
    out.mkdir(parents=True,exist_ok=True)
    destination=out/'optical_certificate.json';destination.write_text(json.dumps(proof,indent=2)+'\n')
    summary=dict(status='COMPLETE_STRONGER_DIRECTED_OPTICAL_BOUND_V3',record_sha256=gate.sha(record_path),
        partial_certificate_sha256={str(p.relative_to(ROOT)):gate.sha(p) for p in paths},
        ordered_partial_certificate_paths=[str(p.relative_to(ROOT)) for p in paths],
        optical_certificate_sha256=gate.sha(destination),gate_source_sha256=gate.sha(Path(gate.__file__)),
        runner_source_sha256=gate.sha(Path(__file__)),partial_caps=proof['partial_caps'],
        ancestor_optical_receipt_sha256=gate.ANCESTOR_SHA,ancestor_summary_sha256=gate.SUMMARY_SHA,
        composition_verification_seconds=seconds,full_ancestor_recheck_requested=args.recheck_ancestor,
        unchanged_first_third_complete_proofs_reused_with_current_transitive_bindings=True,
        new_second_cap_verified_by_strict_full_exact_adapter=True,
        new_inequality_derived_by_reintegrating_proved_descent_path=True,
        controls_rejected=rejected,returned_mutation_isolated=True,unknown_native_parameters=18,
        original_broad_priors_retained=True,native_cells_excluded_here=0,global_recovery_proved=False,
        total_seconds=time.monotonic()-start)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
