"""Isolated successful-cache dependency controls; no scientific source edits."""
from pathlib import Path
import hashlib,json,sys,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT),str(HERE)]
# Load the native Windows environment before imported legacy checker paths
# expose the separate Linux dependency directory.
import risley_lattice.validated_arithmetic
import verify_signed_native_batch as gate

def main():
    started=time.perf_counter();key,selected,bindings=gate.current_key()
    sentinel={'cache_probe':'success','mutable':[1]};gate._CACHE[key]=sentinel
    assert gate.derive()==sentinel
    exposed=gate.derive();exposed['mutable'].clear();assert gate._CACHE[key]['mutable']==[1]
    # A cached proof must still visit signed prerequisites.
    old_prerequisite=gate.selection.signed.prerequisites;calls=[]
    def blocked(*args,**kwargs):calls.append(True);raise ValueError('isolated signed ancestor rejection')
    gate.selection.signed.prerequisites=blocked
    try:
        try:gate.derive()
        except ValueError:pass
        else:raise AssertionError('Cached batch bypassed signed prerequisites')
        assert calls and not gate.verify(sentinel)
    finally:gate.selection.signed.prerequisites=old_prerequisite
    # Simulate a changed lower-only source hash, without touching a frozen file.
    optical=gate.selection.signed.optical_gate;hash_gate=optical.upper_gate
    lower=json.loads((HERE.parent/'algebra/third_partial_lower10_v1.json').read_text())
    candidates=[name for name in lower['source_hashes'] if name not in selected['source_hashes']]
    if not candidates:raise AssertionError('No unflattened lower descendant for regression control')
    chosen=next((n for n in candidates if 'lower' in n),candidates[0]);target=(ROOT/chosen).resolve()
    old_sha=hash_gate.sha;hits=[]
    def changed_sha(path):
        if Path(path).resolve()==target:hits.append(True);return '0'*64
        return old_sha(path)
    hash_gate.sha=changed_sha
    try:
        try:gate.derive()
        except ValueError:pass
        else:raise AssertionError('Cached batch ignored a changed third-lower descendant')
        assert hits and not gate.verify(sentinel)
    finally:hash_gate.sha=old_sha
    assert gate.derive()==sentinel
    output=HERE/'signed_native_batch_cache_controls.json'
    if output.exists():raise FileExistsError(output)
    result=dict(status='PASS',verifier_source_sha256=gate.sha(gate.__file__),selector_source_sha256=gate.sha(gate.selection.__file__),
        controls_source_sha256=gate.sha(__file__),cached_success_reenters_signed_prerequisites=True,
        unflattened_lower_descendant=chosen,changed_lower_source_hash_rejected_on_cache_hit=True,
        cached_return_mutation_isolated=True,original_sources_and_artifacts_unchanged=True,
        full_native_interval_batch_not_replayed_here=True,global_recovery_proved=False,seconds=time.perf_counter()-started)
    output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

if __name__=='__main__':main()
