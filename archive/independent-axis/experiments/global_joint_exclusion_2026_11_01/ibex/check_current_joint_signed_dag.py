"""Independent directed arithmetic for the native signed-row DAG attachments."""
from fractions import Fraction as F
from pathlib import Path
import json,time,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import risley_lattice.validated_arithmetic
import joint_current_native_v3 as joint
from check_joint_zero_face_native_v2 import read_graph,evaluate_output
from risley_lattice.validated_arithmetic import DyadicContext
from check_sampled_sign_cones import decode


def main():
    start=time.perf_counter();I=DyadicContext(256).interval;high=DyadicContext(256);count=0
    controls=json.loads((joint.OUT/'controls.json').read_text())
    if controls['status']!='PASS' or controls['source_sha256']!=joint.sha(joint.__file__):raise ValueError('Canonical graph control changed')
    for name,h in controls['graph_and_metadata_hashes'].items():
        if joint.sha(joint.ROOT/name)!=h:raise ValueError('Changed controlled graph')
    for group in (1,2,3):
        graph=joint.OUT/f'group{group}.tsv';m=decode(json.loads(graph.with_suffix('.json').read_text()))
        _,constants,ops,first=read_graph(graph)
        label=m['signed_row_proof']['labels'][0];cell=m['labels'][0]
        if (label['native_key'],label['phase'])!=(cell['native_key'],cell['phase']):raise ValueError('Mismatched conditional row label')
        by_index={r['row_index']:r for r in label['rows']}
        for p in range(12):
            native=[(F(a)+F(b))/2 for a,b in cell['full_original_native_cell']]
            for j in range(3):
                lo,hi=map(F,cell['full_original_native_cell'][3+j]);native[3+j]=lo+(hi-lo)*F((7*p+3*j)%12,11)
            for binding in m['signed_row_bindings']:
                row=by_index[binding['row_index']];identity=first+int(binding['node'][1:])
                actual=evaluate_output(constants,ops,identity,native)
                # sin(0)=0 exactly. The generic directed trigonometric routine
                # retains a tiny Taylor remainder at zero, which need not fit
                # inside the DAG's exact [0,0] enclosure of that same value.
                expected=sum((F(c)*(I(0) if native[3+j]==0 else high.sincos_turns(native[3+j]/360)[0])
                    for j,c in enumerate(row['native_signed_sine_coefficients'])),I(0))
                if not actual.lower<=expected.lower<=expected.upper<=actual.upper:raise ValueError('Signed DAG disagrees with independent native sine sum')
                count+=1
    result=dict(status='PASS',independent_192bit_DAG_vs_256bit_native_signed_sum_checks=count,
        canonical_graph_controls_sha256=joint.sha(joint.OUT/'controls.json'),source_sha256=joint.sha(__file__),
        original18_native_scope_unchanged=True,seconds=time.perf_counter()-start,global_recovery_proved=False)
    out=joint.OUT/'signed_dag_controls.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
