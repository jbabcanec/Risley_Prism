"""Exact zero-face comparison bounds on the pinned original-prior frontier.

For fixed nuisance hardware, the zero projected-face trace is physical and
has x=sin(beta), E=v=cos(beta), D=B and A=1 at all three prisms. Its output is

 F0=p+(6+2*gap+d)*tan(beta)+3*sum(sin(beta)/sqrt(n_i**2-sin(beta)**2)).

Every zero endpoint satisfies the completed derivative kernels' root and ray
bounds. A qualified actual endpoint and the comparable zero endpoint bracket
q and outgoing angle throughout their ordered face box. Thus that box stays
physical and in the already-proved positive-partial domain, even if F0 is
outside the observed output strip. This explicitly extends the endpoint
hypotheses; it does not apply output-strip upper bounds to F0.

All actual faces <=0 imply F0>=y-eta; all >=0 imply F0<=y+eta. If the lower
bound L>5, beta>0. For beta>=0, glass_slope/tan(beta)<=1/n, giving
 F0 <= 5+(236+90/13)*tan(beta).
Strict outward comparisons at rational eighth-degree beta values yield
closed necessary beam lower bounds. Unknown amplitudes, indices, geometry,
sources, speeds and phases remain free. Every predecessor label is retained.
"""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,os,sys
for _name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[_name]='1'
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT),str(BASE/'cover'),str(HERE)]
if sys.version_info[:2]==(3,12):sys.path.insert(0,str(ROOT/'.codex-deps'))
import numpy as np
import directed_signed_output_magnitude as completed_upper
import record_order_certificate as positive_order
import verify_magnitude_phase_eighths as phase
from native_direction_caps import digest,plain
from risley_lattice.validated_arithmetic import DyadicContext

PARENT=BASE/'ibex/global_magnitude/phase_eighth_full.independent.json'
PARENT_SHA='66e20417e1428d7915a267d509f69eee07ea0089f26e6bb3334acfbaa0dc44d4'
LABELS=PARENT.with_name('phase_eighth_full.remaining.bin')
TABLE_DIR=HERE/'directed_magnitude_tables_16000'
WITNESSES=HERE/'zero_face_order_probe_witnesses.npz'
RECORD=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
Q=2**30
LABEL_DTYPE=np.dtype([('key','<u8'),('phase','<u4')],align=False)
COEFFICIENT=F(236)+F(90,13)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check_hashes(mapping):
    for name,value in mapping.items():
        if sha(ROOT/str(name).replace('\\','/'))!=value:raise ValueError('Changed zero-face dependency: '+name)

def array_digest(arrays):
    h=hashlib.sha256()
    for name in sorted(arrays):
        a=np.ascontiguousarray(arrays[name])
        h.update(json.dumps([name,a.dtype.str,list(a.shape)],separators=(',',':')).encode()+b'\n')
        h.update(a.tobytes())
    return h.hexdigest()

def foundations(record):
    """Reuse pinned completed lemmas, with all current transitive bindings."""
    upper,_,artifacts=completed_upper.verified_upper_receipt(record)
    positive,_=positive_order.prepare(record)
    if digest(positive)!=upper['positive_order_certificate_binding']:raise ValueError('Positive-kernel object changed')
    prior=completed_upper.upper_gate.ancestor_gate.prior_of(upper)
    if (prior[12]!=(F(50),F(200)) or prior[13]!=(F(2),F(15)) or
        prior[14:16]!=((F(-25),F(25)),)*2 or prior[16:]!=((F(-5),F(5)),)*2 or
        any(lo<F(13,10) for lo,hi in prior[9:12])):raise ValueError('Zero-reference native prior differs')
    if sha(PARENT)!=PARENT_SHA:raise ValueError('Unknown completed frontier')
    parent=json.loads(PARENT.read_text())
    for field in ('source_hashes','scan_input_hashes','scan_output_hashes'):check_hashes(parent[field])
    parent_summary=PARENT.with_name('phase_eighth_full.json')
    if sha(parent_summary)!=parent['scan_summary_sha256'] or parent['optical_certificate_sha256']!=completed_upper.UPPER_SHA:
        raise ValueError('Predecessor optical/summary scope differs')
    phase.prerequisites(record,completed_upper.UPPER_PATH,
        [ROOT/str(name).replace('\\','/') for name in parent['optical_child_certificate_paths']])
    table_path=TABLE_DIR/'sin16000_i64le.bin';meta_path=TABLE_DIR/'certificate.json';meta=json.loads(meta_path.read_text())
    for p in (table_path,meta_path):
        expected=[v for name,v in parent['scan_input_hashes'].items() if (ROOT/name).resolve()==p.resolve()]
        if expected!=[sha(p)]:raise ValueError('Table differs from fully replayed predecessor')
    check_hashes(meta['source_hashes'])
    if meta['fixed_scale']!=Q or meta['sine_turn_period']!=16000 or meta['record_binding']!=digest(record):raise ValueError('Table record/scale mismatch')
    table=np.fromfile(table_path,dtype='<i8').reshape(16000,2)
    if np.any(table[:,0]>table[:,1]) or np.any(table < -Q) or np.any(table>Q):raise ValueError('Invalid fixed sine range')
    labels=np.fromfile(LABELS,dtype=LABEL_DTYPE)
    code=labels['key']*np.uint64(512)+labels['phase']
    if (len(labels)!=parent['remaining_labelled_phase_grid_cells'] or np.any(labels['phase']>=512) or
        np.any(labels['key']>=64*1400**3) or (len(code)>1 and np.any(code[1:]<=code[:-1]))):raise ValueError('Predecessor labels changed')
    ctx=DyadicContext(128);s,c=ctx.sincos_turns(F(25,360))
    floors=(F(0),F(1,6),F(2,5));caps=(F(4,5),F(24,25),F(15,16));vertical=(F(3,5),F(7,25),F(7,20))
    if not all(s.upper<bound for bound in caps) or not all(c.lower>bound for bound in floors+vertical):raise ValueError('Zero endpoint does not qualify')
    for axis in positive['axis_proofs']:
        if (tuple(map(F,axis['normal_root_closed_lowers']))!=floors or tuple(map(F,axis['outgoing_abs_caps']))!=caps or
            tuple(map(F,axis['outgoing_vertical_lowers']))!=vertical):raise ValueError('Completed derivative domain differs')
    if positive['order_box_lemma']['no_intermediate_output_bound_assumed'] is not True:raise ValueError('Wrong comparison-path theorem')
    sources=dict(upper['source_hashes']);sources.update(positive['source_hashes']);sources.update(meta['source_hashes'])
    for module in (completed_upper,positive_order,phase,phase.prior):sources[str(Path(module.__file__).relative_to(ROOT))]=sha(module.__file__)
    sources[str(Path(__file__).relative_to(ROOT))]=sha(__file__)
    for p in (PARENT,parent_summary,LABELS,table_path,meta_path,RECORD):artifacts[str(p.relative_to(ROOT))]=sha(p)
    proof=plain(dict(schema='verified_generic_zero_face_endpoint_bridge.v1',model='independent_axis',clock='ideal_k_over_20',
        record_binding=digest(record),original_prior=prior,source_hashes=sources,artifact_hashes=artifacts,
        predecessor_sha256=PARENT_SHA,completed_upper_receipt_sha256=completed_upper.UPPER_SHA,
        positive_kernel_binding=digest(positive),qualified_samples_by_axis=upper['qualified_samples_by_axis'],
        zero_ray_horizontal_abs_upper=s.upper,zero_normal_root_and_forward_lower=c.lower,
        zero_endpoint_has_gain_exactly_one=True,zero_endpoint_in_completed_positive_kernel_domain=True,
        ordered_box_inherits_endpoint_normal_root_and_direction_bounds=True,no_zero_output_strip_assumption=True,
        no_intermediate_output_strip_assumption=True,zero_output_formula='p+(6+2*gap+d)*tan(beta)+3*sum(sin(beta)/sqrt(n_i^2-sin(beta)^2))',
        lower_comparison='all projected faces <=0 implies F0>=observed-eta',
        upper_comparison='all projected faces >=0 implies F0<=observed+eta',
        positive_beam_output_upper_coefficient=COEFFICIENT,beam_positive_when_zero_output_lower_exceeds_five=True,
        beam_contraction_uses_rational_angles_and_outward_trigonometry=True,all18_unknown=True,candidate_read=False,truth_read=False,global_recovery_proved=False))
    return proof,labels,table

def tangent_thresholds(bits=128):
    ctx=DyadicContext(bits);thresholds=[]
    for eighth in range(201):
        s,c=ctx.sincos_turns(F(eighth,8*360))
        if c.lower<=0:raise ValueError('Nonpositive tangent denominator')
        thresholds.append(F(5)+COEFFICIENT*(s/c).upper)
    return tuple(thresholds)

def replay_witnesses(record,bridge,labels,table,witness):
    required={'key','phase','lower_sample','upper_sample'}
    if set(witness)!=required:raise ValueError('Malformed zero-reference witnesses')
    if (not np.array_equal(witness['key'],labels['key']) or not np.array_equal(witness['phase'],labels['phase']) or
        witness['key'].dtype!=np.dtype('<u8') or witness['phase'].dtype!=np.dtype('<u4')):raise ValueError('Witnesses do not cover the exact ordered parent labels')
    N=len(labels);coordinates=phase.prior.coordinates(labels['key'])
    qualified={int(a['axis']):set(a['qualified_samples']) for a in bridge['qualified_samples_by_axis']}
    eta=F(record['eta']);y=[[F(v) for v in row] for row in record['positions']]
    output={name:np.array(witness[name],copy=True) for name in required}
    for direction in ('lower','upper'):
        sample=witness[direction+'_sample']
        if sample.shape!=(N,2) or sample.dtype!=np.dtype('<i2') or np.any(sample < -1) or np.any(sample>=200):raise ValueError('Invalid proposed sample array')
        for axis in (0,1):
            for k in np.unique(sample[:,axis]):
                k=int(k)
                if k==-1:continue
                if k not in qualified[axis]:raise ValueError('Unqualified actual endpoint')
                ids=np.flatnonzero(sample[:,axis]==k)
                for j,coordinate in enumerate(coordinates):
                    index=coordinate[ids];n=(index%2800).astype(np.int64)-1400;p=((labels['phase'][ids]>>(3*j))&7).astype(np.int64)
                    lo=2*k*n-800+200*p+(4000 if axis==0 else 0)
                    hi=2*k*(n+1)-600+200*p+(4000 if axis==0 else 0)
                    a,b=phase.prior.sine(table,lo,hi);positive=index>=2800
                    face_lower=np.where(positive,a,-b);face_upper=np.where(positive,b,-a)
                    if np.any(face_upper>0) if direction=='lower' else np.any(face_lower<0):raise ValueError('Projected faces do not have the claimed whole-cell sign')
    thresholds=tangent_thresholds();beam=np.full((N,2),-200,dtype='<i2');axis_reports=[]
    for axis in (0,1):
        lo_samples=witness['lower_sample'][:,axis];hi_samples=witness['upper_sample'][:,axis]
        for k in np.unique(lo_samples):
            k=int(k)
            if k<0:continue
            L=y[k][axis]-eta
            if L>5:
                choices=[j for j,t in enumerate(thresholds) if t<L]
                if choices:beam[lo_samples==k,axis]=max(choices)
        comparisons=[]
        for lo,hi in np.unique(np.stack((lo_samples,hi_samples),axis=1),axis=0):
            if lo>=0 and hi>=0 and y[int(lo)][axis]-eta>y[int(hi)][axis]+eta:
                raise ValueError('Zero-output contradiction requires an explicit separate exclusion schema')
        chosen=sorted(set(int(v) for v in beam[:,axis] if v>-200))
        axis_reports.append(dict(axis=axis,lower_witness_labels=int(np.sum(lo_samples>=0)),upper_witness_labels=int(np.sum(hi_samples>=0)),
            beam_lower_counts=[dict(lower=str(F(v,8)),labels=int(np.sum(beam[:,axis]==v))) for v in chosen],
            labels_proved_beta_at_least_27_over_4=int(np.sum(beam[:,axis]>=54))))
    output['beam_lower_eighth_degrees']=beam
    report=plain(dict(axes=axis_reports,all_parent_labels_retained=True,labels=N,removed_labels=0,
        exact_observation_fraction_arithmetic=True,eighth_degree_threshold_upper_values=thresholds,
        unknowns_not_contracted_keep_original_priors=True,zero_output_values_reconstructed_from_exact_record_and_sample_indices=True,
        no_native_volume_exclusion_count_claimed=True,global_recovery_proved=False))
    return output,report

def derive(record,witness_path=WITNESSES):
    witness_path=Path(witness_path).resolve();bridge,labels,table=foundations(record)
    with np.load(witness_path,allow_pickle=False) as z:witness={k:z[k].copy() for k in z.files}
    output,report=replay_witnesses(record,bridge,labels,table,witness)
    proof=dict(schema='verified_zero_face_native_beam_contractions.v1',status='CERTIFIED_NECESSARY_NATIVE_BOUNDS',bridge=bridge,
        witness_path=str(witness_path.relative_to(ROOT)),witness_file_sha256=sha(witness_path),witness_array_binding=array_digest(witness),
        output_array_binding=array_digest(output),report=report,global_recovery_proved=False)
    current,_,_=foundations(record)
    if digest(current)!=digest(bridge) or sha(witness_path)!=proof['witness_file_sha256']:raise ValueError('Inputs changed during zero-face replay')
    return plain(proof),output

def verify(record,proof,output):
    try:
        rebuilt,arrays=derive(record,ROOT/proof['witness_path'])
        return digest(rebuilt)==digest(proof) and array_digest(output)==array_digest(arrays)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError,IndexError):return False

if __name__=='__main__':
    import time
    started=time.perf_counter();record=json.loads(RECORD.read_text());proof,arrays=derive(record)
    target=HERE/'zero_face_order_bounds_verified'
    target.mkdir(exist_ok=True)
    if any(target.iterdir()):raise FileExistsError(target)
    np.savez(target/'bounds.npz',**arrays)
    (target/'certificate.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(dict(certificate_sha256=sha(target/'certificate.json'),array_file_sha256=sha(target/'bounds.npz'),report=proof['report']['axes'],seconds=time.perf_counter()-started)))
