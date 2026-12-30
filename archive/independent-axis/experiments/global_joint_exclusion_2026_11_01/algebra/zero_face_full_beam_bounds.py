"""Two-sided native beam contractions from completed zero-face comparisons.

For fixed original nuisance hardware F0(beta) is strictly increasing on
[-25,25]: all air/glass slope derivatives are positive and all lengths are
positive. At fixed beta its exact extrema over source, gap, screen distance
and each glass index occur at the sign-dependent prior endpoints below.
Thus L>max F0(b) implies beta>b, and U<min F0(b) implies beta<b. We retain
closed rational outer bounds and every predecessor label, including all
unconstrained labels. No output-strip hypothesis is imposed on the fictitious
zero-face endpoint; the completed bridge supplies that comparison separately.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,sys,time
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import zero_face_order_bounds as old
from native_direction_caps import digest,plain
from risley_lattice.validated_arithmetic import DyadicContext
import numpy as np
ROOT=old.ROOT
OLD_DIRECTORY=HERE/'zero_face_order_bounds_verified'
OLD_CERT_SHA='fbc11a134509682088d2098dea730895ad84fe768a62714de8751ab0e0938248'
OLD_CONTROLS_SHA='8f19d40717c91193bd31ef9f17e18c14ecb1998fdd5e62cba0bac75acded5ef8'
OLD_DATA_SHA='61a94320f7850e2f4f9e44c7dd03efaa876f40fea0efb4d28e03991a644a875d'
OLD_SOURCE_SHA='2711129f0fd9b91f1a732d2427580b4cb720afe442781e6bc7d6f53e184fb03f'
OUT=HERE/'zero_face_full_beam_bounds_verified'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def completed_zero_receipt(record):
    cert_path=OLD_DIRECTORY/'certificate.json';control_path=OLD_DIRECTORY/'controls.json';data_path=OLD_DIRECTORY/'bounds.npz'
    if (sha(cert_path)!=OLD_CERT_SHA or sha(control_path)!=OLD_CONTROLS_SHA or
        sha(data_path)!=OLD_DATA_SHA or sha(old.__file__)!=OLD_SOURCE_SHA):raise ValueError('Changed completed zero-face proof')
    cert=json.loads(cert_path.read_text());controls=json.loads(control_path.read_text())
    bridge,labels,_=old.foundations(record)
    if digest(bridge)!=digest(cert['bridge']):raise ValueError('Zero-face comparison assumptions changed')
    if (controls['status']!='PASS' or controls['certificate_sha256']!=OLD_CERT_SHA or controls['source_sha256']!=OLD_SOURCE_SHA or
        controls['full_serialized_replay'] is not True or controls['global_recovery_proved'] is not False or
        cert['status']!='CERTIFIED_NECESSARY_NATIVE_BOUNDS' or cert['report']['all_parent_labels_retained'] is not True or
        cert['global_recovery_proved'] is not False):raise ValueError('Zero-face receipt is not completed')
    witness=ROOT/cert['witness_path']
    if sha(witness)!=cert['witness_file_sha256']:raise ValueError('Original zero-face witnesses changed')
    with np.load(data_path,allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    if old.array_digest(arrays)!=cert['output_array_binding'] or not np.array_equal(arrays['key'],labels['key']) or not np.array_equal(arrays['phase'],labels['phase']):
        raise ValueError('Completed zero-face arrays no longer match exact parent')
    artifacts=dict(bridge['artifact_hashes'])
    for p in (cert_path,control_path,data_path,witness):artifacts[str(p.relative_to(ROOT))]=sha(p)
    return cert,arrays,artifacts

def threshold_envelopes(prior,bits=128):
    prior=tuple(tuple(map(F,p)) for p in prior);ctx=DyadicContext(bits);I=ctx.interval
    if (prior[12]!=(F(50),F(200)) or prior[13]!=(F(2),F(15)) or
        prior[14:16]!=((F(-25),F(25)),)*2 or prior[16:]!=((F(-5),F(5)),)*2):raise ValueError('Unsupported original geometry/source prior')
    rows=[]
    for eighth in range(-200,201):
        beta=F(eighth,8);s,c=ctx.sincos_turns(beta/360)
        if eighth==0:s=I(0);c=I(1)
        if c.lower<=0:raise ValueError('Zero-face reference is not forward')
        tangent=s/c
        minimum=I(-5);maximum=I(5)
        minimum+=I(6+2*prior[13][0 if eighth>=0 else 1]+prior[12][0 if eighth>=0 else 1])*tangent
        maximum+=I(6+2*prior[13][1 if eighth>=0 else 0]+prior[12][1 if eighth>=0 else 0])*tangent
        for nlo,nhi in prior[9:12]:
            nmin=nhi if eighth>=0 else nlo;nmax=nlo if eighth>=0 else nhi
            minimum+=3*s/(I(nmin*nmin)-s*s).sqrt()
            maximum+=3*s/(I(nmax*nmax)-s*s).sqrt()
        rows.append(dict(beam_eighth=eighth,minimum_lower=minimum.lower,minimum_upper=minimum.upper,
            maximum_lower=maximum.lower,maximum_upper=maximum.upper))
    return rows

def contract(record,old_arrays,rows):
    eta=F(record['eta']);y=[[F(v) for v in row] for row in record['positions']]
    N=len(old_arrays['key']);lower=np.array(old_arrays['beam_lower_eighth_degrees'],copy=True)
    upper=np.full((N,2),200,dtype='<i2')
    for axis in (0,1):
        for kind in ('lower','upper'):
            samples=old_arrays[kind+'_sample'][:,axis]
            for k in np.unique(samples):
                k=int(k)
                if k<0:continue
                if kind=='lower':
                    value=y[k][axis]-eta;choices=[r['beam_eighth'] for r in rows if r['maximum_upper']<value]
                    if choices:lower[samples==k,axis]=np.maximum(lower[samples==k,axis],max(choices))
                else:
                    value=y[k][axis]+eta;choices=[r['beam_eighth'] for r in rows if value<r['minimum_lower']]
                    if choices:upper[samples==k,axis]=min(choices)
    if np.any(lower>upper):raise ValueError('Empty beam interval needs a separately recorded whole-label exclusion')
    if np.any(lower < -200) or np.any(upper>200):raise ValueError('Native beam interval escaped original prior')
    output={k:np.array(old_arrays[k],copy=True) for k in ('key','phase','lower_sample','upper_sample')}
    output.update(beam_lower_eighth_degrees=lower,beam_upper_eighth_degrees=upper)
    reports=[]
    for axis in (0,1):
        pairs,counts=np.unique(np.stack((lower[:,axis],upper[:,axis]),axis=1),axis=0,return_counts=True)
        reports.append(dict(axis=axis,lower_contracted_labels=int(np.sum(lower[:,axis]>-200)),upper_contracted_labels=int(np.sum(upper[:,axis]<200)),
            intervals=[dict(lower=str(F(int(a),8)),upper=str(F(int(b),8)),labels=int(count)) for (a,b),count in zip(pairs,counts)]))
    return output,reports

def derive(record):
    old_cert,arrays,artifacts=completed_zero_receipt(record)
    rows=threshold_envelopes(old_cert['bridge']['original_prior']);output,reports=contract(record,arrays,rows)
    sources=dict(old_cert['bridge']['source_hashes']);sources[str(Path(__file__).relative_to(ROOT))]=sha(__file__)
    result=plain(dict(schema='verified_two_sided_zero_face_beam_bounds.v1',status='CERTIFIED_NECESSARY_NATIVE_BOUNDS',
        record_binding=digest(record),model='independent_axis',clock='ideal_k_over_20',
        original_prior=old_cert['bridge']['original_prior'],source_hashes=sources,artifact_hashes=artifacts,
        completed_zero_face_receipt_sha256=OLD_CERT_SHA,completed_zero_face_controls_sha256=OLD_CONTROLS_SHA,
        previous_witnesses_reused_only_with_current_full_ancestry=True,zero_face_bridge_binding=digest(old_cert['bridge']),
        fixed_hardware_zero_output_strictly_increasing_in_native_beam=True,
        sign_dependent_geometry_and_glass_extrema_keep_full_original_priors=True,
        threshold_precision_bits=128,thresholds=rows,output_array_binding=old.array_digest(output),axes=reports,
        parent_labels=len(arrays['key']),retained_labels=len(output['key']),removed_labels=0,
        all_parent_labels_retained=True,unselected_coordinates_keep_full_original_priors=True,
        no_zero_output_strip_assumption=True,all18_unknown=True,candidate_read=False,truth_read=False,global_recovery_proved=False))
    current,_,after=completed_zero_receipt(record)
    if digest(current)!=digest(old_cert) or digest(after)!=digest(artifacts):raise ValueError('Zero-face ancestors changed during contraction')
    return result,output

def verify(record,certificate,arrays):
    try:
        rebuilt,output=derive(record)
        return digest(rebuilt)==digest(certificate) and old.array_digest(output)==old.array_digest(arrays)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError,IndexError):return False

if __name__=='__main__':
    started=time.perf_counter();record=json.loads(old.RECORD.read_text());certificate,arrays=derive(record)
    OUT.mkdir(exist_ok=True)
    if any(OUT.iterdir()):raise FileExistsError(OUT)
    np.savez(OUT/'bounds.npz',**arrays);(OUT/'certificate.json').write_text(json.dumps(certificate,indent=2)+'\n')
    print(json.dumps(dict(certificate_sha256=sha(OUT/'certificate.json'),array_file_sha256=sha(OUT/'bounds.npz'),axes=certificate['axes'],seconds=time.perf_counter()-started)))
