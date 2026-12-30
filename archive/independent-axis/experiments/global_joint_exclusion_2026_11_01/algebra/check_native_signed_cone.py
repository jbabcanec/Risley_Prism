"""Record-bound native cuts and closed-cover controls; no optical evaluation."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
from copy import deepcopy
from fractions import Fraction as F
import hashlib,json,time
from pathlib import Path
from native_signed_cone import HERE,ROOT,derive,verify,plain,SignedConeContractor,exact_prior_region_volume,digest

def main():
    started=time.monotonic();path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    raw=path.read_bytes();record=json.loads(raw)
    expected='da33d510b57f1dfde1d446942517ed7cc9e345d63e77da4830b936f817ddd2c5'
    assert hashlib.sha256(raw).hexdigest()==expected
    certificate=derive(record);assert verify(record,certificate)
    engine=SignedConeContractor(record,certificate)
    partition=engine.partition();assert engine.verify_partition(partition)
    saved=plain(partition);assert engine.verify_partition(saved)
    # A strict subset of an excluded region remains excluded, and missing
    # cone signs cannot silently acquire the signed inequality.
    native=list(engine.prior)
    positive=list(native)
    for i in (3,4,5):positive[i]=(F(0),F(18))
    positive[14]=(F(13),F(25));assert engine.contract(positive)['status']=='excluded'
    mixed=list(positive);mixed[3]=(F(-18),F(-1));mixed[15]=(F(1),F(25))
    assert engine.contract(mixed)['status']=='retained'
    negative_y=list(native);negative_y[15]=(F(-25),F(0))
    for i in (3,4,5):negative_y[i]=(F(0),F(18));negative_y[i+3]=(F(-18),F(0))
    assert engine.contract(negative_y)['status']=='excluded'
    changed_y=list(negative_y);changed_y[6]=(F(1),F(18))
    assert engine.contract(changed_y)['status']!='excluded'
    budget=engine.partition(max_nodes=1);assert engine.verify_partition(budget)
    assert budget['retained_cells']==(engine.prior,) and budget['excluded_volume_fraction']==0
    tamper=[]
    for mode in ('record','eta','model','prior','cap','weight'):
        r=deepcopy(record);c=deepcopy(certificate)
        if mode=='record':r['positions'][0][0]+=1
        elif mode=='eta':r['eta']*=2
        elif mode=='model':r['model']='coupled_vector'
        elif mode=='prior':r['prior_lower'][14]=-26
        elif mode=='cap':c['x_cones'][0]['allowed_V_upper']=F(1)
        else:c['x_cones'][0]['native_positive_weights']=(F(1),)*4
        assert not verify(r,c);tamper.append(mode)
    for mode in ('drop_child','split_point','contraction','volume','frontier'):
        p=deepcopy(partition)
        if mode=='drop_child':p['nodes'][0]['children'].pop()
        elif mode=='split_point':p['nodes'][0]['split_value']=F(1)
        elif mode=='contraction':p['nodes'][0]['contraction']['reason']='tampered'
        elif mode=='volume':p['retained_volume']+=1
        else:p['retained_cells']=p['retained_cells'][:-1]
        assert not engine.verify_partition(p);tamper.append('cover_'+mode)
    region=exact_prior_region_volume()
    assert F(15,100)<partition['excluded_volume_fraction']<region['union_excluded_fraction']<F(17,100)
    # Whole original18-coordinate volume is used; all other dimensions cancel.
    stats=dict(record_sha256=expected,certificate_sha256=digest(certificate),
        original_prior_partition_verified=True,serialized_partition_verified=True,
        nodes=len(partition['nodes']),retained_cells=len(partition['retained_cells']),
        excluded_leaves=sum(n.get('terminal')=='excluded' for n in partition['nodes']),
        contracted_nodes=sum(n['contraction']['status']=='contracted' for n in partition['nodes']),
        rectangular_cover_excluded_fraction=partition['excluded_volume_fraction'],
        rectangular_cover_excluded_percent=float(100*partition['excluded_volume_fraction']),
        exact_simplex_union_excluded_fraction=region['union_excluded_fraction'],
        exact_simplex_union_excluded_percent=float(100*region['union_excluded_fraction']),
        y_negative_cone_excluded_fraction=F(1,16),
        interpretation='Original native-prior geometric volume, not posterior probability or fraction of physically feasible systems',
        controls_passed=6+len(tamper),tamper_controls=tamper,
        candidate_read=False,truth_read=False,optical_calls=0,all18_unknown=True,
        full_original_prior_accounted_for=True,all_complementary_regions_retained=True,
        remaining_native_coordinate_envelope_unchanged=True,global_recovery_proved=False,
        elapsed_seconds=time.monotonic()-started,
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for name,value in (('native_cone_certificate.json',dict(record_sha256=expected,certificate=certificate)),
                       ('native_cone_partition.json',partition),('native_cone_region_volume.json',region),
                       ('native_cone_controls.json',stats)):
        target=HERE/name
        if target.exists():raise FileExistsError(target)
        target.write_text(json.dumps(plain(value),indent=2)+'\n')
    print(json.dumps(plain(stats)))

if __name__=='__main__':main()
