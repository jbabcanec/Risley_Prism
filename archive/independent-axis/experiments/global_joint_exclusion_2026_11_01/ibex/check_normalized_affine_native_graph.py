"""Independent stage arithmetic and provenance controls for the affine DAG.

The candidate is used only as a retained physical point.  Random points test
algebraic parity, never observation-derived cuts unless they meet the record.
"""
from pathlib import Path
from fractions import Fraction as F
from copy import deepcopy
import hashlib,json,random,tempfile,time
import normalized_affine_native_graph as model
import check_normalized_native_graph as old_checks
from risley_lattice.validated_arithmetic import DyadicContext

HERE=Path(__file__).resolve().parent;ROOT=model.ROOT


def point_control(vector,record,basis,bits,bindings):
    """Use direct exit intersection and original rotation, independent of w."""
    ctx=DyadicContext(bits);I=ctx.interval;v=tuple(map(F,vector))
    wedges=[ctx.sincos_turns(v[3+j]/360)[0] for j in range(3)]
    beams=[ctx.sincos_turns(v[14+a]/360) for a in (0,1)]
    lookup={(r['sample'],r['axis'],r['prism']):r for r in bindings}
    max_residual=F(0);min_margin=F(1);max_identity_width=F(0);stage_count=0;matched_count=0
    for k,observed in enumerate(record['positions']):
        phases=[ctx.sincos_turns(v[j]*F(k,20)+v[6+j]/360) for j in range(3)]
        for axis in (0,1):
            x,v0=beams[axis];t0=x/v0;pos=I(v[16+axis])+6*t0;stages=[]
            qualified=k in basis['qualified_samples'][axis]
            for j in range(3):
                s=wedges[j]*phases[j][1-axis];c=(1-s*s).sqrt();n=I(v[9+j]);B=(n*n-x*x).sqrt()
                q=c*x+s*B;D=c*B-s*x;E=(1-q*q).sqrt();u=c*q-s*E;vertical=s*q+c*E
                glass=x/B;T=u/vertical;gain=B*E/(vertical*D);w=D-E
                # Original exit position, followed by screen intersection.
                exit_position=c*(B*pos+3*x)/D
                distance=v[12 if j==2 else 13]
                direct=exit_position+(distance-s/c*exit_position)*T
                normalized=gain*(pos+3*glass)+distance*T
                identity=direct-normalized
                assert identity.lower<=0<=identity.upper
                max_identity_width=max(max_identity_width,identity.width)
                ef=basis['first_normal_root_floor'] if j==0 else basis['terminal_root_floors'][axis] if j==2 else F(0)
                if qualified:ef=max(ef,basis['qualified_root_floors'][j])
                wf=ctx.interval(v[9+j]*v[9+j]-1+ef*ef).sqrt().upper-ef
                # Native-high upper, as used by the graph, rather than this point's index.
                whi=ctx.interval(basis['prior'][9+j][1]**2-1+ef*ef).sqrt().upper-ef
                gf=basis['qualified_gain_lowers'][j] if qualified else F(0)
                assert E.lower>=ef and gain.lower>=gf and gain.upper<=basis['gain_caps'][j]
                assert w.lower>=basis['prior'][9+j][0]-1 and w.upper<=whi
                assert whi>=wf
                actual=dict(s=s,c=c,x=x,B=B,q=q,D=D,E=E,w=w,u=u,v=vertical,gain=gain,position=direct,glass=glass,slope=T)
                key=(k,axis,j)
                if key in lookup:
                    row=lookup[key];matched_count+=1
                    assert row['qualified']==qualified and F(row['E_floor'])==ef and F(row['gain_floor'])==gf
                    assert w.upper<=F(row['normal_gap_upper'])
                    assert -F(row['u_cap'])<=u.lower<=u.upper<=F(row['u_cap'])
                    assert F(row['v_floor'])<=vertical.lower<=vertical.upper<=1
                stages.append((gain,glass,T));pos=direct;x=u;stage_count+=1
                min_margin=min(min_margin,B.lower,D.lower,E.lower,vertical.lower)
            (a1,g1,t1),(a2,g2,t2),(a3,g3,t3)=stages
            a=a1*a2*a3;b=a3*(a2*t1+t2)
            affine=a*v[16+axis]+b*v[13]+t3*v[12]+a*(6*t0+3*g1)+3*a3*(a2*g2+g3)
            identity=pos-affine
            assert identity.lower<=0<=identity.upper
            max_identity_width=max(max_identity_width,identity.width)
            y=F(observed[axis]);max_residual=max(max_residual,abs(pos.lower-y),abs(pos.upper-y))
            assert affine.lower>=y-F(record['eta']) and affine.upper<=y+F(record['eta'])
    assert max_residual<F(record['eta']) and min_margin>0
    return dict(bits=bits,stages_checked=stage_count,serialized_stage_bindings_checked=matched_count,
        exact_output_residual_upper=str(max_residual),minimum_physical_margin=str(min_margin),
        direct_normalized_affine_identity_max_interval_width=str(max_identity_width))


def main():
    started=time.monotonic();discovery=ROOT/'experiments/global_recovery_2026_11_01/discovery'
    record=json.loads((discovery/'record.json').read_text());candidate=json.loads((discovery/'candidate.json').read_text())['result']['parameters']
    graph=HERE/'normalized_affine/graph_12_matched.tsv';meta=json.loads(graph.with_suffix('.json').read_text())
    assert model.verify(graph)
    assert graph.read_text().splitlines()[:20]==(HERE/'normalized/graph_12_v3.tsv').read_text().splitlines()[:20]
    basis=model.foundations(record)
    assert len(model.identities()['exact_polynomial_identities'])==8
    points=[point_control(candidate,record,basis,bits,meta['stage_bindings']) for bits in (128,192)]
    # No candidate value may affect the optical graph or native headers.
    alternative=[(lo+hi)/2 for lo,hi in basis['prior']]
    original_query=model.build(record,candidate,(0,));alternative_query=model.build(record,alternative,(0,))
    for name in ('definitions','node_enclosures','outputs','foundations','stage_bindings','rotor_bindings'):
        assert model.plain(original_query[name])==model.plain(alternative_query[name]),name
    rng=random.Random(20261102);physical=0;worst=0
    for _ in range(2500):
        vector=[rng.uniform(float(a),float(b)) for a,b in basis['prior']]
        try:error=old_checks.float_compare(vector,rng.randrange(200))
        except ValueError:continue
        physical+=1;worst=max(worst,error)
    assert physical>2000 and worst<1e-7
    original=graph.read_bytes();rejected=[]
    with tempfile.TemporaryDirectory(prefix='normalized_affine_controls_') as temporary:
        target=Path(temporary)/'graph.tsv'
        for kind in ('source','record','prior_claim','target','promotion','root_floor','gain_floor','gap_upper','affine_bytes','candidate_header','qualified_gain_radius','gain_source_binding'):
            bad=deepcopy(meta);data=original
            if kind=='source':bad['source_hashes']['fake']='0'*64
            elif kind=='record':bad['record_sha256']='0'*64
            elif kind=='prior_claim':bad['original_prior_unchanged']=False
            elif kind=='target':bad['exact_native_target']='1/100'
            elif kind=='promotion':bad['global_recovery_proved']=True
            elif kind=='root_floor':bad['stage_bindings'][0]['E_floor']='1/2'
            elif kind=='gain_floor':bad['stage_bindings'][0]['gain_floor']='9/10'
            elif kind=='gap_upper':bad['stage_bindings'][0]['normal_gap_upper']='1/10'
            elif kind=='affine_bytes':data=original+b'\n'
            elif kind=='qualified_gain_radius':bad['foundations']['qualified_gain_output_radius']='100'
            elif kind=='gain_source_binding':bad['foundations']['qualified_gain_lower_binding']='0'*64
            else:
                lines=original.decode().splitlines();row=lines[2].split();row[2]='0x0.0p+0';lines[2]=' '.join(row);data=('\n'.join(lines)+'\n').encode()
            target.write_bytes(data);target.with_suffix('.json').write_text(json.dumps(bad))
            assert not model.verify(target),kind;rejected.append(kind)
    bad=deepcopy(record);bad['prior_lower'][0]=0
    try:model.build(bad,candidate,(0,))
    except ValueError:rejected.append('changed_native_prior')
    assert len(rejected)==13
    report=dict(status='PASS',source_sha256=model.sha(Path(model.__file__)),graph_sha256=model.sha(graph),
        control_source_sha256=model.sha(Path(__file__)),independent_parity_source_sha256=model.sha(Path(old_checks.__file__)),
        record_sha256=model.sha(discovery/'record.json'),candidate_sha256=model.sha(discovery/'candidate.json'),
        exact_polynomial_identity_count=8,all_record_exact_stage_controls=points,
        numerical_original_model_parity=dict(physical_trials=physical,max_absolute_discrepancy=worst,used_as_proof=False),
        candidate_changes_only_target_header=True,original_prior_headers_preserved=True,
        tampering_rejected=rejected,scope_audit='PASS: qualified gain bounds require actual band inside proved strip; all-port w caps decrease in E; shared geometry expansion is exact',
        all18_native_unknowns=True,global_recovery_proved=False,seconds=time.monotonic()-started)
    out=HERE/'normalized_affine/controls.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
