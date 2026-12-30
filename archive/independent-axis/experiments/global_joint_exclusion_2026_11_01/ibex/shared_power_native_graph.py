"""Expose common optical powers and screen-weighted powers in the exact DAG.

alpha_i=(n_i-1) sin(ax_i), B_i=d_W alpha_i. At every actual sample,
u_i-u_(i-1)=alpha_i r_i (1+delta_i), where delta_i>=0 is the exact
quadratic normal correction. The terminal screen equation shares B_i and
d_W sin(beam_axis) across the complete record. No optical approximation,
additional physical unknown, calibration, or narrowed native prior is used.
"""
from pathlib import Path
from fractions import Fraction as F
from copy import deepcopy
import sys,json,argparse,hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
import risley_lattice.validated_arithmetic
import normalized_temporal_native_graph as base
from risley_lattice.algebraic_graph import Polynomial as P
plain=base.plain;sha=base.sha


def identities():
    n,D,E,q=P.variable(0),P.variable(1),P.variable(2),P.variable(3)
    correction=(n+1-D-E)*(n+D)*(1+E)-q*q*((1+E)+(n+D))
    ideal=(n*n-D*D-q*q)*(1+E)+(1-E*E-q*q)*(n+D)
    assert not (correction-ideal).terms
    a,r,d,x,u0,u1,u2,u3,k1,k2,k3,a1,a2,a3,r1,r2,r3=[P.variable(j) for j in range(4,21)]
    power_factor=(n*n-1)*a*r-(n-1)*a*r*(n+1)
    assert not power_factor.terms
    telescope=d*(u3-u0-a1*r1*k1-a2*r2*k2-a3*r3*k3)-d*((u1-u0-a1*r1*k1)+(u2-u1-a2*r2*k2)+(u3-u2-a3*r3*k3))
    assert not telescope.terms
    Y,v,A,B,position,glass,weighted=[P.variable(j) for j in range(21,28)]
    screen=D*(Y*v-weighted)-B*E*(position+3*glass)
    screen_ideal=D*(Y*v-v*A*(position+3*glass)-weighted)+(v*A*D-B*E)*(position+3*glass)
    assert not (screen-screen_ideal).terms
    return dict(exact_polynomial_remainders={name:polynomial.export() for name,polynomial in
        (('normal_quadratic_correction',correction-ideal),('shared_glass_wedge_factor',power_factor),('shared_screen_telescope',telescope),('terminal_screen_equation',screen-screen_ideal))},
        positive_denominators='n+D>0, 1+E>0, D+E>0, D>0 on the same original physical branches',
        correction_identity='(n+1)/(D+E)=1+q^2*(1/(n+D)+1/(1+E))/(D+E)',
        screen_identity='Y*v3=(Bglass3*E3/D3)*(P2+3*glass_slope3)+d_W*u3',
        correction_nonnegative=True,approximation_used=False)


def build(record,candidate,indices=None):
    proof=identities()
    query=base.build(record,candidate,indices);g=base.original.DAG();g.rows=deepcopy(query['definitions'])
    g.cache={(r['op'],tuple(r['children'])):r['name'] for r in g.rows}
    g.known_bounds={r['name']:dict(lower=F(r['lower']),upper=F(r['upper']),label='retained_canonical_optical_bound') for r in query['node_enclosures']}
    native=base.NATIVE_NAMES;power=[];screen_power=[]
    for j in range(3):
        wedge=g.op('sin',g.mul(native[3+j],'degree_aux'))
        alpha=g.mul(g.sub(native[9+j],'1'),wedge);power.append(alpha)
        screen_power.append(g.bound(g.mul('d_W',alpha),-50,50,'original_screen_times_glass_wedge_power'))
        nlo,nhi=query['foundations']['prior'][9+j]
        if not 1<nlo<=nhi<F(1801,1000) or 200*(nhi-1)*F(31,100)>=50:raise ValueError('Changed original power enclosure')
    stages={(r['sample'],r['axis'],r['prism']):r for r in query['stage_bindings']}
    rotors={(r['sample'],r['prism']):r for r in query['rotor_bindings']};bindings=[]
    for k in query['indices']:
        for axis in (0,1):
            stage=[stages[k,axis,j] for j in range(3)];beam=stage[0]['x']
            screen_beam=g.bound(g.mul('d_W',beam),-85,85,'original_screen_times_beam_sine')
            terms=[];corrections=[]
            for j,row in enumerate(stage):
                n=native[9+j];D,E,q=row['D'],row['E'],row['q'];den=g.add(D,E)
                delta=g.div(g.mul(g.square(q),g.add(g.div('1',g.add(n,D)),g.div('1',g.add('1',E)))),den)
                delta=g.bound(delta,0,3,'nonnegative_quadratic_normal_correction')
                ratio=g.bound(g.div(g.add(n,'1'),den),1,4,'positive_normal_ratio')
                g.bound(g.sub(ratio,g.add('1',delta)),0,0,'exact_quadratic_normal_correction')
                rotor=rotors[k,j]['cosine' if axis==0 else 'sine'];gain=g.add('1',delta)
                outgoing=g.add(row['x'],g.mul(power[j],rotor,gain))
                g.bound(g.sub(row['u'],outgoing),0,0,'exact_common_optical_power_step')
                terms.append(g.mul(screen_power[j],rotor,gain));corrections.append(delta)
            weighted=g.bound(g.add(screen_beam,*terms),-200,200,'screen_times_terminal_unit_horizontal')
            g.bound(g.sub(g.mul('d_W',stage[2]['u']),weighted),0,0,'exact_shared_screen_power_telescope')
            last=stage[2]
            upstream=g.mul(g.div(g.mul(last['B'],last['E']),last['D']),g.add(stage[1]['position'],g.mul('3',last['glass'])))
            g.bound(g.sub(g.mul(last['position'],last['v']),g.add(upstream,weighted)),0,0,'exact_observation_shared_screen_power')
            bindings.append(dict(sample=k,axis=axis,powers=tuple(power),screen_powers=tuple(screen_power),screen_beam=screen_beam,
                corrections=tuple(corrections),screen_horizontal=weighted,terminal_upstream=upstream))
    query['definitions']=g.rows
    query['node_enclosures']=base.original.node_enclosures(g,query['foundations']['prior'],query['pi_enclosure'],query['degree_enclosure'])
    query['shared_power_identities']=proof;query['shared_power_bindings']=bindings
    query['foundations']['source_hashes'][str(Path(__file__).relative_to(ROOT))]=sha(Path(__file__))
    return query


def export(path):
    discovery=ROOT/'experiments/global_recovery_2026_11_01/discovery';record=json.loads((discovery/'record.json').read_text())
    candidate=json.loads((discovery/'candidate.json').read_text())['result']['parameters'];query=build(record,candidate);text=base.render(query)
    metadata=dict(schema='risley.shared_screen_power_native_DAG.v1',record_sha256=sha(discovery/'record.json'),candidate_sha256=sha(discovery/'candidate.json'),
        graph_sha256=hashlib.sha256(text.encode()).hexdigest(),source_hashes=query['foundations']['source_hashes'],indices=query['indices'],
        nodes=len(query['definitions']),foundations=query['foundations'],stage_bindings=query['stage_bindings'],rotor_bindings=query['rotor_bindings'],
        shared_power_identities=query['shared_power_identities'],shared_power_bindings=query['shared_power_bindings'],
        original_physical_unknowns=18,original_native_prior_preserved=True,exact_native_target='1/1000',candidate_only_in_target_header=True,
        original_optical_equations_retained=True,all_added_relations_exact_necessary_identities=True,generating_truth_read=False,global_recovery_proved=False)
    if path.exists() or path.with_suffix('.json').exists():raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf8',newline='\n');path.with_suffix('.json').write_text(json.dumps(plain(metadata),indent=2)+'\n')
    print(json.dumps(dict(graph_sha256=metadata['graph_sha256'],nodes=metadata['nodes'],exact_identity_remainders=4)),flush=True)


def verify(path):
    try:
        metadata=json.loads(path.with_suffix('.json').read_text());discovery=ROOT/'experiments/global_recovery_2026_11_01/discovery'
        if metadata['record_sha256']!=sha(discovery/'record.json') or metadata['candidate_sha256']!=sha(discovery/'candidate.json'):return False
        query=build(json.loads((discovery/'record.json').read_text()),json.loads((discovery/'candidate.json').read_text())['result']['parameters']);text=base.render(query)
        return (text.encode()==path.read_bytes() and metadata['graph_sha256']==hashlib.sha256(text.encode()).hexdigest() and
            metadata['source_hashes']==query['foundations']['source_hashes'] and metadata['foundations']==plain(query['foundations']) and
            metadata['shared_power_identities']==plain(query['shared_power_identities']) and metadata['shared_power_bindings']==plain(query['shared_power_bindings']) and
            metadata['stage_bindings']==plain(query['stage_bindings']) and metadata['rotor_bindings']==plain(query['rotor_bindings']) and
            metadata['original_physical_unknowns']==18 and metadata['original_native_prior_preserved'] is True and metadata['global_recovery_proved'] is False)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError):return False


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();export(a.output)
