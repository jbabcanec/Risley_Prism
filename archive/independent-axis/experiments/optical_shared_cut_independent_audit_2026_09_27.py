"""Independent symbolic and adversarial audit; no optical values evaluated."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.algebraic_graph import Polynomial as P,Constraint
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph
from risley_lattice.optical_shared_cut_2026_09_27 import (
    shared_optical_energy_cuts,constraints_for_cell,hardware_energy_constraints)


def main():
    checks=[]
    def check(name,condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    # Independent polynomial proofs underlying the inequalities. Symbols are
    # unconstrained algebra indeterminates; none is assigned an optical value.
    n,A,k,Q,V,W,B,x,u,t,D,E,C,L,U=[P.variable(j) for j in range(15)]
    R2=1+A
    check('incoming orthogonal decomposition',not
          ((Q*B-V*x)*(Q*B-V*x)+(Q*x+V*B)*(Q*x+V*B)-(Q*Q+V*V)*(B*B+x*x)).terms)
    check('outgoing orthogonal decomposition',not
          ((Q*t-V*u)*(Q*t-V*u)+(Q*u+V*t)*(Q*u+V*t)-(Q*Q+V*V)*(u*u+t*t)).terms)
    check('paired normal norm follows from checked roots',not
          (Q*Q+V*V-R2-(Q*Q-1-W*W)-(V*V+W*W-A)).terms)
    tangential=Q*(u-x)-V*C
    gain=Q*(D-E)-R2*C
    check('deflection identity follows without dividing by wedge',not
          (Q*(R2*(u-x)-V*(D-E))-R2*tangential+V*gain).terms)
    invariant=D*D-E*E-R2*k
    check('upper normal-gap bound has nonnegative remainder',not
          (R2*k-(D-E)*(D-E)-2*E*(D-E)+invariant).terms)
    upper=U*(1+A)-A*(k-2*n+2)
    lower=A*k-L*(1+A)
    material=U*(n+1)-L*(n-1)
    check('material inequality is exact positive elimination',not
          ((n+1)*upper+(n-1)*lower-(1+A)*material+2*A*(k-n*n+1)).terms)
    check('zero wedge never divided out',not ((A*k-L*(1+A))-(-L)-A*(k-L)).terms)
    for energies in (((F(0),F(0)),),((F(1,10),F(1,5)),(F(1,3),F(1,2))),
                     ((F(1),F(3)),(F(2),F(4)))):
        got=hardware_energy_constraints(0,1,2,energies)
        ell=max(p[0] for p in energies);up=min(p[1] for p in energies)
        expected=(up*(1+A)-A*(k-2*n+2),A*k-ell*(1+A),up*(n+1)-ell*(n-1))
        check('kernel coefficients exact:'+str(energies),
              all(c.relation=='ge' and c.polynomial.terms==p.terms for c,p in zip(got['constraints'],expected)))
    disjoint=hardware_energy_constraints(0,1,2,((F(1,10),F(1,5)),(F(1,3),F(1,2))))
    check('distinct energies need not have overlapping intervals',disjoint['maximum_energy_lower']>disjoint['minimum_energy_upper'])

    graph=build_reduced_transfer_graph(2)
    bounds=graph.rational_bounds
    all_certs=[]
    corruption_count=0
    for prism in range(3):
        cert=shared_optical_energy_cuts(graph,bounds,prism_index=prism)
        all_certs.append(cert)
        check(f'prism{prism}: full source accepted',cert['status']=='ready' and len(cert['verified_source_identities'])==41)
        check(f'prism{prism}: actual cuts replay',constraints_for_cell(graph,bounds,cert) is not None)
        check(f'prism{prism}: all18 retained',cert['shared_indices']==tuple(range(18)) and not cert['full18_recovery_supplied'])
        for label in cert['verified_source_identities']:
            broken=deepcopy(graph)
            j=next(j for j,c in enumerate(broken.equalities) if c.label==label)
            c=broken.equalities[j]
            broken.equalities[j]=Constraint(c.label,c.polynomial+1,c.relation)
            check(f'prism{prism}: corrupted required identity {label}',
                  shared_optical_energy_cuts(broken,broken.rational_bounds,prism_index=prism)['status']=='unresolved')
            corruption_count+=1
        # These are interval/source mutations, not assigned optical states.
        for name,threshold in ((f'n{prism+1}',F(1)),(f'a2_{prism}',F(-1)),
                               (f'prism_0_0_{prism}_Q',F(0)),(f'prism_0_0_{prism}_B',F(0)),
                               (f'prism_0_0_{prism}_t',F(0)),(f'prism_0_0_{prism}_D',F(0)),
                               (f'prism_0_0_{prism}_E',F(-1))):
            broken=deepcopy(graph);j=broken.variable_names.index(name)
            broken.rational_bounds[j]=(threshold,broken.rational_bounds[j][1])
            check(f'prism{prism}: branch/material premise required {name}',
                  shared_optical_energy_cuts(broken,broken.rational_bounds,prism_index=prism)['status']=='unresolved')
        zero=dict(bounds)
        for name in (f'a{prism+1}',f'a2_{prism}'):
            zero[graph.variable_names.index(name)]=(F(0),F(0))
        check(f'prism{prism}: zero wedge cell retained',shared_optical_energy_cuts(graph,zero,prism_index=prism)['status']=='ready')
        critical=dict(bounds)
        for axis in (0,1):
            critical[graph.variable_names.index(f'prism_{axis}_0_{prism}_E')]=(F(0),F(0))
        check(f'prism{prism}: closed critical cell retained',shared_optical_energy_cuts(graph,critical,prism_index=prism)['status']=='ready')

    cert=all_certs[2]
    for i in range(3):
        broken=deepcopy(cert);c=broken['constraints'][i]
        broken['constraints']=tuple(Constraint(v.label,v.polynomial+1,v.relation) if j==i else v
                                    for j,v in enumerate(broken['constraints']))
        check(f'corrupt claimed cut{i} rejected',constraints_for_cell(graph,bounds,broken) is None)
    for key in ('maximum_energy_lower','minimum_energy_upper'):
        broken=deepcopy(cert);broken[key]+=1
        check('corrupt aggregate rejected:'+key,constraints_for_cell(graph,bounds,broken) is None)
    broken=deepcopy(cert);broken['paired_axis_ports']=()
    check('corrupt axis-port binding rejected',constraints_for_cell(graph,bounds,broken) is None)
    broken=deepcopy(cert);broken['sample_indices']=(0,)
    check('changed sample selection rejected',constraints_for_cell(graph,bounds,broken) is None)
    for malformed in ({},[],None,dict(status='ready',schema='foreign')):
        check('malformed proof rejected:'+str(malformed),constraints_for_cell(graph,bounds,malformed) is None)

    narrow=dict(bounds);narrow[16]=(F(0),F(1))
    local=shared_optical_energy_cuts(graph,narrow,prism_index=2)
    smaller=dict(narrow);smaller[16]=(F(1,4),F(3,4))
    check('contained target accepts local cuts',constraints_for_cell(graph,smaller,local) is not None)
    check('unrelated source coordinate broadening rejected',constraints_for_cell(graph,bounds,local) is None)
    broken=deepcopy(graph);broken.variable_names[16]='renamed_source'
    check('source graph name mutation invalidates certificate',constraints_for_cell(broken,bounds,cert) is None)
    broken=deepcopy(graph);broken.equalities.append(Constraint('added_source_equation',P.constant(0),'eq'))
    check('source graph constraint mutation invalidates certificate',constraints_for_cell(broken,bounds,cert) is None)

    sources=['risley_lattice/optical_shared_cut_2026_09_27.py','risley_lattice/reduced_transfer_graph.py',
             'experiments/optical_shared_cut_independent_audit_2026_09_27.py']
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        required_source_identity_corruptions=corruption_count,independent_all_domain_algebra=True,
        optical_records_instantiated=0,optical_states_evaluated=0,optical_forward_calls=0,
        actual_optical_graph_contracted=False,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources})
    out=ROOT/'experiments/results/constructive_turbo_2026_09_27/optical_shared_cut_independent_audit.json'
    out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'checks;',corruption_count,'required source identity corruptions rejected')


if __name__=='__main__':
    main()
