"""Eight-root, prior-specialized threshold relation for three ordered prisms.

The last exit root is eliminated by the explicit conjugate-norm identity in
paper/STRUCTURED_THRESHOLD_ELIMINATION.md. No physical parameter is supplied.
The existing compiler grammar and all nineteen named guard slots are retained.
"""


def axis_relation(c):
    names=[f'{kind}{i+1}' for i in range(3) for kind in ('V','W','ng')]
    names+=['d_W','gap','beam','source','threshold']
    v={name:c.var(name) for name in names}
    X=v['beam']; H=c.add(c.one,c.sq(X))
    num=c.add(v['source'],c.mul(c.const(6),X)); den=c.one
    guards=[(f'ng{i+1}',c.one,(1,)) for i in range(3)]
    radial_nodes=[]
    for i in range(3):
        V,W,ng=[v[f'{kind}{i+1}'] for kind in ('V','W','ng')]
        r=c.add(c.one,c.sq(V),c.sq(W)); radial_nodes.append(r)
        qr=c.add(c.one,c.sq(W)); Q=c.root(qr,f'{i+1}:Q')
        br=c.sub(c.mul(c.sq(ng),H),c.sq(X)); B=c.root(br,f'{i+1}:B')
        A=c.add(c.mul(Q,X),c.mul(V,B))
        er=c.sub(c.mul(r,H),c.sq(A))
        D=c.sub(c.mul(Q,B),c.mul(V,X))
        guards += [(f'{i+1}:Q_rad',c.one,(1,)),(f'{i+1}:B_rad',c.one,(1,)),
                   (f'{i+1}:E_rad',c.one if i==0 else er,(1,)),
                   (f'{i+1}:forward',c.one,(1,)),(f'{i+1}:intersection',c.one,(-1,1))]
        if i<2:
            E=c.root(er,f'{i+1}:E')
            xn=c.sub(c.mul(Q,A),c.mul(V,E)); zn=c.add(c.mul(V,A),c.mul(Q,E))
            shift=c.add(c.mul(c.const(3),r,X,E),c.mul(v['gap'],xn,D))
            num=c.add(c.mul(r,B,E,num),c.mul(shift,den))
            den=c.mul(zn,D,den)
            X,H=xn,c.mul(c.sq(r),H)
        else:
            # E3 is deliberately not constructed. Its radicand guard remains.
            G,q=v['d_W'],v['threshold']
            K=c.add(c.mul(B,num),c.mul(c.const(3),X,den))
            u=c.sub(c.mul(G,Q),c.mul(q,V))
            vv=c.add(c.mul(G,V),c.mul(q,Q))
            P=c.sub(c.mul(r,K),c.mul(D,vv,den))
            Y=c.sub(c.mul(q,D,den),c.mul(Q,K))
            Ztarget=c.sub(c.mul(G,D,den),c.mul(V,K))
            norm=c.sub(c.mul(c.sq(A),c.add(c.sq(Y),c.sq(Ztarget))),c.mul(H,c.sq(P)))
            terms=dict(constant_sign_expression=c.mul(A,u),
                       root_coefficient_expression=P,reduced_norm_expression=norm)
    guards.append(('output-denominator',c.one,(-1,1)))
    return dict(variables=v,guards=guards,comparison_terms=terms,radial_nodes=radial_nodes,
        radical_count=len(c.roots),eliminated_last_exit_root=True,
        nontrivial_physical_guards=['2:E_rad','3:E_rad'],
        required_domain=dict(glass_lower=[13,10],glass_upper=[181,100],
                             abs_primary_rotor_upper=[1,3],abs_beam_upper=[1,2]),
        original_full18_prior_required=True,
        comparison_meaning='sign(output-threshold) via the exact structured last-exit rule')


def comparison_sign(compiler, relation):
    terms=relation['comparison_terms']
    sa=compiler.sign(terms['constant_sign_expression'])
    sb=compiler.sign(terms['root_coefficient_expression'])
    va,vb=compiler.value(sa),compiler.value(sb)
    if va==0: return sb
    if vb==0 or (va is not None and va==vb): return sa
    sn=compiler.sign(terms['reduced_norm_expression'])
    if va is not None and vb is not None: return compiler.times((sa,sn))
    return compiler.put(('quadratic_sign',sa,sb,sn))


def export_sign_predicates(compiler, predicates):
    """Export already compiled sign predicates, with no arithmetic placeholder."""
    c=compiler.c; live_s=set(); live_a=set(); pending=[node for name,node,allowed in predicates]
    while pending:
        node=pending.pop()
        if node in live_s: continue
        live_s.add(node); data=compiler.nodes[node]
        if data[0]=='polynomial': live_a.add(data[1])
        elif data[0]=='nonzero': pending.append(data[1])
        elif data[0]=='product': pending.extend(data[2])
        elif data[0]=='quadratic_sign': pending.extend(data[1:])
        elif data[0]!='constant': raise ValueError('Unsupported sign node')
    pending=list(live_a); live_a=set()
    while pending:
        node=pending.pop()
        if node in live_a: continue
        live_a.add(node); data=c.nodes[node]
        if c.masks[node] or data[0]=='root': raise AssertionError('Uneliminated radical')
        if data[0] in ('sum','product'): pending.extend(child for child,_ in data[2])
        elif data[0] not in ('const','var'): raise ValueError('Non-polynomial arithmetic')
    degrees={}
    for node in sorted(live_a):
        data=c.nodes[node]
        if data[0]=='const': degrees[node]=0
        elif data[0]=='var': degrees[node]=1
        elif data[0]=='sum': degrees[node]=max([0]+[degrees[child] for child,_ in data[2]])
        else: degrees[node]=sum(degrees[child]*power for child,power in data[2])
    atoms=[compiler.nodes[node][1] for node in live_s if compiler.nodes[node][0]=='polynomial']
    return dict(format='quantifier-free-polynomial-sign-circuit-v1',
        arithmetic={str(node):c.nodes[node] for node in sorted(live_a)},
        signs={str(node):compiler.nodes[node] for node in sorted(live_s)},conjunction=predicates,
        semantics={'nonzero':'0 if child=0, otherwise +1',
                   'quadratic_sign':'b if a=0; a if b=0 or a=b; otherwise a*c',
                   'polynomial':'exact sign of a root-free polynomial circuit'},
        stats=dict(arithmetic_nodes=len(live_a),sign_nodes=len(live_s),polynomial_atoms=len(atoms),
                   guards=len(predicates),max_polynomial_degree_upper=max([0]+[degrees[node] for node in atoms]),
                   all_polynomial_leaves_root_free=True,
                   structural_simplifications=dict(compiler.simplification_stats)),
        compiler='SimplifyingSignCompiler-v1 with structured last-exit rule',
        field_divisions=0,quantified_internal_variables=0,expanded_CAD_polynomials=False)
