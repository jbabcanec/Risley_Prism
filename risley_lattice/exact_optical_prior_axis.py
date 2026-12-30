"""Exact smaller axis relation on the original full18 physical prior.

The root expressions equal the original axis recurrence. Only guards proved
redundant on the original prior and the positive observation denominator are
removed. All19 named guard slots remain for the frozen binder interface.
See paper/EXACT_SIMPLIFICATION_LEMMAS.md for the domain implication proof.
"""


def axis_relation(c):
    names = [f'{kind}{i+1}' for i in range(3) for kind in ('V', 'W', 'ng')]
    names += ['d_W', 'gap', 'beam', 'source', 'threshold']
    v = {name: c.var(name) for name in names}
    X = v['beam']; H = c.add(c.one, c.sq(X))
    num = c.add(v['source'], c.mul(c.const(6), X)); den = c.one
    guards = [(f'ng{i+1}', c.one, (1,)) for i in range(3)]
    radial_nodes = []
    for i in range(3):
        V, W, ng = [v[f'{kind}{i+1}'] for kind in ('V', 'W', 'ng')]
        r = c.add(c.one, c.sq(V), c.sq(W)); radial_nodes.append(r)
        qr = c.add(c.one, c.sq(W)); Q = c.root(qr, f'{i+1}:Q')
        br = c.sub(c.mul(c.sq(ng), H), c.sq(X)); B = c.root(br, f'{i+1}:B')
        A = c.add(c.mul(Q, X), c.mul(V, B))
        er = c.sub(c.mul(r, H), c.sq(A)); E = c.root(er, f'{i+1}:E')
        xn = c.sub(c.mul(Q, A), c.mul(V, E))
        zn = c.add(c.mul(V, A), c.mul(Q, E))
        D = c.sub(c.mul(Q, B), c.mul(V, X))
        guards += [(f'{i+1}:Q_rad', c.one, (1,)),
                   (f'{i+1}:B_rad', c.one, (1,)),
                   (f'{i+1}:E_rad', c.one if i == 0 else er, (1,)),
                   (f'{i+1}:forward', c.one, (1,)),
                   (f'{i+1}:intersection', c.one, (-1, 1))]
        G = v['d_W'] if i == 2 else v['gap']
        shift = c.add(c.mul(c.const(3), r, X, E), c.mul(G, xn, D))
        num = c.add(c.mul(r, B, E, num), c.mul(shift, den))
        den = c.mul(zn, D, den)
        X, H = xn, c.mul(c.sq(r), H)
    guards.append(('output-denominator', c.one, (-1, 1)))
    return dict(variables=v, guards=guards, numerator=num, denominator=den,
                comparison=c.sub(num, c.mul(v['threshold'], den)),
                radial_nodes=radial_nodes, radical_count=len(c.roots),
                comparison_meaning='sign(output-threshold) on original full18 prior and retained strict guards',
                required_domain=dict(glass_lower=[13, 10], glass_upper=[181, 100],
                                     abs_primary_rotor_upper=[1, 3], abs_beam_upper=[1, 2]),
                nontrivial_physical_guards=['2:E_rad', '3:E_rad'],
                original_full18_prior_required=True)
