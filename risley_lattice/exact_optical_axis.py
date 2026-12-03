"""Reusable one-axis threshold template for the full three-prism predicate.

The same template is substituted four times: x/y and lower/upper observation
limits. Its physical guards are needed once per axis. This shares the large
radical-elimination calculation without fixing a physical parameter.
"""


def axis_relation(c):
    names = [f'{kind}{i+1}' for i in range(3) for kind in ('V','W','ng')]
    names += ['d_W','gap','beam','source','threshold']
    v = {name:c.var(name) for name in names}
    X = v['beam']; H = c.add(c.one,c.sq(X))
    num = c.add(v['source'],c.mul(c.const(6),X)); den = c.one
    guards = [(f'ng{i+1}',v[f'ng{i+1}'],(1,)) for i in range(3)]
    for i in range(3):
        V,W,ng = [v[f'{kind}{i+1}'] for kind in ('V','W','ng')]
        r = c.add(c.one,c.sq(V),c.sq(W))
        qr = c.add(c.one,c.sq(W)); Q = c.root(qr,f'{i+1}:Q')
        br = c.sub(c.mul(c.sq(ng),H),c.sq(X)); B = c.root(br,f'{i+1}:B')
        A = c.add(c.mul(Q,X),c.mul(V,B))
        er = c.sub(c.mul(r,H),c.sq(A)); E = c.root(er,f'{i+1}:E')
        xn = c.sub(c.mul(Q,A),c.mul(V,E))
        zn = c.add(c.mul(V,A),c.mul(Q,E))
        D = c.sub(c.mul(Q,B),c.mul(V,X))
        guards += [(f'{i+1}:Q_rad',qr,(1,)),(f'{i+1}:B_rad',br,(1,)),
                   (f'{i+1}:E_rad',er,(1,)),(f'{i+1}:forward',zn,(1,)),
                   (f'{i+1}:intersection',D,(-1,1))]
        G = v['d_W'] if i==2 else v['gap']
        shift = c.add(c.mul(c.const(3),r,X,E),c.mul(G,xn,D))
        num = c.add(c.mul(r,B,E,num),c.mul(shift,den))
        den = c.mul(zn,D,den)
        X,H = xn,c.mul(c.sq(r),H)
    guards.append(('output-denominator',den,(-1,1)))
    difference = c.sub(num,c.mul(v['threshold'],den))
    comparison = c.mul(difference,den)
    return dict(variables=v,guards=guards,numerator=num,denominator=den,
                comparison=comparison,radical_count=len(c.roots),
                comparison_meaning='sign(output-threshold), subject to the physical guards')


def full_record_template_contract():
    """Finite substitution rules completing the two-axis observation band."""
    return dict(
        eta_guard='eta >= 0',
        x_axis={'V_i':'U_i','W_i':'W_i','beam':'b_x','source':'source_x'},
        y_axis={'V_i':'W_i','W_i':'U_i','beam':'b_y','source':'source_y'},
        shared=['ng1','ng2','ng3','gap','d_W'],
        lower={'threshold':'y_axis - eta','allowed_signs':[0,1]},
        upper={'threshold':'y_axis + eta','allowed_signs':[-1,0]},
        physical_guards='conjoin the template guards once for each axis',
        native_prior='conjoin the original full18 transformed prior',
        no_unknowns_fixed=True,
        template_calls_are_finite_polynomial_substitution=True)
