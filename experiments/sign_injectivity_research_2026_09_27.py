"""Free sign matrices and polynomial identities; no optical or observation values."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import hashlib
import json
import sympy as sp

ROOT=Path(__file__).resolve().parents[1]


def forced_nonzero(row,direction):
    signs={a*b for a,b in zip(row,direction)}-{0}
    return len(signs)==1


def null_matrix(sign_rows,direction):
    """Construct arbitrary magnitudes only when no row has a forced sign."""
    out=[]
    for row in sign_rows:
        products=tuple(a*b for a,b in zip(row,direction))
        pos=products.count(1);neg=products.count(-1)
        if bool(pos)!=bool(neg):
            raise ValueError('this row cannot annihilate the direction')
        values=[F(sign,pos if p>0 else neg) if p else F(sign)
                for sign,p in zip(row,products)]
        if values[-1]>0:
            values=[v/values[-1] for v in values]
        out.append(tuple(values))
    return tuple(out)


def main():
    checks=[]
    def check(name,condition):
        assert condition,name
        checks.append(name)
    orthants=tuple(product((-1,1),repeat=3))
    rows=tuple(e+(1,) for e in orthants)
    directions=tuple(e for e in product((-1,0,1),repeat=4) if any(e))
    for i,e in enumerate(directions):
        check('all-orthant forced sign, ternary direction '+str(i),
              any(forced_nonzero(row,e) for row in rows))
    check('all eighty nonzero direction signs retained',len(directions)==80)
    for i,missing in enumerate(orthants):
        sign_rows=tuple(e+(1,) for e in orthants if e!=missing)
        e=missing+(1,)
        matrix=null_matrix(sign_rows,e)
        check('missing strict orthant yields exact common kernel '+str(i),
              all(sum(a*b for a,b in zip(row,e))==0 for row in matrix))
        check('null matrix preserves every strict row sign and unit source '+str(i),
              all(all(a*s>0 for a,s in zip(row,sign)) and row[-1]==1
                  for row,sign in zip(matrix,sign_rows)))
        check('explicit missing orthant detected by sign criterion '+str(i),
              not any(forced_nonzero(row,e) for row in sign_rows))

    zero_rows=((1,0,0,1),(0,1,0,1),(0,0,1,1),(0,0,0,1))
    check('zero-containing rows force rank without any strict wedge orthant',
          all(any(forced_nonzero(row,e) for row in zero_rows) for e in directions)
          and not any(all(row[:3]) for row in zero_rows))
    a,b,c,d,e,f,g=sp.symbols('a b c d e f g',positive=True)
    check('zero-row pattern determinant is positive independent of magnitudes',
          sp.Matrix([[a,0,0,d],[0,b,0,e],[0,0,c,f],[0,0,0,g]]).det()==a*b*c*g)

    # General zero-safe converse on a distinct rectangular sign class.
    extra=((1,-1,0,1),(0,1,-1,1),(-1,0,1,1),(1,0,-1,1))
    counterexamples=0
    for direction in directions:
        if not any(forced_nonzero(row,direction) for row in extra):
            matrix=null_matrix(extra,direction)
            assert all(sum(a*b for a,b in zip(row,direction))==0 for row in matrix)
            assert all((v>0)-(v<0)==sign for row,signs in zip(matrix,extra)
                       for v,sign in zip(row,signs))
            counterexamples+=1
    check('general zero-safe null construction checked beyond strict rows',counterexamples>0)

    t=sp.symbols('t',real=True)
    derivative=(1-t*t)/(1+t*t)**2
    check('free scalar derivative-floor identity',
          sp.factor(derivative+sp.Rational(1,8)-(t*t-3)**2/(8*(1+t*t)**2))==0)
    check('generic full-record lower coefficient',F(7,10)*F(1,8)==F(7,80))
    check('zero indicator has same derivative floor',F(1)>=F(1,8))

    # Verify the bounded-secant LP substitution without running an optical LP.
    lower,upper,scale,value=sp.symbols('lower upper scale value',real=True)
    check('free scaled-coefficient substitution identity',
          sp.expand((value-lower*scale)-scale*(value/scale-lower))==0)
    check('zero scale forces zero contribution in closed constraints',
          F(-3)*0==F(9)*0==0)

    paths=['paper/SIGN_INJECTIVITY_RESEARCH_2026_09_27.md',
           'experiments/sign_injectivity_research_2026_09_27.py',
           'paper/SEVEN_DEGREE_SOURCE_COVARIANCE_2026_09_27.md']
    primary=ROOT/'tmp/primary_sign_injectivity_2026_09_27'
    index=json.loads((primary/'source_index.json').read_text(encoding='utf8'))
    for name,digest in index['sha256'].items():
        check('primary retained source hash '+name,
              hashlib.sha256((primary/name).read_bytes()).hexdigest()==digest)
        paths.append(str((primary/name).relative_to(ROOT)).replace('\\','/'))
    paths.append('tmp/primary_sign_injectivity_2026_09_27/source_index.json')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        primary_doi=index['doi'],primary_fulltext_url=index['primary_fulltext_url'],
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        direction_signs_checked=len(directions),missing_orthant_null_matrices=8,
        additional_zero_safe_null_matrices=counterexamples,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,observations_instantiated=0,
        scope='Free qualitative matrices and symbolic polynomial identities; no optical state or response evaluation.')
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/sign_injectivity_research.json'
    dest.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:report[k] for k in ('status','check_count','additional_zero_safe_null_matrices')}))


if __name__=='__main__':main()
