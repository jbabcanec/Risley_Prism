"""Invertible D -> w=D-E substitution preserving shared Snell cancellation.

This changes no native physical coordinate. Every original constraint is
substituted exactly, and every old D interval remains a slab on E+w.
On the original transmitted branch D>E>=0, R²=1+a², rho=R²(n²-1):
 w²+2Ew=rho, w>=R(n-1)>=n-1, and w²<=rho.
The substitution retains E=0 closure; no division or exceptional branch occurs.
"""
from fractions import Fraction as F
import hashlib
from pathlib import Path
from joint_axis_bounds import ROOT,sqrt_bounds
from risley_lattice.algebraic_graph import Polynomial as P,Constraint
from risley_lattice.exact_prior import ORIGINAL_GLASS_HI,ORIGINAL_GLASS_LO
from risley_lattice.exterior_relaxation import rational_prior_bounds
from risley_lattice.optical_margin_sharpening_2026_09_27 import _recognized_source


def substitute(polynomial,replacements):
    result=P.constant(0)
    for monomial,coefficient in polynomial.terms.items():
        term=P.constant(coefficient)
        for j in monomial:term=term*replacements.get(j,P.variable(j))
        result=result+term
    return result


def transform_normal_gaps(graph,bounds,extra_constraints=()):
    _recognized_source(graph)
    index={name:i for i,name in enumerate(graph.variable_names)}
    names=list(graph.variable_names)
    initial=dict(bounds)
    native=rational_prior_bounds(80)
    amplitude=max(abs(q) for q in native[3])
    global_upper=sqrt_bounds((1+amplitude*amplitude)*(ORIGINAL_GLASS_HI**2-1))[1]
    global_lower=ORIGINAL_GLASS_LO-1
    replacements={};inverse={};ports=[];added=[]
    for axis in range(2):
        for k in range(graph.n_samples):
            for prism in range(3):
                prefix=f'prism_{axis}_{k}_{prism}'
                d,e=index[prefix+'_D'],index[prefix+'_E']
                w=P.variable(d);E=P.variable(e)
                replacements[d]=w+E
                inverse[d]=w-E
                names[d]=prefix+'_normal_gap'
                dlo,dhi=initial[d];elo,ehi=initial[e]
                bounds[d]=(max(global_lower,dlo-ehi),min(global_upper,dhi-elo))
                if bounds[d][0]>bounds[d][1]:raise ArithmeticError('Empty proved normal-gap enclosure')
                n=P.variable(index[f'n{prism+1}']);rho=P.variable(index[f'rho_{prism}'])
                added.extend((
                    Constraint(prefix+':retained_D_lower',w+E-dlo,'ge'),
                    Constraint(prefix+':retained_D_upper',dhi-w-E,'ge'),
                    Constraint(prefix+':glass_normal_gap',w-n+1,'ge'),
                    Constraint(prefix+':normal_gap_square_cap',rho-w*w,'ge')))
                ports.append(dict(axis=axis,sample=k,prism=prism+1,
                    reused_index=d,exit_root_index=e,old_D_interval=initial[d],normal_gap_interval=bounds[d]))
    source=tuple(graph.equalities)+tuple(graph.inequalities)+tuple(extra_constraints)
    rows=[]
    for row in source:
        polynomial=substitute(row.polynomial,replacements)
        # A full exact inverse replay detects an incorrect substitution or
        # accidental dropped term, even when cancellations shorten the row.
        assert substitute(polynomial,inverse).terms==row.polynomial.terms
        assert polynomial.degree<=2
        rows.append(Constraint(row.label,polynomial,row.relation))
    rows.extend(added)
    assert names[:18]==graph.variable_names[:18]
    source_names=(
        'experiments/global_joint_exclusion_2026_11_01/algebra/normal_gap_transform.py',
        'risley_lattice/reduced_transfer_graph.py','risley_lattice/exact_prior.py',
        'paper/PRISM_ELIMINATION.md','paper/RAY_TRANSFER_ELIMINATION.md')
    return dict(variable_names=names,bounds=bounds,constraints=rows,
        binding=dict(invertible_linear_substitution=True,physical_coordinates_unchanged=True,
            all_original_constraints_retained_by_exact_substitution=True,
            source_rows_inverse_replayed=len(source),retained_old_D_slabs=2*len(ports),
            normal_gap_glass_cuts=2*len(ports),variable_count_before=len(names),variable_count_after=len(names),
            global_normal_gap_lower=global_lower,global_normal_gap_upper=global_upper,
            no_critical_or_rank_branch_removed=True,ports=ports,
            native_normalized_formulas=dict(D='c*B-s*x',chi='c*t-s*u',w='D-chi',
                identity='w^2+2*chi*w=n^2-1',lower='w>=n-1',glass_deflection='B-t=c*w'),
            reduced_scaled_formulas=dict(R2='1+a^2',D='Q*B-V*x',E='Q*t-V*u',w='D-E',
                identity='w^2+2*E*w=(1+a^2)*(n^2-1)',lower='w>=R*(n-1)>=n-1',
                glass_deflection='B-t=(Q/R^2)*w'),
            C_ge_n_minus_one_not_valid=True,
            source_hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in source_names}))
