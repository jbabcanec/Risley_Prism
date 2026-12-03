"""Bind joint native-prior cuts and root-eliminated glass identities to a graph."""
from fractions import Fraction as F
import hashlib
from pathlib import Path
from joint_axis_bounds import ROOT,replay
from risley_lattice.algebraic_graph import Polynomial as P,Constraint
from risley_lattice.exterior_relaxation import rational_prior_bounds
from risley_lattice.optical_margin_sharpening_2026_09_27 import _recognized_source


def compile_joint_overlay(graph,proof):
    # This requires every equation, variable and guard of the original source.
    _recognized_source(graph)
    certificate=proof['certificate']
    if not replay(certificate):raise ValueError('Joint-bound certificate did not replay')
    for name,digest in proof['source_hashes'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Joint-bound proof source changed: '+name)
    index={name:i for i,name in enumerate(graph.variable_names)}
    variable=lambda name:P.variable(index[name])
    first=F(certificate['first_outgoing_joint_squared_upper'])
    gamma=F(certificate['second_normalized_exit_root_squared_sum_lower'])
    constraints=[]
    for k in range(graph.n_samples):
        ux=variable(f'prism_0_{k}_0_u');uy=variable(f'prism_1_{k}_0_u')
        ex=variable(f'prism_0_{k}_1_E');ey=variable(f'prism_1_{k}_1_E')
        a=variable('a2')
        constraints.extend((
            Constraint(f'joint_{k}:first_direction_energy',first-ux*ux-uy*uy,'ge'),
            Constraint(f'joint_{k}:second_exit_energy',ex*ex+ey*ey-gamma*(1+a*a),'ge')))
        # Eliminate the per-axis glass root B algebraically. Using C=B-t,
        # B²+x²=n² and u²+t²=1 gives f_axis=kappa. Their sum and
        # difference retain the same unknown glass across the two axes.
        for j in range(3):
            values=[]
            for axis in range(2):
                prefix=f'prism_{axis}_{k}_{j}'
                C,t,u=(variable(prefix+suffix) for suffix in ('_C','_t','_u'))
                x=variable(f'beam_X_{axis}' if j==0 else f'prism_{axis}_{k}_{j-1}_u')
                values.append(C*C+2*C*t+x*x-u*u)
            kappa=variable(f'kappa_{j}')
            constraints.extend((
                Constraint(f'joint_{k}_{j}:shared_glass_sum',values[0]+values[1]-2*kappa,'eq'),
                Constraint(f'joint_{k}_{j}:shared_glass_difference',values[0]-values[1],'eq')))
    native_bounds=rational_prior_bounds(80)
    sources=['risley_lattice/reduced_transfer_graph.py','risley_lattice/optical_margin_sharpening_2026_09_27.py',
             'risley_lattice/dyadic_contractors.py','experiments/global_joint_exclusion_2026_11_01/algebra/joint_overlay.py']
    return dict(constraints=constraints,native_outer_bounds=native_bounds,
        binding=dict(model='independent_axis',clock='ideal_k_over_20',original_native_prior=True,
            applies_to_entire_coarse_angular_outer_graph=False,
            original_source_constraints_preserved=True,required_native_angle_bounds_added=True,
            first_direction_squared_upper=str(first),second_exit_pair_factor=str(gamma),
            sample_count=graph.n_samples,added_joint_constraints=len(constraints),
            physical_parameters_fixed=0,all18_native_unknowns_retained=True,
            source_hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources},
            proof_source_hashes=proof['source_hashes']))
