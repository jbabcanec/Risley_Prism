"""Moving-source Schur geometry; exact generic arithmetic and symbolic source only.

There is deliberately no numerical optical wrapper. A compiled polynomial is
not a rank certificate until its required strict inequalities are proved over
the caller's complete nonlinear region. Zero masses/ranks remain valid branches.
"""
from fractions import Fraction as F
from itertools import combinations

from . import center_expression_arithmetic_2026_09_27 as arithmetic
from . import center_extension_compiler_2026_09_27 as extension
from .affine_corner_minorant_v14_2026_09_27 import _Builder, _digest
from .output_transmission_margins_2026_09_27 import _fingerprint
from .poly_dual import exact_rational

SCHEMA='risley.hardware_weighted_affine_rank.v24'


def _q(x):
    if type(x) is bool:raise ValueError('Boolean rational aliases refused')
    return exact_rational(x)


def _weights(x):
    x=tuple(map(_q,x))
    if len(x)!=2 or min(x)<0 or sum(x)!=1:raise ValueError('Two nonnegative axis weights summing to one required')
    return x


def _scales(x):
    x=tuple(map(_q,x))
    if len(x)!=4 or min(x)<0:raise ValueError('Four nonnegative column scales required')
    return x


def _keys(keys,n):
    if type(n) is not int or n<1:raise ValueError('Original positive sample count required')
    keys=tuple(tuple(x) for x in keys)
    if not keys or len(set(keys))!=len(keys) or any(len(x)!=2 or
        any(type(v) is not int for v in x) or not 0<=x[0]<n or x[1] not in (0,1) for x in keys):
        raise ValueError('Distinct original typed sample/axis keys required')
    return keys


def generic_reduction(matrix,axes,*,axis_weights=(F(1,2),F(1,2)),column_scales=(1,1,1,1)):
    """Exact arithmetic on unrelated rational systems, with no optical provenance."""
    A=tuple(tuple(map(_q,row)) for row in matrix);axes=tuple(axes)
    weights=_weights(axis_weights);scales=_scales(column_scales)
    if not A or len(A)!=len(axes) or any(len(row)!=4 for row in A) or any(type(a) is not int or a not in (0,1) for a in axes):
        raise ValueError('Four columns and exact axis labels required')
    if any(row[3-axis]!=0 for row,axis in zip(A,axes)):raise ValueError('Opposite-axis source column must vanish')
    A=tuple(tuple(x*s for x,s in zip(row,scales)) for row in A)
    masses=[];moments=[];raw=[];edges=[]
    for axis in range(2):
        ids=tuple(i for i,a in enumerate(axes) if a==axis);w=weights[axis]
        mass=sum((w*A[i][2+axis]**2 for i in ids),F(0))
        m=tuple(sum((w*A[i][2+axis]*A[i][j] for i in ids),F(0)) for j in range(2))
        R=tuple(tuple(sum((w*A[i][j]*A[i][k] for i in ids),F(0)) for k in range(2)) for j in range(2))
        masses.append(mass);moments.append(m);raw.append(R)
        if mass:
            for i,j in combinations(ids,2):
                v=tuple(A[i][2+axis]*A[j][k]-A[j][2+axis]*A[i][k] for k in range(2))
                edges.append(dict(axis=axis,rows=(i,j),vector=v,weight=w*w/mass))
    H=tuple(tuple(sum((raw[a][j][k]-(moments[a][j]*moments[a][k]/masses[a] if masses[a] else 0)
                      for a in range(2)),F(0)) for k in range(2)) for j in range(2))
    det=H[0][0]*H[1][1]-H[0][1]**2;trace=H[0][0]+H[1][1]
    rank=2 if det>0 else 1 if trace>0 else 0
    full_rank=all(s>0 for s in masses) and rank==2
    floor=F(0)
    if full_rank:
        h=det/trace;e=sum(abs(moments[a][j]/masses[a]) for a in range(2) for j in range(2))
        floor=min(h,*masses)/(1+e)**2
    return dict(schema=SCHEMA+'.generic',matrix=A,axes=axes,axis_weights=weights,column_scales=scales,
        source_masses=tuple(masses),source_moments=tuple(moments),axis_raw_grams=tuple(raw),
        geometry_schur=H,geometry_determinant=det,geometry_rank=rank,
        total_rank=sum(s>0 for s in masses)+rank,edges=tuple(edges),
        full_rank=full_rank,full_gram_floor=floor,source_binding_verified=False,
        physical_existence_proved=False,full18_recovery_proved=False)


def verify_generic_reduction(matrix,axes,proof,*,axis_weights=(F(1,2),F(1,2)),column_scales=(1,1,1,1)):
    try:
        fresh=generic_reduction(matrix,axes,axis_weights=axis_weights,column_scales=column_scales)
        return fresh==proof and _digest(fresh)==_digest(proof)
    except (ValueError,TypeError,KeyError,IndexError,ArithmeticError,AttributeError):return False


def generic_source_profile(matrix,axes,rhs,geometry,source_box=((-5,5),(-5,5)),*,axis_weights=(F(1,2),F(1,2))):
    """Exact bounded-source partial profile at a GENERIC two-coordinate point.

    rhs means y-beta. Neither geometry nor rhs is an optical input here.
    Source masses zero leave the corresponding source arbitrary; no division.
    """
    reduction=generic_reduction(matrix,axes,axis_weights=axis_weights)
    A=reduction['matrix'];axes=reduction['axes'];weights=reduction['axis_weights']
    rhs=tuple(map(_q,rhs));u=tuple(map(_q,geometry));box=tuple(tuple(map(_q,p)) for p in source_box)
    if len(rhs)!=len(A) or len(u)!=2 or len(box)!=2 or any(len(p)!=2 or p[0]>p[1] for p in box):
        raise ValueError('Complete generic RHS, geometry and two ordered source intervals required')
    values=[];faces=[];mass_terms=[]
    for axis in range(2):
        S=reduction['source_masses'][axis]
        t=sum((weights[axis]*row[2+axis]*(y-row[0]*u[0]-row[1]*u[1])
               for row,y,a in zip(A,rhs,axes) if a==axis),F(0))
        lo,hi=box[axis]
        if S==0:p=lo;face='unidentified'
        else:
            p=min(hi,max(lo,t/S))
            face='lower' if t<S*lo else 'upper' if t>S*hi else 'free'
        values.append(p);faces.append(face);mass_terms.append(t)
    residuals=tuple(row[0]*u[0]+row[1]*u[1]+row[2+a]*values[a]-y for row,a,y in zip(A,axes,rhs))
    energies=tuple(sum((r*r for r,a in zip(residuals,axes) if a==axis),F(0)) for axis in range(2))
    H=reduction['geometry_schur']
    face_gram=tuple(tuple(H[j][k]+sum((reduction['source_moments'][a][j]*reduction['source_moments'][a][k]/reduction['source_masses'][a]
                       for a in range(2) if faces[a] in ('lower','upper')),F(0)) for k in range(2)) for j in range(2))
    return dict(source_values=tuple(values),source_faces=tuple(faces),source_linear_terms=tuple(mass_terms),
        residuals=residuals,axis_energies=energies,weighted_energy=sum(w*e for w,e in zip(weights,energies)),
        face_geometry_gram=face_gram,source_binding_verified=False,physical_existence_proved=False)


def compile_rank_program(source,row_outputs,row_keys,*,sample_count,axis_weights=(F(1,2),F(1,2)),
                         column_scales=(1,1,1,1),max_nodes=300000):
    """Polynomial rank quantities; preserve every original domain node."""
    fail=dict(schema=SCHEMA+'.program',status='unresolved',reason=None,source_binding_verified=False,
              rank_proved=False,physical_existence_proved=False)
    try:
        if type(max_nodes) is not int or max_nodes<0:raise ValueError('Nonnegative node cap required')
        source=arithmetic._normalize_dag(source);keys=_keys(row_keys,sample_count)
        rows=tuple(tuple(r) for r in row_outputs);weights=_weights(axis_weights);scales=_scales(column_scales)
        outs=dict(source.outputs)
        if len(rows)!=len(keys) or any(len(r)!=4 or any(type(n) is not str or n not in outs for n in r) for r in rows):
            raise ValueError('Four actual named coefficient outputs per row required')
        for row,key in zip(rows,keys):
            zero=source.nodes[outs[row[3-key[1]]]]
            if zero.op!='constant' or zero.value!=0:raise ValueError('Structural opposite-axis zero source required')
        b=_Builder(source,max_nodes);zero=b.constant(0)
        A=tuple(tuple(arithmetic.Expr(b,outs[n])*scale for n,scale in zip(row,scales)) for row in rows)
        S=[];m=[];R=[];E=[]
        for axis in range(2):
            ids=tuple(i for i,key in enumerate(keys) if key[1]==axis);w=weights[axis]
            ss=sum((w*A[i][2+axis].square() for i in ids),zero)
            mm=tuple(sum((w*A[i][2+axis]*A[i][j] for i in ids),zero) for j in range(2))
            rr=tuple(tuple(sum((w*A[i][j]*A[i][k] for i in ids),zero) for k in range(2)) for j in range(2))
            ee=tuple(tuple(ss*rr[j][k]-mm[j]*mm[k] for k in range(2)) for j in range(2))
            S.append(ss);m.append(mm);R.append(rr);E.append(ee)
        Q=tuple(tuple(S[1]*E[0][j][k]+S[0]*E[1][j][k] for k in range(2)) for j in range(2))
        outputs={name:arithmetic.Expr(b,i) for name,i in source.outputs}
        added={SCHEMA+':Sx':S[0],SCHEMA+':Sy':S[1],SCHEMA+':Q11':Q[0][0],SCHEMA+':Q12':Q[0][1],
               SCHEMA+':Q22':Q[1][1],SCHEMA+':detQ':Q[0][0]*Q[1][1]-Q[0][1].square()}
        for axis in range(2):
            for j in range(2):added[SCHEMA+':m'+str(axis)+str(j)]=m[axis][j]
        if set(added)&set(outputs):raise ValueError('Reserved output name collision')
        outputs.update(added);dag=b.freeze(outputs)
        context=dict(row_outputs=rows,row_keys=keys,sample_count=sample_count,axis_weights=weights,column_scales=scales,
            source_fingerprint=arithmetic.dag_fingerprint(source),original_prefix_nodes=len(source.nodes),
            new_output_names=tuple(added),no_new_divisions=True,zero_masses_retained=True,
            full_rank_requires='Sx>0 and Sy>0 and detQ>0 on the complete declared region',
            source_binding_verified=False,rank_proved=False,physical_existence_proved=False)
        return dict(fail,status='ready',dag=dag,context=context,settings=dict(max_nodes=max_nodes),fingerprint=_digest(context))
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError) as error:
        fail['reason']=str(error);return fail


def verify_rank_program(source,program,row_outputs,row_keys,*,sample_count,axis_weights=(F(1,2),F(1,2)),column_scales=(1,1,1,1)):
    try:
        fresh=compile_rank_program(source,row_outputs,row_keys,sample_count=sample_count,axis_weights=axis_weights,
                                   column_scales=column_scales,**program['settings'])
        return fresh['status']=='ready' and fresh==program and _digest(fresh)==_digest(program)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False


def compile_optical_rank(graph,*,row_keys=None,data_radius=None,axis_weights=(F(1,2),F(1,2)),
                         column_scales=(1,1,1,1),max_nodes=300000):
    """Actual-source SYMBOLIC compilation; no data, point, or physical rank claim."""
    fail=dict(schema=SCHEMA+'.optical',status='unresolved',reason=None,rank_proved=False,
              physical_existence_proved=False,actual_optical_exclusion_proved=False,full18_recovery_proved=False)
    try:
        source=extension.compile_center_extension(graph,row_keys=row_keys,data_radius=data_radius,max_nodes=max_nodes)
        if source['status']!='ready':raise ValueError(source['reason'])
        d=source['declaration'];rows=tuple(r['matrix'] for r in d['row_bindings'])
        program=compile_rank_program(source['dag'],rows,d['row_keys'],sample_count=d['sample_count'],
                    axis_weights=axis_weights,column_scales=column_scales,max_nodes=max_nodes)
        if program['status']!='ready':raise ValueError(program['reason'])
        declaration=dict(source_fingerprint=d['source_fingerprint'],row_bindings=d['row_bindings'],row_keys=d['row_keys'],
            sample_count=d['sample_count'],rational_sample_step=d['rational_sample_step'],input_names=d['input_names'],
            input_bounds=d['input_bounds'],nonlinear_indices=d['nonlinear_indices'],affine_indices=d['affine_indices'],
            affine_bounds=d['affine_bounds'],source_affine_bounds=d['source_affine_bounds'],
            source_agreement_scope=d['agreement_scope'],required_root_margins=d['required_normalized_root_margins'],
            data_radius=d['data_radius'],axis_weights=_weights(axis_weights),column_scales=_scales(column_scales),
            all18_parameters_retained=True,full_native_affine_box_retained=True,
            source_extra_constraints_retained_for_exclusion=True,source_binding_verified=True,
            data_cap_verified=False,rank_proved=False,physical_existence_proved=False)
        if _fingerprint(graph)!=d['source_fingerprint']:raise ValueError('Source graph changed during compilation')
        return dict(fail,status='ready',source=source,program=program,declaration=declaration,
                    settings=dict(max_nodes=max_nodes),fingerprint=_digest(declaration))
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError) as error:
        fail['reason']=str(error);return fail


def verify_optical_rank(graph,compiled,*,row_keys=None,data_radius=None,axis_weights=(F(1,2),F(1,2)),column_scales=(1,1,1,1)):
    try:
        fresh=compile_optical_rank(graph,row_keys=row_keys,data_radius=data_radius,axis_weights=axis_weights,
                                  column_scales=column_scales,**compiled['settings'])
        return fresh['status']=='ready' and fresh==compiled and _digest(fresh)==_digest(compiled)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False
