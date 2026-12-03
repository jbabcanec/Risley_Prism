"""Select necessary equations while retaining full-record interval bounds.

Projection only drops equations/auxiliary coordinates. Every full graph
solution therefore maps to a solution of the selected graph. All selected
helper boxes come unchanged from the independently replayed full snapshot.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib
from linear_dual import digest


def project(graph,metadata,operators,mapping,declared,bounds,samples,base_metadata):
    lines=Path(graph).read_text().splitlines();output_lines=[r.split() for r in lines if r.startswith('OUTPUTS ')]
    if len(output_lines)!=1:raise ValueError('One full output list required')
    outputs=list(map(int,output_lines[0][2:]));indices=metadata['indices']
    if len(outputs)!=2*len(indices) or int(output_lines[0][1])!=len(outputs):raise ValueError('Output/sample count differs')
    if len(set(samples))!=len(samples) or any(type(k) is not int or k not in indices for k in samples):raise ValueError('Distinct actual observation indices required')
    output_variables=[mapping[outputs[2*indices.index(k)+axis]] for k in samples for axis in (0,1)]
    bands={declared[j] for j in output_variables}
    roots=set(output_variables)
    # The separate affine-geometry output has the same observation band.
    # Matching an additional necessary band only adds valid constraints.
    roots.update(j for j,b in enumerate(declared) if b is not None and b in bands)
    constant_lines=[r for r in lines if r.startswith('CONSTANTS ')];first=18+int(constant_lines[0].split()[1])
    # Temporal angle-addition identities are redundant exact equations,
    # but they are valuable to the relaxation. Keep both sides' ancestors
    # explicitly, even when the direct observation does not depend on them.
    temporal=[]
    for field in ('rotor_bindings','stage_bindings'):
        for row in base_metadata[field]:
            if row['sample'] in samples:
                for value in row.values():
                    if isinstance(value,str) and value.startswith('e') and value[1:].isdigit():temporal.append(value)
    for name in temporal:roots.add(mapping[first+int(name[1:])])
    names=[r['zero_face_output'] for r in metadata['zero_face_bindings']]+[r['node'] for r in metadata['signed_row_bindings']]
    for name in names:
        if not name.startswith('e'):raise ValueError('Unexpected necessary-output name')
        roots.add(mapping[first+int(name[1:])])
    by_output={op[1]:op for op in operators}
    if len(by_output)!=len(operators):raise ValueError('Duplicate graph output')
    selected=set(range(18));pending=list(roots)
    while pending:
        j=pending.pop()
        if j in selected:continue
        selected.add(j)
        if j in by_output:
            _,_,a,b=by_output[j];pending.append(a)
            if b>=0:pending.append(b)
    # Preserve already available redundant point identities. Their children
    # are all selected, so this cannot introduce an unrelated optical branch.
    for _,out,a,b in operators:
        if bounds[out][0]==bounds[out][1] and a in selected and (b<0 or b in selected):selected.add(out)
    kept=tuple(sorted(selected));renumber={j:i for i,j in enumerate(kept)}
    small=[]
    for kind,out,a,b in operators:
        if out in selected:
            if a not in selected or (b>=0 and b not in selected):raise ValueError('Projection is not ancestor closed')
            small.append([kind,renumber[out],renumber[a],renumber[b] if b>=0 else -1])
    new_bounds=tuple(bounds[j] for j in kept)
    proof=dict(schema='necessary_native_optical_subgraph.v2',temporal_and_stage_identity_ancestors_retained=True,selected_samples=tuple(samples),
        original_indices=kept,original_root_indices=tuple(sorted(roots)),original_variables=len(bounds),variables=len(kept),
        original_operators=len(operators),operators=len(small),original18_native_inputs_retained=True,
        full_record_snapshot_bounds_retained_without_change=True,dropped_constraints_never_used_as_exclusions=True,
        operators_binding=digest(small),bounds_binding=digest(new_bounds),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return small,new_bounds,proof
