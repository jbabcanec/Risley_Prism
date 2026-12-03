"""Reproduce the fixed-box projection proposal, never a certificate itself.

Run from the repository root, for example:
  python research/full18/continuation_2026_10_12/curvature_certificate/optimize_fixed_box.py --batch a1
  python research/full18/continuation_2026_10_12/curvature_certificate/optimize_fixed_box.py --batch high
  python research/full18/continuation_2026_10_12/curvature_certificate/optimize_fixed_box.py --batch low

The two latter independent batches were used for the remaining 17 rows.
Default --batch all recomputes all 18 rows.  This can take several minutes.
No observations, native radii, center parameters or physical priors change.
The observation allowance is fixed at 1e-8.  All 400 original observations
remain available; a frozen projection can assign zero weight to some rows.

Floating center tensors (including finite-difference derivative proposals)
only choose C.  The separate interval verifier must bound that actual frozen
binary64 C using the exact optics and all original observation constraints.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
import hashlib
import json
import time
import numpy as np
from proposal import ROOT,lp_projection
from optical_float import COORDS,center


BATCHES={
    'a1':[3],
    'high':[16,17,14,6,9,12,15,13],
    'low':[0,1,2,4,5,7,8,10,11],
    'all':list(range(18)),
}


def optimize(batch='all'):
    started=time.perf_counter()
    paths={
        'center_float_and_third_proposal':ROOT/'proposal_lp_third.npz',
        'speed_fourth_proposal':ROOT/'speed_fourth_proposal.npz',
        'full_box_radial_third_enclosure':ROOT/'radial3_optics_enclosures.npz',
    }
    z=np.load(paths['center_float_and_third_proposal'])
    u=np.load(paths['speed_fourth_proposal'])['U_fd']
    r=np.load(paths['full_box_radial_third_enclosure'])
    i,j=np.triu_indices(18)
    # U_fd contains the six quadratic speed Taylor coefficients of D2f.
    # Its diagonal speed coefficients already contain the factor 1/2.
    # Restore the Hessian's off-diagonal multiplicity before taking l1.
    extra=(u[:,i,j,:]*np.where(i==j,1,2)[None,:,None]).reshape(400,-1)
    remainder=np.maximum(abs(r['c3_hess_lo']),abs(r['c3_hess_hi'])).sum((1,2))
    rows=BATCHES[batch]
    output=ROOT/('proposal_remainder3_'+batch+'.npz')
    C=lp_projection(z['J'],z['H'],1e-8,.5,z['T_fd'],extra,
                    third_weight=1/6,extra_weight=1/12,
                    rows=rows,sample_penalty=remainder/20,checkpoint=output)
    components={
        'noise':1e-8*np.abs(C).sum(axis=1),
        'center_second':np.abs(C@z['H'].reshape(400,-1)).sum(axis=1)/2,
        'center_third':np.abs(C@z['T_fd'].reshape(400,-1)).sum(axis=1)/6,
        'speed_fourth_surrogate':np.abs(C@extra).sum(axis=1)/12,
        'radial_third_tail':np.abs(C)@remainder/20,
    }
    summary={
        'scope':'Floating LP design only; verify the frozen matrix separately',
        'batch':batch,'rows':rows,'native_halfwidth':'exact 1/1000',
        'observation_allowance':'exact 1/100000000',
        'objective':'eta*sum(abs(c)) + sum(abs(c*D2f0))/2 + sum(abs(c*D3f0))/6 + speed-D4-surrogate/12 + sum(abs(c)*radial-c3-Hessian-bound)/20',
        'speed_fourth_surrogate_limit':'Omitted other fourth derivatives must be included in final interval verification',
        'components':{k:v.tolist() for k,v in components.items()},
        'objective_rows':sum(components.values()).tolist(),
        'equality_defect_inf':float(np.max(np.sum(abs(C@z['J']-np.eye(18)[rows]),axis=1))),
        'input_sha256':{k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()},
        'source_sha256':hashlib.sha256((ROOT/'optimize_fixed_box.py').read_bytes()).hexdigest(),
        'elapsed_seconds':time.perf_counter()-started,
    }
    output.with_suffix('.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)
    return C,summary


def assemble():
    """Freeze the completed row proposals without changing their entries."""
    paths=[ROOT/'proposal_lp_remainder3_a1.npz',
           ROOT/'proposal_remainder3_high.npz',
           ROOT/'proposal_remainder3_low.npz']
    C=np.empty((18,400));seen=set();provenance=[]
    for path in paths:
        source=np.load(path)
        rows=source['rows'].tolist() if 'rows' in source else [3]
        assert source['C'].shape==(len(rows),400)
        source_hash=hashlib.sha256(path.read_bytes()).hexdigest()
        for index,row in enumerate(rows):
            assert row not in seen
            seen.add(row);C[row]=source['C'][index]
            provenance.append({'row':row,'coordinate':COORDS[row],
                               'source':path.name,'source_row_index':index,
                               'source_sha256':source_hash})
    assert seen==set(range(18)),sorted(seen)
    assert np.all(np.isfinite(C))
    destination=ROOT/'projection_fixed_box.npz'
    # A completed assembly is frozen. Reassembly must be bytewise equal in C.
    if destination.exists():
        assert np.array_equal(np.load(destination)['C'],C),'Refusing to alter frozen C'
    else:
        np.savez_compressed(destination,C=C,center=center(),coordinates=np.array(COORDS))
    summary={
        'scope':'Frozen binary64 matrix; separate outward verification is required',
        'native_halfwidth':'exact 1/1000','observation_allowance':'exact 1/100000000',
        'matrix_shape':[18,400],'sample_order':'sample0.x,sample0.y,...,sample199.x,sample199.y',
        'row_provenance':sorted(provenance,key=lambda r:r['row']),
        'matrix_file_sha256':hashlib.sha256(destination.read_bytes()).hexdigest(),
        'optimizer_source_sha256':hashlib.sha256((ROOT/'optimize_fixed_box.py').read_bytes()).hexdigest(),
        'projection_source_sha256':hashlib.sha256((ROOT/'proposal.py').read_bytes()).hexdigest(),
        'float_optics_source_sha256':hashlib.sha256((ROOT/'optical_float.py').read_bytes()).hexdigest(),
    }
    (ROOT/'projection_assembly.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({'assembled':destination.name,'rows':18,
                      'sha256':summary['matrix_file_sha256']},indent=2),flush=True)
    return C


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--batch',choices=BATCHES,default='all')
    ap.add_argument('--assemble',action='store_true',help='Freeze all 18 completed cached row proposals without rerunning LP')
    args=ap.parse_args()
    if args.assemble:assemble()
    else:optimize(args.batch)
