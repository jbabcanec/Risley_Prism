"""Observation-driven, bounded practical full-vector inverse attempt.

Reads ONLY a scan JSON and (optionally) its data-only matrix-pencil analysis.
No truth, prescribed local box, witness, projection, or earlier solver imported.
The ray map is the exact finite-angle model in full18/REPORT.md sections 1-2.
Computation is ordinary floating point, not a global or interval certificate.
"""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
import hashlib
import itertools
import json
import time
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, lsq_linear, minimize, LinearConstraint

OPTICAL_NAMES = ['N1','N2','N3','a1','a2','a3','phi1','phi2','phi3',
                 'n1','n2','n3','beta_x','beta_y']
GEOMETRY_NAMES = ['b_x','b_y','g','d']
LO = np.array([-3.5]*3 + [-18.]*6 + [1.3]*3 + [-25.]*2)
HI = np.array([3.5]*3 + [18.]*6 + [1.8]*3 + [25.]*2)
GLO = np.array([-5.,-5.,2.,50.])
GHI = np.array([5.,5.,15.,200.])
GSCALE = GHI-GLO
GMID = (GHI+GLO)/2
SCALE = HI-LO

def read_scan(path):
    raw = path.read_bytes()
    data = json.loads(raw)
    times = np.array([float(Fraction(s['time_exact'])) for s in data['samples']])
    xy = np.array([[float(s['x']),float(s['y'])] for s in data['samples']])
    error = float(Fraction(data['observation_error_per_coordinate_exact']))
    return times, xy, error, hashlib.sha256(raw).hexdigest()

def pencil_proposal(times, xy):
    """Three largest non-DC signed complex modes of a rank-32 pencil.

    The non-DC threshold is one tenth of inverse record span, not a speed bound.
    No assertion that a spectral mode is an actual rotor frequency is made.
    """
    z = xy[:,0] + 1j*xy[:,1]
    m = len(z)//2
    H0 = np.array([z[j:j+m] for j in range(m)])
    H1 = np.array([z[j+1:j+m+1] for j in range(m)])
    U,s,Vh = np.linalg.svd(H0, full_matrices=False)
    rank = min(32,m-1)
    roots = np.linalg.eigvals((U[:,:rank].conj().T @ H1 @ Vh[:rank].conj().T)/s[:rank][None,:])
    frequencies = np.angle(roots)/(2*np.pi*(times[1]-times[0]))
    E = np.exp(2j*np.pi*times[:,None]*frequencies)
    coef = np.linalg.lstsq(E,z,rcond=None)[0]
    order = sorted(range(rank),key=lambda j:-abs(coef[j]))
    min_frequency = 0.1/(times[-1]-times[0])
    chosen = [j for j in order if min_frequency < abs(frequencies[j]) < 3.5][:3]
    dc_index = min(range(rank),key=lambda j:abs(frequencies[j]))
    return frequencies[chosen], coef[chosen], coef[dc_index], {
        'method':'rank-32 raw-complex Hankel pencil; largest three non-DC in-prior modes',
        'proposal_only':True, 'non_dc_selection_threshold_Hz':min_frequency,
        'selected_frequencies_Hz':frequencies[chosen].tolist(),
        'selected_amplitudes_real':coef[chosen].real.tolist(),
        'selected_amplitudes_imag':coef[chosen].imag.tolist(),
        'dc_coefficient':[float(coef[dc_index].real),float(coef[dc_index].imag)]}

def affine_ray(optics, times):
    """Return B,c with F=B[b_x,b_y,g,d]+c; and affine traversal rows.

    q is the external transverse unit-direction component, H the glass
    axial optical momentum. R is the exit normal component before division
    by sqrt(1+|m|^2). Clipping is solely a search continuation; physical
    acceptance requires the original radicands and every guard positive.
    """
    count = len(times)
    speed,wedge,phase,index,beam = (optics[:3],optics[3:6],optics[6:9],
                                   optics[9:12],optics[12:14])
    slope = np.tan(np.deg2rad(beam))
    q = np.broadcast_to(slope/np.sqrt(1+slope@slope),(count,2)).copy()
    B = np.zeros((count,2,4)); B[:,0,0]=1; B[:,1,1]=1
    c = np.broadcast_to(6*slope,(count,2)).copy()
    guard_const=[]; guard_coeff=[]; optical_guards=[]
    for j in range(3):
        angle = 2*np.pi*speed[j]*times + np.deg2rad(phase[j])
        m = np.tan(np.deg2rad(wedge[j]))*np.stack([np.cos(angle),np.sin(angle)],axis=1)
        H = np.sqrt(index[j]**2 - np.sum(q*q,axis=1))
        P = H - np.sum(m*q,axis=1)
        D = 1 + np.sum(m*m,axis=1)
        discriminant = P*P-D*(index[j]**2-1)
        R = np.sqrt(np.maximum(discriminant,1e-12))
        z_out = (H*D-P+R)/D
        q_out = q+m*((P-R)/D)[:,None]
        optical_guards.extend([discriminant,P,z_out])
        v = q/H[:,None]
        w = q_out/np.maximum(z_out,1e-8)[:,None]
        denom = np.maximum(1-np.sum(m*v,axis=1),1e-8)
        h_c = (3+np.sum(m*c,axis=1))/denom
        h_B = np.einsum('ki,kij->kj',m,B)/denom[:,None]
        # Positive internal axial traversal h, then positive 3+ell-h.
        external_B=-h_B.copy(); external_B[:,2 if j<2 else 3]+=1
        guard_const.extend([h_c,3-h_c]); guard_coeff.extend([h_B,external_B])
        A = np.eye(2)[None,:,:] + (v-w)[:,:,None]*m[:,None,:]/denom[:,None,None]
        B = np.einsum('kij,kjl->kil',A,B)
        c = np.einsum('kij,kj->ki',A,c+3*v)
        B[:,:,2 if j<2 else 3] += w
        q=q_out
    return B.reshape(-1,4),c.ravel(),np.concatenate(guard_coeff),np.concatenate(guard_const),np.concatenate(optical_guards)

def geometry_fit(B,c,L,h,xy):
    """Convex four-variable bounded LS; enforce affine traversal as needed.

    Exact affine elimination refers to the model's exact algebraic identity.
    The linear solve itself uses floating-point arithmetic.
    """
    A=B*GSCALE; rhs=xy.ravel()-c-B@GMID
    u=np.linalg.lstsq(A,rhs,rcond=None)[0]
    if np.any(np.abs(u)>.5):
        u=lsq_linear(A,rhs,bounds=(-.5,.5),method='bvls',tol=1e-11).x
    geometry=GMID+GSCALE*u
    if np.min(L@geometry+h)<=1e-10:
        # Four-dimensional convex QP: original geometry bounds and every
        # sampled traversal guard retained, including during profiling.
        qscale=max(1.,np.linalg.norm(rhs))
        C=L*GSCALE; lower=1e-10-h-L@GMID
        def objective(v):
            r=(A@v-rhs)/qscale
            return .5*(r@r),A.T@r/qscale
        ans=minimize(objective,u,jac=True,method='SLSQP',bounds=[(-.5,.5)]*4,
                     constraints=[LinearConstraint(C,lower,np.inf)],
                     options={'ftol':1e-12,'maxiter':80})
        geometry=GMID+GSCALE*ans.x
    return geometry

class BudgetExceeded(Exception): pass

class Objective:
    def __init__(self,times,xy,budget):
        self.times=times; self.xy=xy; self.start=time.process_time(); self.budget=budget
        self.calls=0; self.best=None
    def evaluate(self,normalized,check_budget=True):
        if check_budget and time.process_time()-self.start>self.budget: raise BudgetExceeded()
        optics=LO+SCALE*normalized
        B,c,L,h,guards=affine_ray(optics,self.times)
        geometry=geometry_fit(B,c,L,h,self.xy)
        residual=B@geometry+c-self.xy.ravel()
        traversal=L@geometry+h
        penalties=np.r_[np.minimum(guards-1e-10,0)*1e3,np.minimum(traversal-1e-10,0)*10]
        value=np.r_[residual,penalties]
        self.calls+=1
        if self.best is None or np.linalg.norm(value)<self.best['norm']:
            self.best={'norm':float(np.linalg.norm(value)),'normalized':normalized.copy(),
                       'optics':optics.copy(),'geometry':geometry.copy(),
                       'max_residual':float(np.max(np.abs(residual))),
                       'rms_residual':float(np.sqrt(np.mean(residual**2))),
                       'minimum_optical_guard':float(guards.min()),
                       'minimum_traversal':float(traversal.min())}
        return value
    def __call__(self,normalized): return self.evaluate(normalized)

def initial_optics(order,freq,coef,dc):
    # Indices, d, g and source are broad-prior midpoints. For a paraxial
    # proposal only, each prism's lever arm is the remaining external path
    # plus glass traversal lengths downstream. All coordinates then move.
    index=np.full(3,1.55)
    d=125.; gap=8.5
    lever=np.array([d+2*gap+6/1.55,d+gap+3/1.55,d])
    selected=np.asarray(order)
    amplitudes=coef[selected]
    phase=np.rad2deg(np.angle(amplitudes))
    sign=np.ones(3)
    for j in range(3):
        if abs(phase[j])>90:
            sign[j]=-1; phase[j]=(phase[j]+180+180)%360-180
    wedge=sign*np.rad2deg(np.abs(amplitudes)/((index-1)*lever))
    beam=np.rad2deg(np.arctan(np.array([dc.real,dc.imag])/(6+9/1.55+2*gap+d)))
    proposal=np.r_[freq[selected],wedge,np.clip(phase,-18,18),index,beam]
    return np.clip(proposal,LO+1e-8,HI-1e-8)

def serialize_best(best):
    return {k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in best.items() if k!='normalized'}

def native_vector(best):
    o=best['optics']; g=best['geometry']
    return list(o[:12])+[float(g[3]),float(g[2])]+list(o[12:14])+list(g[:2])

def run(scan_path,out_path,cpu_seconds):
    cpu_start=time.process_time(); wall_start=time.perf_counter()
    times,xy,error,digest=read_scan(scan_path)
    freq,coef,dc,proposal=pencil_proposal(times,xy)
    report={'input_file':str(scan_path.resolve()),'input_sha256':digest,
            'input_reads':['scan_input.json'],'error_per_coordinate':error,
            'sample_count':len(times),'optical_names':OPTICAL_NAMES,
            'geometry_names':GEOMETRY_NAMES,
            'optical_bounds_passed_native':{'lower':LO.tolist(),'upper':HI.tolist()},
            'optical_bounds_passed_normalized':{'lower':[0.]*14,'upper':[1.]*14},
            'geometry_bounds_passed_native':{'lower':GLO.tolist(),'upper':GHI.tolist()},
            'initialization':{'frequency_and_phase':'observation-only rank-32 complex pencil',
               'indices':[1.55]*3,'screen_distance':125.,'gap':8.5,'source':[0.,0.],
               'wedges':'observed amplitude / ((midpoint index - 1) * midpoint lever arm)',
               'beam':'observed DC / midpoint paraxial axial length, then atan',
               'phase_clipping':'only to original [-18,18] degree prior'},
            'proposal':proposal,'cpu_budget_seconds':cpu_seconds,'assignments':[],
            'method':'14 nonlinear optical variables plus bounded 4-variable exact-affine geometry profile',
            'scope':'bounded local numerical attempts from all six assignments; no global exhaustiveness or uniqueness claim'}
    best_all=None
    # Allocate 78% equally across all six assignments; reserve the rest for
    # polishing the best observation-derived candidate, never a new start.
    branch_budget=.78*max(1.,cpu_seconds-(time.process_time()-cpu_start))/6
    for order in itertools.permutations(range(3)):
        initial=initial_optics(order,freq,coef,dc)
        obj=Objective(times,xy,branch_budget)
        obj.evaluate((initial-LO)/SCALE)
        initial_result=serialize_best(obj.best)
        branch_start=time.process_time()
        try:
            ans=least_squares(obj,(initial-LO)/SCALE,bounds=(np.zeros(14),np.ones(14)),
                jac='3-point',xtol=2e-12,ftol=2e-12,gtol=1e-11,max_nfev=1500)
            status={'termination':'scipy','status':int(ans.status),'message':ans.message,
                    'nfev':int(ans.nfev),'optimality':float(ans.optimality)}
        except BudgetExceeded:
            status={'termination':'CPU budget reached; best evaluated point retained'}
        entry={'physical_assignment':list(order),'initial':initial_result,
               'final':serialize_best(obj.best),'calls':obj.calls,
               'cpu_seconds':time.process_time()-branch_start,**status}
        report['assignments'].append(entry)
        if best_all is None or obj.best['norm']<best_all['norm']: best_all=obj.best
        print(json.dumps({'assignment':list(order),'max_residual':obj.best['max_residual'],
                          'rms':obj.best['rms_residual'],'cpu_seconds':entry['cpu_seconds'],
                          'termination':entry['termination']}),flush=True)
        out_path.write_text(json.dumps(report,indent=2))
    remaining=cpu_seconds-(time.process_time()-cpu_start)
    if remaining>1:
        obj=Objective(times,xy,remaining)
        try:
            ans=least_squares(obj,best_all['normalized'],bounds=(np.zeros(14),np.ones(14)),
                jac='3-point',xtol=3e-14,ftol=3e-14,gtol=3e-13,max_nfev=2500)
            termination=ans.message
        except BudgetExceeded: termination='CPU budget reached; best evaluated point retained'
        if obj.best is not None and obj.best['norm']<best_all['norm']: best_all=obj.best
        report['polish']={'termination':termination,'calls':obj.calls}
    report['candidate']=serialize_best(best_all)
    report['candidate']['native_order_N_a_phi_n_d_g_beta_b']=native_vector(best_all)
    report['candidate']['meets_coordinate_observation_allowance']=bool(best_all['max_residual']<=error and best_all['minimum_optical_guard']>0 and best_all['minimum_traversal']>0)
    report['cpu_seconds']=time.process_time()-cpu_start
    report['wall_seconds']=time.perf_counter()-wall_start
    report['status']='numerical_compatible_candidate' if report['candidate']['meets_coordinate_observation_allowance'] else 'no_compatible_candidate_found_in_budget'
    out_path.write_text(json.dumps(report,indent=2))
    print(json.dumps({'status':report['status'],'candidate':report['candidate'],
                      'cpu_seconds':report['cpu_seconds'],'wall_seconds':report['wall_seconds']}),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scan',type=Path,default=Path(__file__).resolve().parents[1]/'roundtrip_demo'/'scan_input.json')
    parser.add_argument('--output',type=Path,default=Path(__file__).with_name('result.json'))
    parser.add_argument('--cpu-seconds',type=float,default=175.)
    args=parser.parse_args()
    run(args.scan,args.output,args.cpu_seconds)
