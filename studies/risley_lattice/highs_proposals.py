"""Reusable HiGHS basis for exact-verified polynomial LP bound proposals.

The numerical model and basis persist when the objective changes. Approximate
duals are accepted as proposals even at a time limit; the exact verifier's box
correction is the sole acceptance mechanism. No numerical status proves a bound.
"""
import numpy as np
from .poly_dual import verify_bound


class PersistentLP:
    def __init__(self,lp):
        import highspy
        from scipy.sparse import vstack
        self.lp=lp;self.highspy=highspy;self.h=highspy.Highs()
        self.h.setOptionValue('output_flag',False)
        self.h.setOptionValue('threads',1)
        self.h.setOptionValue('random_seed',0)
        self.h.setOptionValue('solver','simplex')
        E,e,U,u=lp.numerical_arrays();A=vstack((E,U),format='csr')
        model=highspy.HighsLp()
        model.num_col_=len(lp.names);model.num_row_=A.shape[0]
        model.col_cost_=np.zeros(len(lp.names))
        model.col_lower_=np.array([float(b[0]) for b in lp.bounds])
        model.col_upper_=np.array([float(b[1]) for b in lp.bounds])
        model.row_lower_=np.concatenate((e,np.full(len(u),-highspy.kHighsInf)))
        model.row_upper_=np.concatenate((e,u))
        model.a_matrix_.format_=highspy.MatrixFormat.kRowwise
        model.a_matrix_.start_=A.indptr
        model.a_matrix_.index_=A.indices
        model.a_matrix_.value_=A.data
        self.h.passModel(model)
        self.eq_count=len(lp.eq_rows);self.ub_count=len(lp.ub_rows);self.objective=None
        self.column_count=len(lp.names)

    def sync_inequalities(self):
        if len(self.lp.names)!=self.column_count or len(self.lp.eq_rows)!=self.eq_count:
            raise ValueError('Initialize after adding variables and equality closure')
        if len(self.lp.ub_rows)<self.ub_count:
            raise ValueError('LP rows must only be appended')
        rows=self.lp.ub_rows[self.ub_count:];rhs=self.lp.ub_rhs[self.ub_count:]
        if not rows:return
        starts=[0];indices=[];values=[]
        for row in rows:
            for j,v in row.items():indices.append(j);values.append(float(v))
            starts.append(len(indices))
        self.h.addRows(len(rows),np.full(len(rows),-self.highspy.kHighsInf),
            np.asarray(rhs,float),len(indices),np.asarray(starts,np.int32),
            np.asarray(indices,np.int32),np.asarray(values,float))
        self.ub_count=len(self.lp.ub_rows)

    def propose_bound(self,index,*,sense='lower',time_limit=3.,include_witness=False):
        if not 0<=index<self.lp.original_variable_count or sense not in ('lower','upper'):
            raise ValueError('Invalid original coordinate objective')
        self.sync_inequalities()
        if self.objective is not None:self.h.changeColCost(self.objective,0.)
        self.h.changeColCost(index,1. if sense=='lower' else -1.)
        self.objective=index
        # The persistent HiGHS clock accumulates across runs. The outer runner
        # also has its own hard wall-clock watchdog, including Python overhead.
        self.h.setOptionValue('time_limit',float(self.h.getRunTime()+time_limit))
        self.h.run()
        info=self.h.getInfo();sol=self.h.getSolution();status=self.h.getModelStatus()
        proposal=dict(success=status==self.highspy.HighsModelStatus.kOptimal,
            status=str(status),message=self.h.modelStatusToString(status),
            numerical_objective=float(info.objective_function_value)*(1 if sense=='lower' else -1),
            simplex_iterations=int(info.simplex_iteration_count),dual_valid=bool(sol.dual_valid),
            primal_valid=bool(sol.value_valid),basis_reused=True)
        dual=np.asarray(sol.row_dual,float)
        if dual.shape!=(self.eq_count+self.ub_count,) or not np.isfinite(dual).all():
            return dict(proposal=proposal,certificate=None)
        eq_mult=dual[:self.eq_count]*(1 if sense=='lower' else -1)
        ub_mult=np.maximum(0.,-dual[self.eq_count:])
        proof=verify_bound({index:1},self.lp.eq_rows,self.lp.eq_rhs,
            self.lp.ub_rows,self.lp.ub_rhs,self.lp.bounds,eq_mult,ub_mult,
            sense=sense,include_witness=include_witness)
        return dict(proposal=proposal,certificate=proof,solution=list(sol.col_value),
            multipliers=dict(equalities=eq_mult.tolist(),inequalities=ub_mult.tolist()))
