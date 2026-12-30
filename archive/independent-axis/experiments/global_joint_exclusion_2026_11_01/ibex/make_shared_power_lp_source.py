"""Add five shared screen-power variables to the inherited native contractor.

The LP supplies arbitrary floating point dual weights only. Every used
objective bound is reconstructed with outward interval arithmetic over all
linear rows and the finite helper box; neither optimality nor feasibility
status is trusted. The rows themselves are necessary interval projections
of exact shared optical identities. No native prior is changed.
"""
from pathlib import Path
import hashlib
import make_retained_union_temporal_source as previous
HERE=Path(__file__).resolve().parent

CLASS=r'''
struct PowerPort {int axis,y,v,upstream,weighted;int rotor[3],delta[3];};
class PowerProjection {
public:
  int shared[5];std::vector<PowerPort> ports;
  unsigned long long calls=0,solves=0,verified_updates=0,verified_empty=0;
  bool read(const char* path,const std::vector<int>& mapping){
    std::ifstream in(path);std::string tag;int count;in>>tag>>count;
    if(tag!="RISLEY_SHARED_POWER_V1"||count!=400)return false;
    auto read_id=[&](){int original;in>>original;if(!in||original<0||original>=(int)mapping.size())throw std::runtime_error("Invalid power binding");return mapping[original];};
    for(int j=0;j<5;j++)shared[j]=read_id();
    for(int k=0;k<count;k++){
      PowerPort p;in>>p.axis;if(p.axis<0||p.axis>1)return false;
      p.y=read_id();p.v=read_id();p.upstream=read_id();p.weighted=read_id();
      for(int j=0;j<3;j++){p.rotor[j]=read_id();p.delta[j]=read_id();}ports.push_back(p);
    }
    return bool(in)&&!(in>>tag);
  }
  // For any row weights y, c*x >= inf((c-A^T*y)*X + sum support_lower(y_i,[l_i,u_i])).
  // Invalid numerical weights are simply set to zero. This remains a valid weak dual.
  double support(const Vector& c,const Vector& weights,const Matrix& A,const IntervalVector& ranges,const IntervalVector& box,int orientation=1){
    if(weights.size()!=A.nb_rows()||ranges.size()!=A.nb_rows())return -std::numeric_limits<double>::infinity();
    IntervalVector residual(5);for(int j=0;j<5;j++)residual[j]=Interval(c[j]);Interval value(0);
    for(int i=0;i<A.nb_rows();i++){
      double y=orientation*weights[i];if(!std::isfinite(y)||y==0)continue;
      double endpoint=y>0?ranges[i].lb():ranges[i].ub();if(!std::isfinite(endpoint))continue;
      value+=Interval(y)*Interval(endpoint);
      for(int j=0;j<5;j++)residual[j]-=Interval(y)*Interval(A[i][j]);
    }
    for(int j=0;j<5;j++)value+=residual[j]*box[j];return value.lb();
  }
  bool contract(std::vector<Interval>& values){
    calls++;IntervalVector box(5);int signs[3];
    for(int j=0;j<5;j++){box[j]=values[shared[j]];if(box[j].is_empty())return false;if(!std::isfinite(box[j].lb())||!std::isfinite(box[j].ub()))return true;}
    for(int j=0;j<3;j++){if(box[j].lb()>=0)signs[j]=1;else if(box[j].ub()<=0)signs[j]=-1;else return true;}
    LPSolver solver(5,2000,1.,1e-9);solver.set_sense(LPSolver::MINIMIZE);solver.set_bounds(box);
    for(const auto& p:ports){
      Interval lhs=values[p.y]*values[p.v]-values[p.upstream];lhs&=values[p.weighted];
      if(lhs.is_empty()){verified_empty++;return false;}
      Vector lower(5,0.),upper(5,0.);lower[3+p.axis]=1;upper[3+p.axis]=-1;
      for(int j=0;j<3;j++){
        Interval coefficient=values[p.rotor[j]]*(Interval(1)+values[p.delta[j]]);
        lower[j]=signs[j]>0?coefficient.lb():coefficient.ub();
        upper[j]=-(signs[j]>0?coefficient.ub():coefficient.lb());
      }
      solver.add_constraint(lower,LEQ,lhs.ub());solver.add_constraint(upper,LEQ,-lhs.lb());
    }
    Matrix A=solver.get_rows();IntervalVector ranges=solver.get_lhs_rhs();
    // Rows and original box stay fixed throughout this call. Later improvements
    // only intersect helpers; all dual bounds are valid over the original box.
    for(int j=0;j<5;j++)for(int sign:{1,-1}){
      Vector c(5,0.);c[j]=sign;solver.set_obj(c);solves++;
      auto status=solver.solve();
      if(status==LPSolver::OPTIMAL){
        double lo=support(c,solver.get_dual_sol(),A,ranges,box);
        if(!std::isfinite(lo))continue;
        Interval before=values[shared[j]];
        values[shared[j]]&=sign>0?Interval(lo,std::numeric_limits<double>::infinity()):Interval(-std::numeric_limits<double>::infinity(),-lo);
        if(values[shared[j]].is_empty()){verified_empty++;return false;}
        if(values[shared[j]]!=before)verified_updates++;
      }else if(status==LPSolver::INFEASIBLE){
        Vector zero(5,0.);Vector weights=solver.get_infeasible_dir();
        if(support(zero,weights,A,ranges,box)>0||support(zero,weights,A,ranges,box,-1)>0){verified_empty++;return false;}
        break;
      }
    }
    return true;
  }
};
'''


def make():
    source=previous.make()
    source=source.replace('#include "ibex_Interval.h"','#include "ibex_Interval.h"\n#include "ibex_LPSolver.h"\n#include <limits>')
    source=source.replace('int main(int argc,char**argv){',CLASS+'\nint main(int argc,char**argv){')
    source=source.replace('  auto propagate=[&]',
        '  if(argc<14)return 48;PowerProjection power;if(!power.read(argv[13],mapping))return 49;\n  auto propagate=[&]')
    source=source.replace('      for(int j=0;j<18;j++)box[j]&=values[j];',
        '      if(!power.contract(values)){box.set_empty();return false;}\n      if(!graph.contract_values(values,slices)){box.set_empty();return false;}\n      for(int j=0;j<18;j++)box[j]&=values[j];')
    source=source.replace('<<",\\\"visit_cap_hits\\\":"<<graph.cap_hits',
        '<<",\\\"power_lp_calls\\\":"<<power.calls<<",\\\"power_lp_solves\\\":"<<power.solves<<",\\\"power_verified_updates\\\":"<<power.verified_updates<<",\\\"power_verified_empty\\\":"<<power.verified_empty<<",\\\"visit_cap_hits\\\":"<<graph.cap_hits')
    return source


if __name__=='__main__':
    path=HERE/'shared_power_lp_cover.cpp'
    if path.exists():raise FileExistsError(path)
    path.write_text(make(),encoding='utf8',newline='\n');print(hashlib.sha256(path.read_bytes()).hexdigest())
