// Exact integer diagnostics of a retained frequency/sign cube; never excludes.
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
struct Stats{uint64_t count=0,zero=0;std::array<uint64_t,3>near{},zero_or_near{};};
int main(int argc,char**argv){
 if(argc!=2)throw std::runtime_error("cube path");
 std::ifstream in(argv[1],std::ios::binary);uint32_t M,P;in.read((char*)&M,4);in.read((char*)&P,4);
 if(!in||M%2||M<2||M>2048)throw std::runtime_error("cube format");
 size_t n=M/2,W=(M+63)/64;std::vector<uint64_t> cube(size_t(M)*M*W);in.read((char*)cube.data(),cube.size()*8);if(!in)throw std::runtime_error("truncated cube");
 std::vector<unsigned char> close(n*n),touchzero(n);int den[3]={100,20,10};
 for(size_t i=0;i<n;i++){
  int64_t a=-7*int64_t(n)+14*i,b=a+14;touchzero[i]=(a<=0&&b>=0);
  for(size_t j=0;j<n;j++){
   int64_t c=-7*int64_t(n)+14*j,d=c+14;
   for(int t=0;t<3;t++){
    bool diff=(a-d)*den[t]<=2*int64_t(n)&&(b-c)*den[t]>=-2*int64_t(n);
    bool sum=(a+c)*den[t]<=2*int64_t(n)&&(b+d)*den[t]>=-2*int64_t(n);
    if(diff||sum)close[i*n+j]|=1<<t;
   }
  }
 }
 std::array<Stats,8> stats;std::vector<uint64_t> marginals(8*3*n);
 std::vector<unsigned char> projections(8*3*n*n);
 for(size_t i=0;i<M;i++)for(size_t j=0;j<M;j++){
  size_t a=i%n,b=j%n;unsigned pair=close[a*n+b];bool zero=touchzero[a]||touchzero[b];
  for(size_t w=0;w<W;w++){
   uint64_t mask=~cube[(i*M+j)*W+w];if(w+1==W&&M%64)mask&=(uint64_t(1)<<(M%64))-1;
   while(mask){size_t k=w*64+__builtin_ctzll(mask);mask&=mask-1;size_t c=k%n;
    unsigned branch=(i/n)*4+(j/n)*2+k/n;auto &s=stats[branch];s.count++;
    bool z=zero||touchzero[c];s.zero+=z;unsigned near=pair|close[a*n+c]|close[b*n+c];
    for(int t=0;t<3;t++){s.near[t]+=(near>>t)&1;s.zero_or_near[t]+=z||((near>>t)&1);}
    marginals[(branch*3+0)*n+a]++;marginals[(branch*3+1)*n+b]++;marginals[(branch*3+2)*n+c]++;
    projections[(branch*3+0)*n*n+a*n+b]=1;projections[(branch*3+1)*n*n+a*n+c]=1;projections[(branch*3+2)*n*n+b*n+c]=1;
   }
  }
 }
 uint64_t total=0;std::cout<<"{\"bins\":"<<n<<",\"processed_pair_rows\":"<<P<<",\"branches\":[";
 for(int b=0;b<8;b++){
  if(b)std::cout<<',';auto&s=stats[b];total+=s.count;
  std::cout<<"{\"wedge_signs\":["<<((b&4)?1:-1)<<','<<((b&2)?1:-1)<<','<<((b&1)?1:-1)<<"],\"survivors\":"<<s.count
   <<",\"touches_any_zero_speed\":"<<s.zero<<",\"touches_signed_collision\":[";
  for(int t=0;t<3;t++){if(t)std::cout<<',';std::cout<<s.near[t];}std::cout<<"],\"touches_zero_or_collision\":[";
  for(int t=0;t<3;t++){if(t)std::cout<<',';std::cout<<s.zero_or_near[t];}std::cout<<"],\"marginal_survivor_counts\":[";
  for(int d=0;d<3;d++){if(d)std::cout<<',';std::cout<<'[';for(size_t i=0;i<n;i++){if(i)std::cout<<',';std::cout<<marginals[(b*3+d)*n+i];}std::cout<<']';}
  std::cout<<"],\"pair_projection_counts\":[";
  for(int d=0;d<3;d++){if(d)std::cout<<',';uint64_t c=0;for(size_t i=0;i<n*n;i++)c+=projections[(b*3+d)*n*n+i];std::cout<<c;}
  std::cout<<"]}";
 }
 std::cout<<"],\"total_survivors\":"<<total<<",\"collision_thresholds\":[\"1/100\",\"1/20\",\"1/10\"],\"geometry\":\"Closed interval intersection with N_i=0 or |N_i-N_j|<=epsilon or |N_i+N_j|<=epsilon\",\"no_cells_removed\":true}\n";
}
