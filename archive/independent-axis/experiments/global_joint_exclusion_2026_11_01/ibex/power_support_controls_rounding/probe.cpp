#define main archived_power_cover_main
#include "../shared_power_lp_cover.cpp"
#undef main
int main(int argc,char**argv){
 std::ifstream in(argv[1]);int count;in>>count;PowerProjection power;
 for(int k=0;k<count;k++){
  int orientation;in>>orientation;IntervalVector box(5);Vector c(5),weights(9);Matrix A(9,5);IntervalVector ranges(9);
  for(int j=0;j<5;j++){double lo=number(in),hi=number(in);box[j]=Interval(lo,hi);}
  for(int j=0;j<5;j++)c[j]=number(in);
  for(int i=0;i<9;i++){for(int j=0;j<5;j++)A[i][j]=number(in);weights[i]=number(in);double lo=number(in),hi=number(in);ranges[i]=Interval(lo,hi);}
  std::cout<<std::hexfloat<<power.support(c,weights,A,ranges,box,orientation)<<"\n";
 }
 return 0;
}
