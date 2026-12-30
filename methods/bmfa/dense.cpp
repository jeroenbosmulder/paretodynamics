// Dense block kernel. Rows and columns encode the two halves in base 9.
#include <cmath>
#include <vector>
#include <algorithm>
#include <omp.h>
extern "C" void costs(int n,int m,const int* left,const int* right,unsigned char* out){
 #pragma omp parallel for if(n*m>200000)
 for(int i=0;i<n;i++)for(int j=0;j<m;j++){
    int score=0;
    for(int a=0;a<9;a++){
        int x=left[9*i+a]+right[9*j+a];
        for(int b=0;b<a;b++)if(x==left[9*i+b]+right[9*j+b])
            score+=1+(a/3==b/3)+(a%3==b%3);
    }
    out[(long)i*m+j]=score;
 }
}
extern "C" double update(int n,int m,const unsigned char* cost,double* p,
 const double* u,const double* v,double T,double* row,double* col,double* internal){
 // Shift by separate minima for the external fields. If the combined
 // minimum is large relative to T, shift by the true joint minimum instead.
 double lo=0;
 bool direct=T<0.08;
 if(direct){
    lo=1e100;
    #pragma omp parallel for reduction(min:lo) if(n*m>200000)
    for(int i=0;i<n;i++)
      for(int j=0;j<m;j++)lo=std::min(lo,u[i]+v[j]+cost[(long)i*m+j]);
 }
 double q[64];
 for(int k=0;k<64;k++)q[k]=exp(-k/T);
 std::vector<double> a(n),b(m);
 for(int i=0;i<n;i++)a[i]=exp(-u[i]/T);
 for(int j=0;j<m;j++)b[j]=exp(-v[j]/T);
 int threads=omp_get_max_threads();
 std::vector<double> buf((long)threads*m,0.);
 double sum=0,energy=0;
 #pragma omp parallel for reduction(+:sum,energy) if(n*m>200000)
 for(int i=0;i<n;i++){
    double *c=&buf[omp_get_thread_num()*m];
    double r=0,e=0;
    const auto *h=cost+(long)i*m;
    double *w=p+(long)i*m;
    #pragma omp simd reduction(+:r,e)
    for(int j=0;j<m;j++){
        double y=direct?exp(-(u[i]+v[j]+h[j]-lo)/T):a[i]*b[j]*q[h[j]];
        w[j]=y; c[j]+=y; r+=y; e+=h[j]*y;
    }
    row[i]=r; sum+=r; energy+=e;
 }
 *internal=energy/sum;
 for(int j=0;j<m;j++){
    double r=0;
    for(int t=0;t<threads;t++)r+=buf[t*m+j];
    col[j]=r/sum;
 }
 double inv=1/sum;
 #pragma omp parallel for if(n*m>200000)
 for(long k=0;k<(long)n*m;k++)p[k]*=inv;
 for(int i=0;i<n;i++)row[i]*=inv;
 return log(sum)-lo/T;
}
