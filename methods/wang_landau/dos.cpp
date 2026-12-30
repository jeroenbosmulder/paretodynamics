#include <bits/stdc++.h>
using namespace std;
const int B=95;
struct Sudoku {
 int a[81],n[27][10]={},units[81][3],freecell[81],nf=0,E=0;
 int dfs(){
  int i=-1,M=0,minopts=10;
  for(int j=0;j<81;j++)if(!a[j]){
   int m=0;for(int d=1;d<=9;d++)if(!cost(j,d))m|=1<<d;
   if(!m)return 0;
   if(__builtin_popcount(m)<minopts){i=j;M=m;minopts=__builtin_popcount(m);}
  }
  if(i<0)return 1;
  int solutions=0;
  for(int d=1;d<=9;d++)if(M>>d&1){a[i]=d;for(auto u:units[i])n[u][d]++;solutions+=dfs();for(auto u:units[i])n[u][d]--;a[i]=0;}
  return solutions;
 }
 int cost(int i,int d){return n[units[i][0]][d]+n[units[i][1]][d]+n[units[i][2]][d];}
 Sudoku(){
  ifstream f("../../data/tazuku-01.txt"); if(!f) throw runtime_error("Run from methods/wang_landau"); char c;
  for(int i=0;i<81;i++){
   units[i][0]=i/9;units[i][1]=9+i%9;units[i][2]=18+i/27*3+i%9/3;
   f>>c;a[i]=c=='.'?0:c-'0';
   if(!a[i])freecell[nf++]=i;else for(int u:units[i])n[u][a[i]]++;
  }
 }
 void run(int seed){
  mt19937 gen(seed);
  auto pick=[&](int size){return int((uint64_t(gen())*size)>>32);};
  for(int j=0;j<nf;j++){
   int i=freecell[j];a[i]=1+pick(9);E+=cost(i,a[i]);for(int u:units[i])n[u][a[i]]++;
  }
  double g[B]={};int hist[B]={};double inc=.02;
  int bin=min(B-1,E);
  ofstream out("run"+to_string(seed)+".txt");
  for(int it=1;it<=220000000;it++){
   int i=freecell[pick(nf)],old=a[i],d=1+(old+pick(8))%9;
   int ee=E+cost(i,d)-cost(i,old)+3;
   int b=min(B-1,ee);
   if(g[bin]>=g[b] || (gen()+.5)/4294967296.<exp(g[bin]-g[b])){
    for(int u:units[i]){n[u][old]--;n[u][d]++;}a[i]=d;E=ee;bin=b;
   }
   hist[bin]++;g[bin]+=inc;
   if(it%100000==0){
    assert(hist[1]==0);int lo=min(hist[0],*min_element(hist+2,hist+B)),tot=accumulate(hist,hist+B,0);
    if(inc>0.0001 && lo>.78*tot/B){inc*=.5;fill(hist,hist+B,0);}
    if(inc<=.0001)inc=double(B)/it;
    if(it%10000000==0){
     out<<setprecision(14)<<it<<" "<<inc;
     g[1]=g[0]-1000;for(double z:g)out<<" "<<z-g[0];
     out<<endl;
    }
   }
  }
 }
};
int main(){
 Sudoku puzzle;cout<<"Exact solutions "<<puzzle.dfs()<<endl;
 #pragma omp parallel for num_threads(4)
 for(int i=0;i<8;i++){auto s=puzzle;s.run(i);}
}
