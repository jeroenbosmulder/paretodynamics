#include <bits/stdc++.h>
using namespace std;
const int B=95;
struct Sudoku {
 int a[81],n[27][10]={},units[81][3],freecell[81],nf=0,E=0;
 int dfs(int budget){
  int i=-1,M=0,minopts=10;
  for(int j=0;j<81;j++)if(!a[j]){
   int m=0;for(int d=1;d<=9;d++)if(cost(j,d)<=budget)m|=1<<d;
   if(!m)return 0;
   if(__builtin_popcount(m)<minopts){i=j;M=m;minopts=__builtin_popcount(m);}
  }
  if(i<0)return 1;
  int solutions=0;
  for(int d=1;d<=9;d++)if(M>>d&1){int de=cost(i,d);a[i]=d;for(auto u:units[i])n[u][d]++;solutions+=dfs(budget-de);for(auto u:units[i])n[u][d]--;a[i]=0;}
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
};
int main(){Sudoku s;for(int e=0;e<=3;e++)cout<<e<<" "<<s.dfs(e)<<endl;}
