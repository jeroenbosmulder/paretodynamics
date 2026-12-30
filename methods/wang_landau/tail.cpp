#include <bits/stdc++.h>
using namespace std;
int main(){
 mt19937 gen(2026); int grid[81],u[81][3],h[1000]={};char c;ifstream f("../../data/tazuku-01.txt"); if(!f) throw runtime_error("Run from methods/wang_landau");
 for(int i=0;i<81;i++){
  f>>c;grid[i]=c=='.'?0:c-'0';u[i][0]=i/9;u[i][1]=9+i%9;u[i][2]=18+i/27*3+i%9/3;
 }
 for(int t=0;t<5000000;t++){
  unsigned char n[27][10]={};int e=0;
  for(int i=0;i<81;i++){
   int d=grid[i]?grid[i]:uniform_int_distribution<int>(1,9)(gen);
   for(int j:u[i])e+=n[j][d]++;
  }h[e]++;
 }
 for(int i=0;i<1000;i++)if(h[i])cout<<i<<" "<<h[i]<<'\n';
}
