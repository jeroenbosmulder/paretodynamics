import numpy as np, random,runpy
m=runpy.run_path('../original-sudoku-module.py')
np.random.seed(0);random.seed(0)
c=m['get_constraints'](3)
p=m['initialize_sudoku'](m['read_sudoku']('../../data/tazuku-01.txt'),c)
w=m['get_weight_matrix'](3)
x=p['values']
T=10.;sig=0;rows=[]
def h(r):
 return -r@np.log(r,where=r>0,out=np.zeros_like(r))
while True:
 E=(x*(w@x)).sum()/2;S=h(x.ravel())
 for i in random.sample(range(81),81):
  if i in p['fixed']: continue
  f=w[i]@x
  y=np.exp(-f/T);y/=y.sum()
  E+=f@(y-x[i]);S+=h(y)-h(x[i]);x[i]=y
  rows.append([T,S,E])
 z=m['saturation_sudoku'](x,3)
 if abs(z-sig)<.001:T*=.999
 if z>.99 or T<.01:break
 sig=z
print(len(rows),rows[-1],m['rounded_sudoku'](x,c)['Energy'])
np.save('replay',rows)
