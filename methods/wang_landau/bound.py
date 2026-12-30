"""Independent entropy bound from three disjoint-unit partitions."""
from pathlib import Path
import numpy as np
from collections import Counter
from math import comb
from scipy.special import logsumexp
from scipy.optimize import minimize_scalar
root=Path(__file__).resolve().parent
def hist(fixed):
    # Assign the remaining labeled positions digit by digit.
    m=9-fixed
    d={(0,0):1}
    for digit in range(9):
        nxt=Counter()
        for (used,k),mult in d.items():
            for n in range(m-used+1):
                cost=n*(n-1)//2+n*(digit<fixed)
                nxt[used+n,k+cost]+=mult*comb(m-used,n)
        d=nxt
    h=Counter({k:v for (used,k),v in d.items() if used==m})
    assert sum(h.values())==9**m
    return np.array(list(h)),np.log(list(h.values()))
g=np.loadtxt(root/'../../data/tazuku-01.txt',dtype=str)!='.'
units=np.vstack([g,g.T,g.reshape(3,3,3,3).transpose(0,2,1,3).reshape(9,9)])
H=[hist(i) for i in range(10)]
dists=[]
for family in units.reshape(3,9,9):
    c=np.ones(1)
    for n in family.sum(1):
        k,l=H[n]
        c=np.convolve(c,np.bincount(k,weights=np.exp(l)))
    x=np.flatnonzero(c)
    dists.append((x,np.log(c[x])))
def lower(s):
    v=0
    for k,l in dists:
        if s<=l[0]:continue
        def f(b):
            z=l-b*k
            return (z.max()+np.log(np.exp(z-z.max()).sum())-s)/b
        v+=max(0,-minimize_scalar(f,bounds=(1.e-6,50),method='bounded').fun)
    return v
t=np.genfromtxt(root/'Sudoku-front.csv',delimiter=',',skip_header=1)[:,:2]
lb=np.array([lower(s) for s in t[:,0]])
lb[-1]=841/9
print(np.c_[t,lb][::80])
assert np.all(lb<=t[:,1]+1.e-7)
np.savetxt(root/'lower_bound.csv',np.c_[t,lb],delimiter=',',header='S,estimate,lower_bound',comments='')
