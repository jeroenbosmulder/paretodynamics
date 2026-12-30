import numpy as np
from scipy.special import logsumexp
from scipy.optimize import brentq
import matplotlib.pyplot as plt
k,z=np.loadtxt('log_counts.csv',delimiter=',',skiprows=1).T
Smax=51*np.log(9)
def point(t):
    v=z-k/t
    l=logsumexp(v)
    e=np.exp(v-l)@k
    return l+e/t,e
def invert(s):
    return brentq(lambda t: point(t)[0]-s,.01,1e5)
T=np.unique(np.r_[np.geomspace(.04,1000,2200),[.5,1,10],list(map(invert,np.r_[np.arange(.25,112.01,.25),112.05]))])
S,E=np.array([point(t) for t in T]).T
assert np.all(np.diff(S)>0)
assert np.allclose(np.gradient(E,S)[(T>.2)&(T<12)],T[(T>.2)&(T<12)],rtol=.0002)
np.savetxt('Sudoku-temperature.csv',np.vstack(([0,0,0],np.c_[S,T,E],[Smax,np.inf,841/9])),delimiter=',',header='Entropy_nats,Equilibrium_temperature,Expected_conflicts',comments='',fmt='%.15g')
ink='#16324a'; color='#007c76'; hilite='#b34a17'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'font.size':11,'pdf.fonttype':42})
fig,(a,b)=plt.subplots(1,2,figsize=(12.8,6))
fig.subplots_adjust(left=.075,right=.965,bottom=.2,top=.76,wspace=.2)
fig.text(.075,.916,'Sudoku  /  Equilibrium temperature as a function of entropy',weight='bold',fontsize=20)
fig.text(.075,.85,'Tazuku 01     •     Positive-temperature branch     •     Estimated from the Wang–Landau density of states',fontsize=12)
for ax,t,title in [(a,10,'Full entropy range'),(b,.5,'Detail at lower temperatures')]:
    ax.set_title(title,loc='left',weight='bold',fontsize=13,pad=12)
    ax.set_xlabel('Entropy, S (nats)')
    ax.set_ylabel('Equilibrium temperature, T')
    ax.spines[:].set_visible(False)
    ax.grid(color='#e2e8eb')
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    ax.plot(np.r_[0,S],np.r_[0,T],lw=2.5,color=color)
    s=point(t)[0]
    ax.plot([0,s,s],[t,t,0],ls=(0,(3,3)),color=hilite,lw=1.5)
    ax.scatter(s,t,s=55,c=hilite,edgecolor='white',zorder=4)
    ax.set_xlim(0,116 if ax==a else 100)
    ax.set_ylim(0,12 if ax==a else 1.1)
    ax.text(s-3,t+(.4 if ax==a else .045),f'S = {s:.2f}   ·   T = {t:g}',ha='right',color=hilite,weight='bold')
a.axvline(Smax,color=ink,ls=':',lw=1.1,zorder=1)
fig.text(.075,.052,'Temperature tends to infinity as entropy approaches 51 ln(9) ≈ 112.058 nats. The dotted line marks this limit.',fontsize=11)
for ext in ('pdf','png'):fig.savefig('Sudoku-temperature.'+ext,dpi=180)
