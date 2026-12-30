import numpy as np
from scipy.special import logsumexp
from scipy.optimize import brentq
import matplotlib.pyplot as plt
from pathlib import Path
root=Path(__file__).resolve().parent
S0=51*np.log(9);E0=841/9
w=np.array([np.loadtxt(root/f'run{i}.txt')[-1,2:] for i in range(8)])
print("raw log counts",logsumexp(w,axis=1))
t,n=np.loadtxt(root/'tail.txt').T
g=np.diff(np.r_[0,np.loadtxt(root/'low.txt')[:,1]])
assert list(g)==[1,0,153,934]
k=np.r_[0,2,3,np.arange(4,94),t[t>=94]]
def fit(v):
    # Split the pooled high-energy bin by its uniform conditional frequencies.
    z=np.r_[np.log(g[g>0]),v[4:94],v[94]+np.log(n[t>=94]/n[t>=94].sum())]
    # Normalize and apply a first-moment correction to the non-exact bins.
    def adjust(a):
        u=z.copy()
        u[3:]+=a*k[3:]
        u[3:]+=S0+np.log1p(-sum(g)*np.exp(-S0))-logsumexp(u[3:])
        return u
    slope=brentq(lambda a:np.exp(adjust(a)-S0)@k-E0,-1.,1.)
    return adjust(slope)
def point(z,b):
    v=z-b*k
    l=logsumexp(v)
    e=np.exp(v-l)@k
    return l+b*e,e
def energy(z,s):
    if s==0:return 0.
    if s>=S0-1e-10:return E0
    return point(z,brentq(lambda b:point(z,b)[0]-s,0,50))[1]
z=fit(w.mean(0))
np.savetxt(root/'log_counts.csv',np.c_[k,z],delimiter=',',header='conflicts,estimated_log_count',comments='')
x=np.r_[np.arange(0,112.05,.25),S0]
y=np.array([energy(z,s) for s in x])
runs=np.array([[energy(fitted,s) for s in x] for fitted in map(fit,w)])
lo,hi=runs.min(0),runs.max(0)
m=np.load(root/'../bmfa/reference.npz')['M']
b=np.loadtxt(root/'../bmfa/trajectory.csv',delimiter=',',skiprows=1)[:,4:]
def at(q,s):
    j=np.where((q[:-1,0]>=s)&(q[1:,0]<=s))[0]
    if not len(j):return np.nan
    i=j[0]
    return np.interp(s,q[i:i+2,0][::-1],q[i:i+2,1][::-1])
me,be=[np.array([at(q,s) for s in x]) for q in (m,b)]
out=np.c_[x,y,lo,hi,be,me]
print(out[::80]);print('max spread',max(hi-lo),'min gap',np.nanmin(be-y))
np.savetxt(root/'Sudoku-front.csv',out,delimiter=',',header='entropy,estimated_min_energy,run_min,run_max,block_mfa,cell_mfa',comments='')
ink='#183449'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'font.size':11,'pdf.fonttype':42})
fig,(l,r)=plt.subplots(1,2,figsize=(13,6.4))
fig.subplots_adjust(left=.066,right=.979,bottom=.2,top=.76,wspace=.22)
fig.text(.065,.918,'Sudoku  /  Estimating the Pareto front from conflict counts',fontsize=20,weight='bold')
fig.text(.065,.853,'Tazuku 01     •     All fillings consistent with the clues     •     Energy minimization and entropy maximization',fontsize=12)
for ax,title in [(l,'Entropy–energy diagram'),(r,'Expected conflicts above the estimated front')]:
    ax.set_title(title,loc='left',weight='bold',fontsize=13,pad=11)
    ax.set_xlabel('Entropy, S (nats)')
    ax.spines[:].set_visible(False)
    ax.grid(color='#e2e8eb')
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    ax.set_xlim(-2,115)
l.set(ylabel='Expected conflicts, E',ylim=(-3,100))
r.set_ylabel('Excess expected conflicts')
for q,v,c,label in [(m,me,'#225590','Cell MFA'),(b,be,'#008174','Block MFA')]:
    l.plot(*q.T,color=c,lw=2,label=label)
    r.plot(x,v-y,color=c,lw=2,label=label)
    r.fill_between(x,v-hi,v-lo,color=c,alpha=.25)
l.plot(x,y,color='#cd490c',lw=2.5,label='Estimated front')
l.scatter([0,S0],[0,E0],color=ink,zorder=3,marker='D')
r.axhline(0,color='#cd490c',lw=1.5)
for ax in (l,r):ax.legend(frameon=False,loc='upper left')
fig.text(.065,.06,'Shading shows the range across eight runs after calibration. It does not account for systematic sampling error.',fontsize=11)
for ext in ('pdf','png'):fig.savefig(root/('Sudoku-front.'+ext),dpi=185)
