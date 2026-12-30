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
from scipy.optimize import minimize_scalar
def calc(z,t):
    v=z-k/t
    l=logsumexp(v)
    p=np.exp(v-l)
    e=p@k
    var=p@(k-e)**2
    return np.array([t,l+e/t,e,t**3/var,var/t**3,var/t**2])
def peaks(z):
    out=[]
    for i in [4,5]:
        temps=np.geomspace(.04,100,800)
        vals=np.array([calc(z,t)[i] for t in temps])
        indices=np.where((vals[1:-1]>vals[:-2])&(vals[1:-1]>vals[2:]))[0]+1
        for j in indices:
            t=minimize_scalar(lambda t:-calc(z,t)[i],bounds=(temps[j-1],temps[j+1]),method='bounded',options={'xatol':1e-12}).x
            out.append((i,calc(z,t)))
    return out
(_,ps),(_,pc)=peaks(z)
u=np.unique(np.r_[np.geomspace(.04,100,2000),np.linspace(.35,.55,501),ps[0],pc[0]])
points=np.array([calc(z,t) for t in u])
T,S,E,D,A,C=points.T
np.savetxt('Sudoku-capacities.csv',points,delimiter=',',header='T,S,E,dT_dS,dS_dT,dE_dT',comments='')
x=np.loadtxt('../bmfa/trajectory.csv',delimiter=',',skiprows=1)
ds,de=np.diff(x[:,4:],axis=0).T
valid=abs(ds)>1e-10
measured=np.divide(de,ds,out=np.full_like(ds,np.nan),where=valid)
ink='#183449';green='#007567';red='#c04e14';blue='#225597'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'font.size':11,'pdf.fonttype':42})
fig,axs=plt.subplots(3,1,figsize=(10,12))
fig.subplots_adjust(left=.11,right=.96,bottom=.092,top=.89,hspace=.48)
fig.text(.065,.95,'Sudoku  /  Critical temperature',fontsize=21,weight='bold')
fig.text(.065,.919,'Tazuku 01     •     Wang–Landau equilibrium estimates and a Block MFA trajectory',fontsize=12)
for ax,title in zip(axs,['A    Temperature versus entropy','B    Slope of the equilibrium temperature curve','C    Entropic capacity and heat capacity']):
    ax.set_title(title,loc='left',weight='bold',fontsize=13,pad=10)
    ax.spines[:].set_visible(False)
    ax.grid(color='#e2e8eb')
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
a,b,c=axs
a.scatter(x[1:,4],measured,color='#d08449',s=7,alpha=.6,label='Block MFA measured',rasterized=True)
a.plot(x[1:,4],x[1:,3],color=blue,lw=1.6,label='Block MFA steered')
a.plot(S,T,color=green,lw=2.3,label='Equilibrium')
a.set(xlim=(0,113),ylim=(-.15,1.55),xlabel='Entropy, S (nats)',ylabel='Temperature, T')
a.legend(frameon=False,loc='upper left',ncol=3,fontsize=10)
b.plot(S,D,color=green,lw=2.3)
b.set(xlim=(0,113),ylim=(0,.021),xlabel='Entropy, S (nats)',ylabel='dT / dS')
for ax,y in [(a,ps[0]),(b,ps[3])]:
    ax.axvline(ps[1],ls='--',lw=1,color=ink)
    ax.scatter(ps[1],y,color=ink,s=33,zorder=6)
b.annotate('Minimum at S = 29.33 nats\nT = 0.4193',xy=(ps[1],ps[3]),xytext=(35,.009),arrowprops=dict(arrowstyle='->',color=ink))
c.plot(T,A,color=green,lw=2.4,label='Entropic capacity   dS/dT')
c.plot(T,C,color=red,lw=2.4,label='Heat capacity   dE/dT')
c.set(xlabel='Temperature, T',ylabel='Capacity',xlim=(0,1.15),ylim=(0,470))
for j,p,co,where in [(4,ps,green,(.20,374)),(5,pc,red,(.19,206))]:
    c.scatter(p[0],p[j],color=co,s=35,zorder=6)
    c.annotate(f'T = {p[0]:.4f}',xy=(p[0],p[j]),xytext=where,color=co,arrowprops=dict(arrowstyle='->',color=co))
c.legend(loc='upper right',frameon=False)
fig.text(.07,.033,'Axes are zoomed to show the peaks. Measured temperatures use ΔE/ΔS for block updates with |ΔS| > 10⁻¹⁰.',fontsize=10)
for ext in ('pdf','png'):fig.savefig('Sudoku-critical-temperature.'+ext,dpi=180)
