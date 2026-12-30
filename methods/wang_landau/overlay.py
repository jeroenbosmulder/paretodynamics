import numpy as np,pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
m=np.load('replay.npy')
b=np.loadtxt('../bmfa/trajectory.csv',delimiter=',',skiprows=1)[1:,3:]
wl=np.loadtxt('Sudoku-capacities.csv',delimiter=',',skiprows=1)
def slopes(x,mean):
 d=pd.DataFrame(x,columns=['T','S','E']).groupby('T')
 q=(d.mean() if mean else d.last()).reset_index().to_numpy()
 t,s,e=np.diff(q,axis=0).T
 return np.c_[q[1:],t/s,s/t,e/t]
mm=slopes(m,True);bb=slopes(b,False)
for v in [mm,bb,wl]:
 print(v[v[:,4].argmax()],v[v[:,5].argmax()],v[:,4:].min(0))
ink='#15334a';orange='#cc500c';blue='#285ab0';green='#00776a'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'font.size':11,'pdf.fonttype':42})
fig,axs=plt.subplots(3,1,figsize=(10,13.2))
fig.subplots_adjust(left=.11,right=.965,bottom=.102,top=.856,hspace=.46)
fig.text(.065,.956,'Sudoku  /  Critical temperature',fontsize=22,weight='bold')
fig.text(.065,.928,'Tazuku 01     •     Cell MFA rerun at cooling factor 0.999     •     Block MFA at 0.9',fontsize=12)
series=[('Cell MFA',mm,m,orange),('Block MFA',bb,b,blue),('Wang–Landau equilibrium',wl,None,green)]
fig.legend(handles=[Line2D([],[],lw=3,color=co,label=name) for name,q,x,co in series],loc='center left',bbox_to_anchor=(.057,.899),ncol=3,frameon=False)
for ax,title in zip(axs,['A    Temperature versus entropy','B    Temperature change per unit of entropy','C    Entropic capacity and heat capacity']):
    ax.set_title(title,loc='left',weight='bold',fontsize=13,pad=10)
    ax.spines[:].set_visible(False)
    ax.grid(color='#e2e8eb')
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
a,d,c=axs
frames=[]
for name,q,x,co in series:
    if x is not None:
        ds,de=np.diff(x[:,1:],axis=0).T
        use=abs(ds)>1e-10
        a.scatter(x[1:,1][use],de[use]/ds[use],color=co,s=3,alpha=.32 if x is m else .48,rasterized=True,edgecolors='none')
        a.plot(x[:,1],x[:,0],color=co,lw=1.6)
    else:a.plot(q[:,1],q[:,0],color=co,lw=2)
    d.plot(q[:,1],q[:,3],color=co,lw=1.8)
    peak=q[q[:,4].argmax()]
    d.scatter(peak[1],peak[3],color=co,s=42,zorder=6)
    c.plot(q[:,0],q[:,4],color=co,lw=2)
    c.plot(q[:,0],q[:,5],color=co,lw=1.8,ls='--')
    c.scatter(peak[0],peak[4],color=co,s=35,zorder=6)
    f=pd.DataFrame(q,columns=['T','S','E','dT_dS','dS_dT','dE_dT'])
    f.insert(0,'method',name);frames.append(f)
pd.concat(frames).to_csv('Sudoku-MFA-comparison.csv',index=False)
a.set(xlim=(0,113),ylim=(-.1,1.35),xlabel='Entropy, S (nats)',ylabel='Temperature, T')
a.text(.024,.88,'Dots show measured ΔE/ΔS.\nMFA lines show steering temperatures.',transform=a.transAxes,va='top',bbox=dict(fc='white',ec='none',alpha=.88))
d.set(xlim=(0,113),ylim=(-.00035,.018),xlabel='Entropy, S (nats)',ylabel='dT / dS')
for (name,q,x,co),pos,label in zip(series,[(.855,1350),(.68,700),(.22,880)],['0.780','0.581–0.646','0.419']):
    peak=q[q[:,4].argmax()]
    c.annotate(label,(peak[0],peak[4]),xytext=pos,ha='center',color=co,weight='bold',arrowprops=dict(arrowstyle='-',color=co))
c.set_yscale('log')
c.set(xlabel='Temperature, T',ylabel='Capacity (log scale)',xlim=(.16,1.15),ylim=(3,6000))
c.legend(handles=[Line2D([],[],color=ink,ls=ls,label=l) for ls,l in [('-','Entropic capacity   dS/dT'),('--','Heat capacity   dE/dT')]],loc="lower center",bbox_to_anchor=(.45,-.04),framealpha=.9,fontsize=10)
fig.text(.06,.046,'Markers indicate the minimum slope and maximum entropic capacity. Block MFA uses coarse temperature\nsteps. Its label gives the interval of the largest response. All panels show selected axis ranges.',fontsize=10)
for ext in ('pdf','png'):fig.savefig('Sudoku-MFA-comparison.'+ext,dpi=190)
