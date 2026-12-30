from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parent
m=np.load(root/'reference.npz')['M']
a=np.load(root/'b50000-0.npz')['trace'][:,2:4]
tr=np.loadtxt(root/'trajectory.csv',delimiter=',',skiprows=1)
b=tr[:,4:6]
def at(q,s):
    j=np.where((q[:-1,0]>=s)&(q[1:,0]<=s))[0][0]
    return np.interp(s,q[j:j+2,0][::-1],q[j:j+2,1][::-1])
xx=np.arange(3,111,.25)
mm,aa,bb=[np.array([at(q,s) if s<=q[0,0] else np.nan for s in xx]) for q in (m,a,b)]
np.savetxt(root/'comparison.csv',np.c_[xx,mm,aa,bb],header='S,MFA,Block-SA-50000,Block-MFA',delimiter=',',comments='')
print('S, MFA, SA, BMFA, reduction (%)')
for s in (10,20,40,60,70,80,90,100):
 i=np.searchsorted(xx,s)
 print(s,mm[i],aa[i],bb[i],100*(1-bb[i]/mm[i]))
ink='#17344b'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'font.size':11,'pdf.fonttype':42})
fig,(l,r)=plt.subplots(1,2,figsize=(13,6.6))
fig.subplots_adjust(left=.066,right=.979,bottom=.2,top=.76,wspace=.22)
fig.text(.065,.918,'Sudoku  /  Block mean field annealing without sampling',fontsize=20,weight='bold')
fig.text(.065,.855,'Tazuku 01     •     Nine independent blocks     •     45,356,193 weighted fillings across the nine blocks',fontsize=12)
for ax,title in [(l,'Entropy–energy diagram'),(r,'Expected conflicts saved relative to cell MFA')]:
    ax.set_title(title,loc='left',weight='bold',fontsize=13,pad=11)
    ax.set_xlabel('Entropy, S (nats)')
    ax.spines[:].set_visible(False)
    ax.grid(color='#e2e8eb')
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
l.set(ylabel='Expected conflicts, E',xlim=(-2,117),ylim=(-3,100))
l.plot(*m.T,lw=2,label='Cell MFA',color='#1c578e')
l.scatter(*b[0],marker='D',color=ink,zorder=6)
l.text(109,95,'Uniform',ha='right',fontsize=10)
l.scatter(*a[0],color='#b85d19',s=30,zorder=5)
r.axhline(0,color=ink,lw=1)
r.set(ylabel='Cell MFA energy minus block energy',xlim=(0,112))
for q,y,label,c in [(a,aa,'Block SA (50,000)','#b85d19'),(b,bb,'Block MFA','#008174')]:
    l.plot(*q.T,color=c,lw=2,label=label)
    r.plot(xx,mm-y,color=c,label=label,lw=2)
l.legend(loc='lower right',frameon=False)
r.legend(loc='upper left',frameon=False)
fig.text(.066,.065,'Positive differences favour the block method. Energies are interpolated at the first downward crossing of each entropy level.',fontsize=11)
for ext in ('pdf','png'):fig.savefig(root/('Block-MFA.'+ext),dpi=180)
