from bmfa import *
from itertools import combinations
def check_block():
    rng=np.random.default_rng(42)
    for clues in ([1,0,0,0,2,3,4,0,5],[0,2,0,3,0,0,9,0,1],[1,2,3,4,5,6,7,8,9]):
        g=np.array(clues)
        b=Block(g)
        a=np.tile(g-1,(b.cost.size,1))
        # Least significant digits within each half vary first.
        for idx,codes,rep in zip(b.parts,b.codes,[b.shape[1],1]):
            a[:,idx]=np.tile(np.repeat(codes,rep,axis=0),(len(a)//(rep*len(codes)),1))
        c=sum((a[:,i]==a[:,j]).astype(int)*(1+(i//3==j//3)+(i%3==j%3)) for i,j in combinations(range(9),2))
        np.testing.assert_array_equal(c,b.cost.ravel())
        field=rng.random((9,9))*4
        h=c+field[np.arange(9),a].sum(1)
        for t in (10.,.5,.05):
            b.update(field,t)
            p=np.exp(-(h-h.min())/t)
            p/=p.sum()
            np.testing.assert_allclose(b.p.ravel(),p,atol=1e-13)
            np.testing.assert_allclose(b.E,c@p,atol=1e-12)
            np.testing.assert_allclose(b.S,-p[p>0]@np.log(p[p>0]),atol=1e-11)
            for i in range(9):
                np.testing.assert_allclose(b.marg[i],np.bincount(a[:,i],weights=p,minlength=9),atol=1e-12)
    print("Direct enumeration passed")
def check_run():
    tr=np.loadtxt(root/'trajectory.csv',skiprows=1,delimiter=',')
    np.testing.assert_allclose(tr[0,4:],[51*np.log(9),841/9])
    dif=np.diff(tr[:,5])-tr[1:,3]*np.diff(tr[:,4])
    print("Largest free energy increase",dif.max())
    assert dif.max()<1e-8
    p=np.loadtxt(root/'marginals.csv',delimiter=',')
    np.testing.assert_allclose(p.sum(1),1)
    g=read_grid(root/'../../data/tazuku-01.txt')
    digits=(p.argmax(1)+1).reshape(9,9)
    assert (digits[g>0]==g[g>0]).all()
    for u in np.vstack((digits,digits.T,digits.ravel()[cells])):
        assert sorted(u)==list(range(1,10))
    print("Validated the modal Sudoku. Final unrounded S,E:",tr[-1,4:])
if __name__=='__main__':
    check_block()
    check_run()
