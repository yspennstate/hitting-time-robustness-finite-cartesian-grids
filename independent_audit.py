#!/usr/bin/env python3
"""Independent exact and high-precision checks. Does not import explore.py."""
import itertools, json
from pathlib import Path
import sympy as sp
import mpmath as mp


def exact_algebra(eps):
    L=3;d=2
    xs=list(itertools.product(range(L),repeat=d));n=len(xs)
    adjacent=lambda x,z:sum(abs(a-b) for a,b in zip(x,z))==1
    A=sp.Matrix(n,n,lambda i,j:1 if adjacent(xs[i],xs[j]) else 0)
    degree=A*sp.ones(n,1);D=sp.diag(*degree);lap=D-A
    J=sp.ones(n)/n;K=(lap+J).inv()-J
    Q=sp.zeros(n)
    for i in range(n):
        ns=[j for j in range(n) if A[i,j]];k=len(ns)
        # Arbitrary directed choices; different from explore.py's construction.
        order=sorted(ns,key=lambda z:(7*z+3*i)%11)
        for j in ns:Q[i,j]=1/degree[i]
        for j in order[:k//2]:Q[i,j]-=eps/degree[i]
        for j in order[k-k//2:]:Q[i,j]+=eps/degree[i]
    E=D*(sp.eye(n)-Q)-lap
    B=max(sum(abs(K[z,y]-K[x,y]) for x in range(n) for z in range(n) if A[x,z]) for y in range(n))
    norm1=lambda M:max(sum(abs(M[i,j]) for i in range(M.rows)) for j in range(M.cols))
    alpha=eps*B
    assert norm1(E*K)<=alpha and alpha<sp.Rational(1,2)
    S=sp.eye(n)+E*K
    assert D*(sp.eye(n)-Q)==S*lap
    R=S.inv();w=R.T*sp.ones(n,1)
    assert w.T*D*(sp.eye(n)-Q)==sp.zeros(1,n)
    beta=alpha/(1-alpha)
    assert all(1-beta<=z<=1+beta for z in w)
    M=sum(degree);max_error=sp.Integer(0)
    for y in range(n):
        ey=sp.eye(n)[:,y];c=(w.dot(degree))/w[y]
        b=degree-c*ey;v=R*b;b0=degree-M*ey
        assert sum(v)==0
        assert sum(abs(z) for z in v-b0)<=4*alpha*M/(1-2*alpha)
        u=K*v;u=u-sp.ones(n,1)*u[y]
        keep=[j for j in range(n) if j!=y]
        direct=(sp.eye(n-1)-Q.extract(keep,keep)).inv()*sp.ones(n-1,1)
        assert u.extract(keep,[0])==direct
        max_error=max(max_error,max(abs(z) for z in u-(K*b0-sp.ones(n,1)*(K*b0)[y])))
    # Kolmogorov cycle test: confirms this audit includes a nonreversible Q.
    cycle=None
    for i,j in itertools.product(range(L-1),repeat=2):
        trial=[xs.index((i,j)),xs.index((i+1,j)),xs.index((i+1,j+1)),xs.index((i,j+1)),xs.index((i,j))]
        forward=sp.prod(Q[x,y] for x,y in zip(trial,trial[1:]))
        backward=sp.prod(Q[y,x] for x,y in zip(trial,trial[1:]))
        if forward!=backward:
            cycle=trial
            break
    assert cycle is not None
    return {'L':L,'d':d,'epsilon':str(eps),'B':str(B),'alpha':str(alpha),
            'EK_one_norm':str(norm1(E*K)),'cycle_forward':str(forward),'cycle_backward':str(backward),
            'all_targets_exact_identities':True,'maximum_hitting_change':str(max_error)}


def high_precision_tilt(L,d):
    mp.mp.dps=90
    xs=list(itertools.product(range(L),repeat=d));n=len(xs)
    a=mp.mpf(8)/L;s=list(map(sum,xs));C=mp.matrix(n);Q=mp.matrix(n)
    for i,x in enumerate(xs):
        for j,z in enumerate(xs):
            if sum(abs(b-c) for b,c in zip(x,z))==1:C[i,j]=mp.exp(a*(s[i]+s[j]))
    degree=[sum(C[i,j] for j in range(n)) for i in range(n)]
    lap=mp.matrix(n)
    for i in range(n):
        lap[i,i]=degree[i]
        for j in range(n):
            Q[i,j]=C[i,j]/degree[i]
            lap[i,j]-=C[i,j]
    keep=list(range(1,n))
    def sub(A,ix):return mp.matrix([[A[i,j] for j in ix] for i in ix])
    rhs=mp.matrix(n-1,1);rhs[n-2]=1
    resistance=mp.lu_solve(sub(lap,keep),rhs)[n-2]
    h0=mp.lu_solve(mp.eye(n-1)-sub(Q,keep),mp.ones(n-1,1))[n-2]
    h1=mp.lu_solve(mp.eye(n-1)-sub(Q,list(range(n-1))),mp.ones(n-1,1))[0]
    commute=h0+h1;relative_error=abs(commute-sum(degree)*resistance)/commute
    assert relative_error<mp.mpf('1e-55')
    nw=mp.mpf(0)
    for r in range(L//4 or 1):
        cut=sum(C[i,j] for i in range(n) if s[i]==r for j in range(n) if s[j]==r+1)
        nw+=1/cut
    assert resistance>=nw
    return {'L':L,'d':d,'a':str(a),'digits':mp.mp.dps,'h_far_to_origin':mp.nstr(h0,35),
            'commute_relative_error':mp.nstr(relative_error,8),'nash_williams_check':True}


def exact_scalar_checks():
    from fractions import Fraction as F
    assert 1+16*F(1,18)/(1-2*F(1,18))==2
    assert 1+16*F(1,36)/(1-2*F(1,36))==F(25,17)
    assert F(25,17)+F(1,2)<2
    assert F(1,32)+F(1,8)+F(1,2)<1
    assert mp.exp(11)>4096
    examples=[]
    for eps in [F(0),F(1,4),F(1,2),F(99,100)]:
        A=(3+eps)/(1-eps);B=4/(1-eps)
        assert A==1+(1+eps)*B/2 and B==1+A and B>A
        examples.append({'epsilon':str(eps),'adjacent':str(A),'opposite':str(B)})
    eps=F(1,3)
    forward=((1+eps)/2)**4;backward=((1-eps)/2)**4
    assert forward==F(16,81) and backward==F(1,81)
    mp.mp.dps=90
    for L in range(16,301):
        m=L//4;H=sum(F(1,k) for k in range(1,m+1))
        assert mp.mpf(H.numerator)/H.denominator >= (1+mp.log(L))/4
        if L>=32:
            e=mp.expm1(mp.mpf(16)/L)
            assert e<1 and e<=mp.mpf(32)/L
    return {'factor_two_alpha':'1/18','alternate_return_factor':'25/17 + 1/2 < 2',
            'four_cycle_values':examples,'nonreversible_cycle_forward':str(forward),
            'nonreversible_cycle_backward':str(backward),'L_range_checked':[16,300]}


def main():
    results={'exact_scalar_checks':exact_scalar_checks(),'exact_directed_algebra':[exact_algebra(sp.Rational(1,17)),exact_algebra(sp.Rational(1,101))]}
    Path('independent_checks.json').write_text(json.dumps(results,indent=2)+'\n')
    results['high_precision_tilts']=[]
    for L,d in [(8,2),(4,3),(3,4)]:
        r=high_precision_tilt(L,d);results['high_precision_tilts'].append(r)
        Path('independent_checks.json').write_text(json.dumps(results,indent=2)+'\n')
        print(json.dumps(r),flush=True)
    print('Independent exact and 90-digit checks passed.')
if __name__=='__main__':main()
