#!/usr/bin/env python3
"""Reproducible checks for grid-hitting-robustness. Floating computations are sanity checks,
not computer-assisted proofs. Exact SymPy enumeration is explicitly labelled.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS','1')
import argparse, itertools, json, math
from pathlib import Path
import numpy as np
from scipy import linalg, optimize, sparse
from scipy.sparse.linalg import spsolve


def grid(L, d):
    coords = list(itertools.product(range(L), repeat=d))
    index = {x:i for i,x in enumerate(coords)}
    neighbors=[]
    for x in coords:
        row=[]
        for j in range(d):
            for step in [-1,1]:
                z=list(x);z[j]+=step
                if 0 <= z[j] < L: row.append(index[tuple(z)])
        neighbors.append(np.array(row,dtype=int))
    degree=np.array([len(row) for row in neighbors],float)
    n=len(coords)
    adjacency=sparse.lil_matrix((n,n))
    for i,row in enumerate(neighbors): adjacency[i,row]=1
    adjacency=adjacency.tocsr()
    lap=sparse.diags(degree)-adjacency
    P=sparse.diags(1/degree)@adjacency
    return np.array(coords),neighbors,degree,lap,P


def action(k, eps, values):
    order=np.argsort(values,kind='stable')
    p=np.ones(k)/k
    p[order[:k//2]]-=eps/k
    p[order[k-k//2:]]+=eps/k
    return p


def vertices(k,eps):
    out=[]
    # Odd degree has exactly one coordinate in the interior of its interval.
    mids=range(k) if k%2 else [None]
    for mid in mids:
        free=[j for j in range(k) if j!=mid]
        for upper in itertools.combinations(free,k//2):
            p=np.ones(k)*(1-eps)/k
            p[list(upper)]=(1+eps)/k
            if mid is not None:p[mid]=1/k
            out.append(p)
    return out


def policy_hit(neighbors,y,eps):
    n=len(neighbors); keep=np.arange(n)!=y
    h=np.zeros(n)
    qrows=[np.ones(len(row))/len(row) for row in neighbors]
    for iteration in range(200):
        Q=sparse.lil_matrix((n,n))
        for i,row in enumerate(neighbors):Q[i,row]=qrows[i]
        Q=Q.tocsr()
        h[keep]=spsolve(sparse.eye(n-1,format='csr')-Q[keep][:,keep],np.ones(n-1))
        new=[action(len(row),eps,h[row]) for row in neighbors]
        residual=max(1+new[i]@h[row]-h[i] for i,row in enumerate(neighbors) if i!=y)
        assert np.isfinite(h).all()
        if residual < 2e-9+2e-12*float(h.max()):
            return h,Q,iteration+1,max(0.,float(residual))
        qrows=new
    raise AssertionError('Policy iteration failed')


def lp_hit(neighbors,y,eps):
    n=len(neighbors); A=[]; b=[]
    for i,row in enumerate(neighbors):
        if i==y:continue
        for p in vertices(len(row),eps):
            line=np.zeros(n);line[i]=-1;line[row]+=p
            A.append(line);b.append(-1.)
    bounds=[(0,None)]*n;bounds[y]=(0,0)
    r=optimize.linprog(np.ones(n),A_ub=A,b_ub=b,bounds=bounds,method='highs')
    assert r.success,r.message
    return r.x


def baseline(lap,degree):
    # Dense pseudoinverse, distinct from killed-chain solves used above.
    lam,U=linalg.eigh(lap.toarray())
    K=np.einsum('ik,jk->ij',U[:,1:]/lam[1:],U[:,1:],optimize=False)
    kd=np.einsum('ij,j->i',K,degree);M=degree.sum()
    H=kd[:,None]-kd[None,:]+M*(np.diag(K)[None,:]-K)
    return K,H


def exact_square():
    import sympy as sp
    _,nb,_,_,_=grid(2,2); target=0; keep=[1,2,3]
    e=sp.Rational(1,4);best=[sp.Integer(0)]*4
    records=0
    for choices in itertools.product([0,1],repeat=3):
        Q=sp.zeros(4)
        for i,c in zip(keep,choices):
            for j,z in enumerate(nb[i]): Q[i,int(z)]=(1+e*(1 if j==c else -1))/2
        u=(sp.eye(3)-Q.extract(keep,keep)).inv()*sp.ones(3,1)
        for i,v in zip(keep,u):best[i]=max(best[i],v)
        records+=1
    return {'L':2,'d':2,'epsilon':'1/4','policies':records,'optimal_hitting':[str(x) for x in best],
            'max':str(max(best))}


def algebra_checks(rng):
    results=[]
    for L,d in [(2,2),(3,2),(5,2),(2,3),(3,3),(2,4)]:
        coords,nb,degree,lap,P=grid(L,d);n=len(nb);M=degree.sum()
        K,H=baseline(lap,degree)
        B=max(sum(np.abs(K[row,y]-K[i,y]).sum() for i,row in enumerate(nb)) for y in range(n))
        assert B <= 50*d*L
        Rdiag=np.diag(K)[:,None]+np.diag(K)[None,:]-2*K
        thit=H.max();Kstar=np.abs(K).max()
        assert Kstar<=Rdiag.max()+1e-10
        assert M*Kstar<=2*thit+1e-8
        assert np.max(np.abs(H+H.T-M*Rdiag))<1e-8
        assert thit<=d*d*4**d*L**d*(1+math.log(L) if d==2 else 1)
        eps=min(.2,.035/B)
        Q=np.zeros((n,n))
        for i,row in enumerate(nb):
            # Mixtures of vertices produce nonreversible feasible kernels.
            p1=action(len(row),eps,rng.normal(size=len(row)))
            p2=action(len(row),eps,rng.normal(size=len(row)))
            Q[i,row]=.37*p1+.63*p2
        E=degree[:,None]*(np.eye(n)-Q)-lap.toarray()
        alpha=eps*B;A=np.einsum('ij,jk->ik',E,K,optimize=False)
        assert linalg.norm(A,1)<=alpha+1e-10
        S=np.eye(n)+A;invS=linalg.inv(S);w=invS.T@np.ones(n)
        assert np.max(abs(w-1))<=alpha/(1-alpha)+1e-10
        assert np.max(abs(w@np.diag(degree)@(np.eye(n)-Q)))<1e-9
        y=n//3;c=(w@degree)/w[y]
        b=degree.copy();b[y]-=c
        b0=degree.copy();b0[y]-=M
        v=invS@b
        assert abs(v.sum())<1e-8
        assert np.linalg.norm(v-b0,1)<=4*alpha*M/(1-2*alpha)+1e-8
        u=K@v;u-=u[y]
        keep=np.arange(n)!=y
        direct=np.zeros(n);direct[keep]=linalg.solve(np.eye(n-1)-Q[keep][:,keep],np.ones(n-1))
        assert np.max(abs(u-direct))<1e-7
        assert np.max(abs(direct-H[:,y]))<=8*alpha*M*Kstar/(1-2*alpha)+1e-7
        assert direct.max()<=(1+16*alpha/(1-2*alpha))*thit+1e-7
        # Check full row-polytope LP against a different greedy routine.
        h,_,nit,res=policy_hit(nb,0,.12)
        hlp=lp_hit(nb,0,.12)
        assert np.max(abs(h-hlp))<1e-6
        results.append(dict(L=L,d=d,B=B,B_over_dL=B/(d*L),t_hit=thit,
                            alpha=alpha,identity_error=float(np.max(abs(u-direct))),lp_error=float(np.max(abs(h-hlp)))))
    return results


def heat_checks():
    records=[]
    for L in [2,3,4,8,16,31,64]:
        _,nb,degree,lap,_=grid(L,1)
        lam,U=linalg.eigh(lap.toarray())
        integral_bound=5*math.sqrt(2)*math.pi*L
        for j in {0,L//2,L-1}:
            # Logarithmic quadrature, with separately bounded omitted tails.
            ts=np.geomspace(1e-8,10*L*L,3000)
            vals=[]
            for t in ts:
                p=np.einsum('ik,k->i',U*np.exp(-lam*t),U[j,:],optimize=False)
                V=np.abs(np.diff(p)).sum(); vals.append(V)
                s=t/L**2
                if s<=1:
                    major=math.sqrt(2)*math.pi/L*s**(-.75)
                else:
                    major=math.sqrt(2)*math.pi/L*math.exp(-2*s)
                assert V<=major+2e-12
            integral=np.trapezoid(vals,ts)
            assert integral<integral_bound
            records.append(dict(L=L,start=j,integral=integral,integral_over_L=integral/L))
    # Scalar infinite-sum bounds, evaluated beyond the significant range.
    for s in np.geomspace(1e-5,10,600):
        k=np.arange(1,int(max(100,6/math.sqrt(s))))
        summ=float(np.sum(k*k*np.exp(-8*k*k*s)))
        bound=s**(-1.5) if s<=1 else math.exp(-4*s)
        assert summ<=bound*(1+1e-12)
    return records


def tilt_checks():
    records=[]
    for L,d in [(2,2),(3,2),(5,2),(8,2),(4,3),(6,3),(3,4)]:
        coords,nb,degree,lap,P=grid(L,d);n=len(nb);s=coords.sum(axis=1)
        for a in [.01,.2,.3]:
            # Rescale conductances without affecting Q or M*R.
            shift=2*a*float(s.max())
            C=np.zeros((n,n))
            for i,row in enumerate(nb): C[i,row]=np.exp(a*(s[i]+s[row])-shift)
            cq=C.sum(axis=1);Q=C/cq[:,None]
            for i,row in enumerate(nb):
                ratio=Q[i,row]*degree[i]
                assert ratio.min()>=math.exp(-2*a)-1e-12
                assert ratio.max()<=math.exp(2*a)+1e-12
            LC=np.diag(cq)-C; keep=np.arange(n)!=0
            # Grounded resistance and direct first passage systems.
            rhs=np.zeros(n-1);rhs[-1]=1
            resistance=linalg.solve(LC[keep][:,keep],rhs)[-1]
            h0=np.zeros(n);h0[keep]=linalg.solve(np.eye(n-1)-Q[keep][:,keep],np.ones(n-1))
            keep2=np.arange(n)!=n-1
            h1=np.zeros(n);h1[keep2]=linalg.solve(np.eye(n-1)-Q[keep2][:,keep2],np.ones(n-1))
            commute=h0[-1]+h1[0]
            # Large tilts are deliberately ill conditioned; scaled relative check.
            assert abs(commute-cq.sum()*resistance)<=1e-5*max(1,commute)
            # Cutsets tested exactly on these finite grids (also d>2).
            nw=0.
            for r in range(min(L-1,max(1,L//4))):
                cut=sum(C[i,z] for i,row in enumerate(nb) if s[i]==r for z in row if s[z]==r+1)
                nw+=1/cut
            assert resistance>=nw*(1-1e-5)
            records.append(dict(L=L,d=d,a=a,commute=commute,nash_williams=nw*cq.sum(),
                                commute_relative_error=abs(commute-cq.sum()*resistance)/commute))
    for d in range(2,101):
        for L in [max(32,8*d),max(32,8*d)+1,100*d]:
            a=8/L;eps=math.expm1(16/L)
            assert eps<1 and eps<=32/L
            n=(L+1)//2
            # Compare logarithms to avoid exponential overflow in large d.
            log_half=math.log(2*d)+math.log(n-1)+(d-1)*math.log(n)+a*d*(L-1)
            log_claim=math.log(d)-d*math.log(2)+d*math.log(L)+8*d-1
            assert log_half>=log_claim-1e-10
            if d==2:
                m=L//4
                H=sum(1/r for r in range(1,m+1))
                assert H/2 >= (1+math.log(L))/8
                assert math.exp(11)/32>2*64
            else:
                assert 8*d-2 > 2*math.log(d)+(3*d+2)*math.log(2)
    return records


def scaling(quick):
    out=[]
    cases=[(L,2) for L in ([2,3,4,6,8] if quick else [2,3,4,6,8,12,16,24])]
    cases += [(L,3) for L in ([2,3,4] if quick else [2,3,4,5,6,8])]
    for L,d in cases:
        coords,nb,degree,lap,P=grid(L,d)
        K,H=baseline(lap,degree);t=H.max()
        # ALL inequivalent targets, not an unproved assumption about corners.
        reps={}
        for y,x in enumerate(coords):
            key=tuple(sorted(min(int(z),L-1-int(z)) for z in x))
            reps.setdefault(key,y)
        def robust(eps):
            best=0.;maxres=0.
            for y in reps.values():
                h,_,_,res=policy_hit(nb,y,eps)
                best=max(best,float(h.max()));maxres=max(maxres,res)
            return best,maxres
        lo=0.;hi=min(.8,1/L)
        while robust(hi)[0]<=2*t and hi<.8:
            hi=min(.8,2*hi)
        assert robust(hi)[0]>2*t
        for _ in range(27):
            mid=(lo+hi)/2;value,res=robust(mid)
            if value<=2*t:lo=mid
            else:hi=mid
        theorem_value,theorem_res=robust(1/(900*d*L))
        assert theorem_value<=2*t
        # Includes positive-time returns at the alternate lower constant.
        return_value,_=robust(1/(1800*d*L))
        assert 1+return_value<=2*t
        out.append(dict(L=L,d=d,targets=len(reps),t_hit=float(t),rho_lower=lo,rho_upper=hi,
                        theorem_lower_slowdown=theorem_value/t,positive_return_bound=(1+return_value)/t,
                        L_rho_lower=L*lo,L_rho_upper=L*hi,max_bellman_residual=res))
        Path('scaling_progress.json').write_text(json.dumps(out,indent=2)+'\n')
        print(json.dumps(out[-1]),flush=True)
    return out


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--full',action='store_true');args=ap.parse_args()
    rng=np.random.default_rng(986200)
    results={}
    for name,fn in [('exact_square',exact_square),('algebra',lambda:algebra_checks(rng)),('heat',heat_checks),('tilt',tilt_checks),('scaling',lambda:scaling(not args.full))]:
        results[name]=fn()
        Path('checks.json').write_text(json.dumps(results,indent=2)+'\n')
    Path('checks.json').write_text(json.dumps(results,indent=2)+'\n')
    print('All checks passed; results saved to checks.json')

if __name__=='__main__': main()
