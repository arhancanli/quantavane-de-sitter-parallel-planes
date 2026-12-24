"""Floating point, separate code: the part of the transformation of torus reductions that contains the form fields F, for fibres of dimension 2 and 3.
Checked: the norm of F is preserved, and half the trace of X^{-1} with the F terms equals (1/4) sum (5-q)(|E_q|^2-|E'_q|^2). Control: the wrong sign of b must fail."""
import numpy as np
rng=np.random.default_rng(3)
def sg(a,b):
    if a&b: return 0
    s=0;x=a>>1
    while x: s+=bin(x&b).count('1'); x>>=1
    return -1 if s&1 else 1
def wed(u,v):
    r=np.zeros(len(u))
    for a in np.nonzero(u)[0]:
        for b in np.nonzero(v)[0]:
            s=sg(int(a),int(b))
            if s: r[a|b]+=s*u[a]*v[b]
    return r
def ex(b2):
    r=np.zeros(len(b2)); r[0]=1; t=r.copy()
    for k in range(1,5): t=wed(t,b2)/k; r=r+t
    return r
def test(m,wrong=False,parity=0):
    n=1<<m; g2=1<<(2*m)
    b=rng.normal(size=(m,m)); b=b-b.T; X=np.eye(m)+b; Xi=np.linalg.inv(X); R=np.sqrt(np.linalg.det(X))
    gp=(Xi+Xi.T)/2; bp=(Xi-Xi.T)/2
    form=lambda B,sh=0:sum((B[i,j]*np.eye(g2)[(1<<(i+sh))|(1<<(j+sh))] for i in range(m) for j in range(i+1,m)),np.zeros(g2))
    kern=np.zeros(g2)
    for a in range(m): kern+=sg(1<<a,1<<(a+m))*np.eye(g2)[(1<<a)|(1<<(a+m))]
    K=ex(kern); s1=1 if wrong else -1
    def T(vec):                              # vec in Lambda(Theta)
        G=np.zeros(g2); G[:n]=vec; G=wed(ex(s1*form(b)),G); r=wed(K,G)
        out=np.zeros(n); top=n-1
        for j in range(n): out[j]=r[top|(j<<m)]
        return out
    ebp=ex(form(bp))[:n]
    # norm on Lambda with inverse metric of gp: build orthonormal coframe: Theta'^a = (L)_ab ehat^b, L L^T = gp^{-1}
    L=np.linalg.cholesky(np.linalg.inv(gp))
    Lam=np.zeros((n,n))
    for I in range(n):
        v=np.zeros(n); v[0]=1
        for a in [i for i in range(m)][::-1]:
            if I>>a&1: v=wed(sum(L[a,c]*np.eye(n)[1<<c] for c in range(m)),v)
        Lam[:,I]=v
    nb=6-m; Y=np.zeros((m,m)); d=0; n1=n2=0
    for J in range(1<<nb):
        dj=bin(J).count('1'); e=rng.normal(size=n)
        for I in range(n):
            if (dj+bin(I).count('1'))%2!=parity: e[I]=0
        ep=Lam@wed(ebp,T(e))/R
        for I in range(n):
            q=dj+bin(I).count('1'); d+=(5-q)*(e[I]**2-ep[I]**2)/4; n1+=e[I]**2; n2+=ep[I]**2
        E2=e@e
        for a in range(m):
            for c in range(m):
                ia=wed_i(a,e); ic=wed_i(c,e); Y[a,c]+=-ia@ic+.5*(a==c)*E2
                if a!=c: Y[a,c]+=wed(wed(np.eye(n)[1<<a],np.eye(n)[1<<c]),e)@e
    # base legs: contraction on fibre legs passes base forms with a sign that squares away
    return n1-n2, .5*np.trace(Xi@Y)-d, .5*np.trace(Xi.T@Y)-d
def wed_i(a,v):
    r=np.zeros(len(v))
    for I in range(len(v)):
        if I>>a&1: r[I^(1<<a)]=v[I]*sg(1<<a,I^(1<<a))
    return r
ok=True
for m,par in ((2,1),(3,0)):
    x=test(m,False,par); y=test(m,True,par); ok&=max(abs(x[0]),abs(x[1]))<1e-9 and abs(y[0])>1e-3
    print("m",m,"residuals: norm %.1e, trace %.1e; control with the wrong sign: norm %.1e"%(x[0],x[1],y[0]))
print("RESULT duality_b residuals below 1e-9, the control fails" if ok else "RESULT duality_b FAIL")
raise SystemExit(0 if ok else 1)
