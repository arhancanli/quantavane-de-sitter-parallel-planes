"""Exact test of the closed-form fields of Example 8 (p = 4 on Sigma x S^1 x T^3, p = 5 on (Gamma\\SL(2,R)) x T^3), Lambda = 1.
Arithmetic: numbers a + b R + c R^2 with rational a, b, c, where 9R^3 + 77R^2 + 43R = 1, and products with the square roots
u = R^(1/2), v = (8/(1-R))^(1/2), P = (1+3R) (2/(R(1+R)))^(1/2). No floating point is used for the equations: a residual is zero or it is not.
All equations are formed from the structure constants of the frame: d by the Leibniz rule, the Hodge star, the connection by Koszul's formula.
For p = 4 the frame of the surface Sigma is the local one of the hyperbolic plane of curvature -4.
Controls: H changed by one per cent; the sign of one flux component changed; the cubic replaced by another one. usage: python3 example8.py"""
import sys
from fractions import Fraction as Q
from itertools import combinations
CUBIC=[Q(-1),Q(43),Q(77),Q(9)]                       # coefficients of 1, R, R^2, R^3
def red(p):                                          # polynomial in R -> remainder modulo the cubic
    p=list(p)+[Q(0)]*max(0,3-len(p))
    while len(p)>3:
        a=p.pop()/CUBIC[3]; n=len(p)-3
        for i in range(3): p[n+i]-=a*CUBIC[i]
    return tuple(p)
def pmul(a,b):
    r=[Q(0)]*5
    for i in range(3):
        if a[i]:
            for j in range(3): r[i+j]+=a[i]*b[j]
    return red(r)
def pinv(a):                                         # inverse modulo the cubic: a 3 x 3 linear system
    M=[pmul(a,e) for e in ((1,0,0),(0,1,0),(0,0,1))]; A=[[Q(M[j][i]) for j in range(3)]+[Q(int(i==0))] for i in range(3)]
    for i in range(3):
        k=next(r for r in range(i,3) if A[r][i]!=0); A[i],A[k]=A[k],A[i]; A[i]=[x/A[i][i] for x in A[i]]
        for r in range(3):
            if r!=i: A[r]=[x-A[r][i]*y for x,y in zip(A[r],A[i])]
    return tuple(A[i][3] for i in range(3))
class N:                                             # sum over subsets of {u, v, P} (bits 1, 2, 4) of elements of Q(R)
    sq={}
    def __init__(s,d): s.d={m:c for m,c in d.items() if any(c)}
    def __add__(s,o):
        o=num(o); d=dict(s.d)
        for m,c in o.d.items(): d[m]=tuple(x+y for x,y in zip(d.get(m,(0,0,0)),c))
        return N(d)
    __radd__=__add__
    def __neg__(s): return N({m:tuple(-x for x in c) for m,c in s.d.items()})
    def __sub__(s,o): return s+(-num(o))
    def __rsub__(s,o): return num(o)-s
    def __mul__(s,o):
        o=num(o); d={}
        for m,c in s.d.items():
            for n,e in o.d.items():
                w=pmul(c,e)
                for b in (1,2,4):
                    if m&n&b: w=pmul(w,N.sq[b])
                d[m^n]=tuple(x+y for x,y in zip(d.get(m^n,(0,0,0)),w))
        return N(d)
    __rmul__=__mul__
    def __bool__(s): return bool(s.d)
    def value(s):                                    # floating point value, only for the printed numbers and the controls
        r=ROOT; g={1:r**.5,2:(8/(1-r))**.5,4:(1+3*r)*(2/(r*(1+r)))**.5}; t=0.0
        for m,c in s.d.items():
            x=float(c[0])+float(c[1])*r+float(c[2])*r*r
            for b in (1,2,4):
                if m&b: x*=g[b]
            t+=x
        return t
def num(x): return x if isinstance(x,N) else N({0:(Q(x),Q(0),Q(0))})
def pol(*c): return N({0:red([Q(x) for x in c])})
def inv(x):                                          # inverse of an element of Q(R)
    assert set(x.d)=={0}; return N({0:pinv(x.d[0])})
def setup():
    global R,u,v,P,q,al,lam,c,g,k,t,h,ROOT
    lo,hi=Q(0),Q(1,3); f=lambda z:sum(a*z**i for i,a in enumerate(CUBIC)); assert f(lo)<0<f(hi)
    for _ in range(80):
        m=(lo+hi)/2
        if f(m)<0: lo=m
        else: hi=m
    ROOT=float(lo); R=pol(0,1); one=num(1)
    N.sq[1]=R.d[0]; N.sq[2]=(8*inv(1-R)).d[0]; N.sq[4]=(2*(1+3*R)*(1+3*R)*inv(R*(1+R))).d[0]
    u=N({1:(Q(1),Q(0),Q(0))}); v=N({2:(Q(1),Q(0),Q(0))}); P=N({4:(Q(1),Q(0),Q(0))})
    t=14+18*R; q=P*(1+R)*inv(1+3*R); al=P*u; lam=-4*al*inv(al*al); c=t*P*inv(P*P*(1+R)); g=c*u; k=v*u; h=num(2)
def sort_sign(L):
    s=1; L=list(L)
    for i in range(len(L)):
        for j in range(len(L)-1-i):
            if L[j]>L[j+1]: L[j],L[j+1]=L[j+1],L[j]; s=-s
    return tuple(L),s
def add(o,a,x):
    if len(set(a))<len(a): return
    b,s=sort_sign(a); y=o.get(b,num(0))+s*x
    if y: o[b]=y
    else: o.pop(b,None)
def form(L):
    o={}
    for a,x in L: add(o,a,num(x))
    return o
def wedge(A,B):
    o={}
    for a,x in A.items():
        for b,y in B.items(): add(o,a+b,x*y)
    return o
def comb(*L):
    o={}
    for s,A in L:
        for a,x in A.items(): add(o,a,s*x)
    return o
def star(A):                                         # e^a wedge star(e^a) = volume form
    o={}
    for a,x in A.items():
        b=tuple(i for i in range(6) if i not in a); add(o,b,sort_sign(a+b)[1]*x)
    return o
def ins(i,A):
    o={}
    for a,x in A.items():
        if i in a: n=a.index(i); add(o,a[:n]+a[n+1:],(-1)**n*x)
    return o
def dot(A,B): return sum((x*B[a] for a,x in A.items() if a in B),num(0))
def geometry(brackets):
    C=[[{} for _ in range(6)] for _ in range(6)]
    for i,j,n,x in brackets: C[i][j][n]=C[i][j].get(n,num(0))+x; C[j][i][n]=C[j][i].get(n,num(0))-x
    z=num(0); cc=lambda i,j,n:C[i][j].get(n,z)
    d1=[form([((i,j),-cc(i,j,n)) for i in range(6) for j in range(i+1,6) if cc(i,j,n)]) for n in range(6)]
    def d(A):                                        # Leibniz rule
        o={}
        for a,x in A.items():
            for s in range(len(a)):
                for b,y in d1[a[s]].items(): add(o,a[:s]+b+a[s+1:],(-1)**s*x*y)
        return o
    G=[[{} for _ in range(6)] for _ in range(6)]     # nabla_i e_j = G[i][j][n] e_n
    for i in range(6):
        for j in range(6):
            for n in range(6):
                x=(cc(i,j,n)-cc(j,n,i)+cc(n,i,j))*Q(1,2)
                if x: G[i][j][n]=x
    def nab(i,V):
        o={}
        for j,x in V.items():
            for n,y in G[i][j].items(): o[n]=o.get(n,z)+x*y
        return o
    def ric(i,j):                                    # trace of a -> R(a,i)j
        s=z
        for a in range(6):
            s+=nab(a,G[i][j]).get(a,z)-nab(i,G[a][j]).get(a,z)
            for b,x in C[a][i].items(): s=s-x*G[b][j].get(a,z)
        return s
    return d,d1,[[ric(i,j) for j in range(6)] for i in range(6)]
def residuals(p,brackets,H,F,par):
    """All components of all equations with A = phi = 0, F_0 = F_6 = 0 where they are not given. Returns {name: list of residuals}."""
    d,d1,Ric=geometry(brackets); perp=tuple(i for i in range(6) if i not in par); degs=[1,3,5] if p==5 else [0,2,4,6]
    F={w:F.get(w,{}) for w in degs}; r={'d d = 0 on the frame':[x for a in d1 for x in d(a).values()],'dH = 0':list(d(H).values())}
    n2=lambda A:dot(A,A); S=sum((n2(F[w]) for w in degs),num(0)); T=(t+S)*Q(1,4)
    b=[]; e=[]
    for w in degs:
        rhs=wedge(H,F.get(w-2,{})); x=comb((1,d(F[w])),(-1,rhs))
        if w==8-p: x=comb((1,x),(1,{perp:t}))        # d F_{8-p} - H F_{6-p} = - t vol_perp, frame order of vol_perp
        b+=list(x.values()); e+=list(comb((1,d(star(F[w]))),(1,wedge(H,star(F.get(w+2,{}))))).values())
    r['Bianchi identities with source']=b; r['flux equations']=e
    r['H equation']=list(comb((1,d(star(H))),*[(-1,wedge(F[w],star(F.get(w+2,{})))) for w in degs]).values())
    r['4d Einstein equation']=[t-4-S]; r['dilaton equation']=[(p-3)*t+2*n2(H)-sum(((5-w)*n2(F[w]) for w in degs),num(0))]
    E=[]
    for i in range(6):
        for j in range(6):
            x=Ric[i][j]-sum((dot(ins(i,A),ins(j,A)) for A in [H]+[F[w] for w in degs]),num(0))*Q(1,2)
            E.append(x-(t*Q(1,2)-T if i in par else -T) if i==j else x)
    r['internal Einstein equation, 36 components']=E; return {a:[x for x in l if x] for a,l in r.items()}
def fields(p,hh=None,sk=1):
    hh=h if hh is None else hh
    if p==4:                                         # frame Y, Z, 4, 5, X, W
        Y,Z,a,b,X,W=range(6); br=[(X,W,Y,P),(X,Y,W,-q),(a,b,b,num(2))]; par=(Y,)
        return br,form([((Y,X,W),hh),((Z,a,b),al)]),{2:form([((X,Z),v),((X,W),g)]),4:form([((Y,a,b,Z),c),((Y,a,b,W),-sk*k)])},par,'YZ45XW'
    E,Y,a,b,X,W=range(6); br=[(X,W,Y,P),(X,Y,W,-q),(a,b,E,al),(b,E,a,lam),(E,a,b,lam)]; par=(E,Y)
    F5=form([((E,Y,a,b,W),-sk*k)]); assert not comb((1,star(F5)),(-1,form([((X,),sk*k)])))
    return br,form([((Y,X,W),hh)]),{1:form([((X,),v)]),3:form([((Y,a,b),c),((E,X,W),g)]),5:F5},par,'EY45XW'
def parity(p,H,F,par,names):                         # components that a constant field with the orientifold parity cannot have
    bad=[]
    for w,A in [(3,H)]+[(w,F[w]) for w in sorted(F)]:
        want=-1 if A is H else (-1)**(9-p)*(-1)**(abs(8-p-w)//2)
        for a in A:
            if (-1)**sum(1 for i in a if i not in par)!=want: bad.append(('H ' if A is H else 'F_%d '%w)+''.join(names[i] for i in a))
    return bad
def run(p,**kw):
    br,H,F,par,names=fields(p,**kw); r=residuals(p,br,H,F,par); return r,parity(p,H,F,par,names)
def largest(r): return max([abs(x.value()) for l in r.values() for x in l] or [0.0])
ok=True
setup()
print('R = %.11f, between 0 and 1/3, so all square roots are real; t = %.6f'%(ROOT,t.value()))
print('P %.6f  q %.6f  alpha %.6f  f %.6f  c %.6f  g %.6f  k %.6f'%tuple(x.value() for x in (P,q,al,v,c,g,k)))
x=c*c-2*(1-9*R*R)*inv(1-R*R); ok&=not x; print('c^2 = 2(1-9R^2)/(1-R^2) with c = t/(P(1+R)):',not x)
for p in (4,5):
    r,bad=run(p); good=not any(r.values()); ok&=good and bad==['H YXW']
    print('p = %d:'%p,'; '.join('%s: %s'%(a,'0' if not l else '%d not zero'%len(l)) for a,l in r.items()))
    print('       components without the orientifold parity:',', '.join(bad))
    for text,kw in (('H_YXW one per cent larger',dict(hh=h*Q(101,100))),('sign of k changed',dict(sk=-1))):
        r=run(p,**kw)[0]; m=largest(r); ok&=m>1e-3; print('       control, %s: largest residual %.3g in: %s'%(text,m,', '.join(a for a,l in r.items() if l)))
CUBIC[1]=Q(44); setup(); r=run(4)[0]; m=largest(r); ok&=m>1e-3
print('control, 44 instead of 43 in the cubic: largest residual %.3g'%m)
print('RESULT example 8: all equations hold exactly for p = 4 and p = 5, the controls fail' if ok else 'FAILED'); sys.exit(0 if ok else 1)
