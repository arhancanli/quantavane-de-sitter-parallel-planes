"""Exact (rational) test of the transformation of torus reductions: fibres of dimension m = 1, 2, 3, basic fields on a (6-m)-dimensional base, X = h + b.
Random h (= 1 at the point), b, derivatives, curvatures, form fields F, density t. L h_ab is taken from the curvature equation along the fibre, L b_ab from the equation of H.
R = det(X)^(1/2), F' = e^{b'} T(e^{-b}F). Checked: (n) sum |E'_q|^2 = sum |E_q|^2;
(d) L log R = (|H'|^2-|H|^2)/2 + (1/4) sum (5-q)(|E_q|^2-|E'_q|^2) - (t/4) tr X^{-1};  (s) the coefficient 1/R^2 of a source.
Control inside: the opposite signs of b must fail."""
import sys
import random
from fractions import Fraction as Q
from itertools import combinations
R=random.Random(11); rq=lambda: Q(R.randint(-5,5),R.randint(1,3))
def norm(idx):
    if len(set(idx))<len(idx): return 0,None
    l=list(idx); s=1
    for i in range(len(l)):
        for j in range(len(l)-1-i):
            if l[j]>l[j+1]: l[j],l[j+1]=l[j+1],l[j]; s=-s
    return s,tuple(l)
def add(*Fs):
    r={}
    for F in Fs:
        for k,v in F.items(): r[k]=r.get(k,0)+v
    return r
def sc(c,F): return {k:c*v for k,v in F.items()}
def wd(F,G):
    r={}
    for i,x in F.items():
        for j,y in G.items():
            s,k=norm(i+j)
            if s: r[k]=r.get(k,0)+s*x*y
    return r
def ip(F,G): return sum((v*G.get(k,0) for k,v in F.items()),Q(0))
def iota(i,F): return {k[:k.index(i)]+k[k.index(i)+1:]:v*(-1)**k.index(i) for k,v in F.items() if i in k}
def ex(b):                                    # e^b for a 2-form
    r={():Q(1)}; t={():Q(1)}
    for n in range(1,4): t=sc(Q(1,n),wd(t,b)); r=add(r,t)
    return r
def inv(M):
    n=len(M); A=[list(r)+[Q(i==j) for j in range(n)] for i,r in enumerate(M)]
    for i in range(n):
        p=next(r for r in range(i,n) if A[r][i]!=0); A[i],A[p]=A[p],A[i]; A[i]=[x/A[i][i] for x in A[i]]
        for r in range(n):
            if r!=i: f=A[r][i]; A[r]=[x-f*y for x,y in zip(A[r],A[i])]
    return [r[n:] for r in A]
def mm(A,B): return [[sum((A[i][k]*B[k][j] for k in range(len(B))),Q(0)) for j in range(len(B[0]))] for i in range(len(A))]
def subst(F,M,fib):                            # replace fibre one-form fib[a] by sum_c M[c][a] fib[c]
    r={}
    for k,v in F.items():
        t={():v}
        for i in k: t=wd(t,{(i,):Q(1)} if i not in fib else {(fib[c],):M[c][fib.index(i)] for c in range(len(fib))})
        r=add(r,t)
    return r
def run(m,sb,sbp,with_t=True,with_RR=True,b0=None,topcheck=False):
    n=6-m; base=list(range(1,n+1)); fib=list(range(n+1,7)); rng=range(m)
    b=[[Q(0)]*m for _ in rng]; db=[[[Q(0)]*m for _ in rng] for _ in base]; dh=[[[Q(0)]*m for _ in rng] for _ in base]
    for a in rng:
        for c in range(a+1,m):
            x=rq() if b0 is None else Q(b0); b[a][c],b[c][a]=x,-x
            for i in range(n): x=rq(); db[i][a][c],db[i][c][a]=x,-x
        for c in range(a,m):
            for i in range(n): dh[i][a][c]=dh[i][c][a]=rq()
    F2=[{k:rq() for k in combinations(base,2)} for _ in rng]; Ft=[{k:rq() for k in combinations(base,2)} for _ in rng]; Hb={k:rq() for k in combinations(base,3)}
    th=lambda a:{(fib[a],):Q(1)}
    # H = Hb + Ft_a ^ th^a + d(1/2 b_ab th^a th^b)
    def Hof(bm,dbm,G1,G2):                    # d(1/2 b th th) = 1/2 db th th + b_ab G2^a th^b ; plus G1_a th^a
        r=dict(Hb)
        for a in rng: r=add(r,wd(G1[a],th(a)))
        for a in rng:
            for c in rng:
                for i in range(n): r=add(r,sc(Q(1,2)*dbm[i][a][c],wd({(base[i],):Q(1)},wd(th(a),th(c)))))
                r=add(r,sc(bm[a][c],wd(G2[a],th(c))))
        return r
    H=Hof(b,db,Ft,F2)
    par=(m+1)%2; F={}
    if with_RR:
        for q in range(par,7,2):
            for k in combinations(range(1,7),q): F[k]=rq()
    byq=lambda G,q:{k:v for k,v in G.items() if len(k)==q}
    t=rq() if with_t else Q(0); sE=ip(F,F)
    RHS=[[ip(iota(fib[a],H),iota(fib[c],H))/2+ip(iota(fib[a],F),iota(fib[c],F))/2+(a==c)*(t/2-(t+sE)/4) for c in rng] for a in rng]
    Lh=[[sum((dh[i][a][e]*dh[i][e][c] for i in range(n) for e in rng),Q(0))+ip(F2[a],F2[c])-2*RHS[a][c] for c in rng] for a in rng]
    H1=[{k[:-1]:v for k,v in H.items() if len(k)==3 and k[-1]==fib[a] and k[0] in base and k[1] in base} for a in rng]
    Lb=[[Q(0)]*m for _ in rng]
    for a in rng:
        for c in rng:
            if a!=c: Lb[a][c]=sum((dh[i][a][e]*db[i][e][c]+db[i][a][e]*dh[i][e][c] for i in range(n) for e in rng),Q(0))+ip(F2[a],H1[c])-ip(F2[c],H1[a])+ip(F,wd(wd(th(a),th(c)),F))
    X=[[Q(a==c)+b[a][c] for c in rng] for a in rng]; Xi=inv(X); dX=[[[dh[i][a][c]+db[i][a][c] for c in rng] for a in rng] for i in range(n)]; LX=[[Lh[a][c]+Lb[a][c] for c in rng] for a in rng]
    LlogR=sum(mm(Xi,LX)[a][a] for a in rng)/2
    for i in range(n): Y=mm(Xi,dX[i]); LlogR-=sum(mm(Y,Y)[a][a] for a in rng)/2
    # dual: X' = X^-1, b' = antisymmetric part, dX' = -X^-1 dX X^-1
    bp=[[(Xi[a][c]-Xi[c][a])/2 for c in rng] for a in rng]; dXi=[mm(mm(Xi,dX[i]),Xi) for i in range(n)]
    dbp=[[[-(d[a][c]-d[c][a])/2 for c in rng] for a in rng] for d in dXi]
    Hp=subst(Hof(bp,dbp,F2,Ft),X,fib)                 # orthonormal frame e' with th'^a = X_ca e'^c
    # RR: T(G) = Berezin integral over th of exp(th^a tht_a) G ; tht_a written in the same labels
    two=lambda M,s:{(fib[a],fib[c]):s*M[a][c] for a in rng for c in range(a+1,m)}
    G=wd(ex(two(b,sb)),F) if F else {}; Tn={}
    for k,v in G.items():
        bs=tuple(i for i in k if i in base); fs=[i for i in k if i in fib]; comp=[i for i in fib if i not in fs]
        # exp(sum th^a tht_a): the needed term is prod_{a in comp}(th^a tht_a); reorder to (tht_comp) (th_comp)
        l=len(comp); sg=(-1)**(l*(l-1)//2)*(-1)**l                # prod th tht = sg * tht_comp ^ th_comp
        s2,_=norm(tuple(comp)+bs+tuple(fs)); s3,_=norm(bs+tuple(fib)); 
        # tht_comp ^ [th_comp ^ bs ^ th_fs] = s2 * tht_comp ^ (bs ^ th_all sorted) ; strip th_all from the right
        key_s,key=norm(tuple(comp)+bs); Tn=add(Tn,{key:v*sg*s2*key_s})
    Fp=subst(wd(ex(two(bp,sbp)),Tn),X,fib) if F else {}
    detX=Q(1); 
    if m==2: detX=X[0][0]*X[1][1]-X[0][1]*X[1][0]
    if m==3: detX=sum(X[0][i]*(X[1][(i+1)%3]*X[2][(i+2)%3]-X[1][(i+2)%3]*X[2][(i+1)%3]) for i in range(3))
    n1=ip(Fp,Fp)/detX-sE
    pred=(ip(Hp,Hp)-ip(H,H))/2+sum(Q(5-q,4)*(ip(byq(F,q),byq(F,q))-ip(byq(Fp,q),byq(Fp,q))/detX) for q in range(7))
    if topcheck:                               # source of dF' for a source t vol_B of dF: coefficient of vol_B ^ tht_1..tht_m must be +-1/R^2
        T0={}
        for k,v in wd(ex(two(b,sb)),{tuple(base):Q(1)}).items():
            fs=[i for i in k if i in fib]; comp=[i for i in fib if i not in fs]; l=len(comp); sg=(-1)**(l*(l-1)//2)*(-1)**l
            s2,_=norm(tuple(comp)+tuple(base)+tuple(fs)); ks,key=norm(tuple(comp)+tuple(base)); T0=add(T0,{key:v*sg*s2*ks})
        return wd(ex(two(bp,sbp)),T0).get(tuple(range(1,7)),Q(0)),detX
    return n1,LlogR-pred,t,detX
ok=True
for m in (1,2,3):
    good=[]
    for sb in (1,-1):
        for sbp in (1,-1):
            r=[run(m,sb,sbp,with_t=False) for _ in range(2)]
            if all(x[0]==0 and x[1]==0 for x in r): good.append((sb,sbp))
    r=run(m,1,1,with_t=False,with_RR=False)
    ok&=(m==1) or ((1,1) not in good and (1,-1) not in good and (-1,-1) not in good); ok&=(-1,1) in good
    print("m",m,"part without F:",r[1],"| sign choices (e^{sb b}, e^{sb' b'}) for which (n) and (d) hold exactly:",good); ok&=r[1]==0 and len(good)>0
    out=[]
    for b0 in (0,1,2):
        x=run(m,1,1,with_t=True,with_RR=False,b0=b0); out.append((b0,str(-x[1]/x[2]) if x[2] else None,str(x[3])))
    print("   source coefficient s(b), all b_ab = b0:",out,"expected:",[str((Q(1,4) if m==1 else Q(2,4)/(1+b0*b0) if m==2 else (1+Q(2)/(1+3*b0*b0))/4)) for b0 in (0,1,2)])
    ok&=all(o[1] is None or Q(o[1])==(Q(1,4) if m==1 else Q(2,4)/(1+o[0]**2) if m==2 else (1+Q(2)/(1+3*o[0]**2))/4) for o in out)
for m in (1,2,3):
    r=[run(m,-1,1,topcheck=True) for _ in range(3)]; good=all(abs(x*d)==1 for x,d in r); ok&=good
    print("m",m,"dual source coefficient times R^2:",[str(x*d) for x,d in r],"R^2:",[str(d) for x,d in r],"control, wrong sign of b:",[str(x*d) for x,d in [run(m,1,1,topcheck=True)]])
print("RESULT duality formulas hold exactly for m = 1, 2, 3, the other signs fail" if ok else "RESULT duality FAIL")
sys.exit(0 if ok else 1)
