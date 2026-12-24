"""Exact test (rational numbers) of a pointwise curvature identity at random jets.
Fibration R^m -> M^6 -> B^n (n = 9-p, m = p-3): metric g_B(z) + h_ab(z)(dy^a+A^a)(dy^b+A^b), all functions basic, second-order jets at z = 0 random.
Nothing is assumed to solve any equation: the identity must equal the stated combination of the residuals of four equations.
Ricci is computed from the six-dimensional metric, the scalar curvature of the rescaled metric from e^{2 sigma} g_B.
usage: python3 identity.py [wrong]   (wrong: one coefficient of sigma is changed; the identity must then fail)"""
import sys
WRONG=len(sys.argv)>1 and sys.argv[1]=="wrong"
import random
from fractions import Fraction as Q
R=random.Random(7)
def rq(): return Q(R.randint(-6,6),R.randint(1,4))
class J:                                     # 2-jet in n variables: value, gradient, Hessian
    def __init__(s,c,l,q): s.c,s.l,s.q=c,l,q
    def __add__(s,o): r=range(len(s.l)); return J(s.c+o.c,[s.l[i]+o.l[i] for i in r],[[s.q[i][j]+o.q[i][j] for j in r] for i in r])
    def sc(s,k): return J(k*s.c,[k*x for x in s.l],[[k*x for x in y] for y in s.q])
    def __mul__(s,o): r=range(len(s.l)); return J(s.c*o.c,[s.c*o.l[i]+o.c*s.l[i] for i in r],[[s.c*o.q[i][j]+o.c*s.q[i][j]+s.l[i]*o.l[j]+s.l[j]*o.l[i] for j in r] for i in r])
def rj(n,c=None):
    q=[[Q(0)]*n for _ in range(n)]
    for i in range(n):
        for j in range(i,n): q[i][j]=q[j][i]=rq()
    return J(rq() if c is None else Q(c),[rq() for _ in range(n)],q)
def expj(f): r=range(len(f.l)); return J(Q(1),f.l[:],[[f.q[i][j]+f.l[i]*f.l[j] for j in r] for i in r])   # e^{f-f(0)}
def curv(g,n,N):                             # g: N x N jets in the first n coordinates, g(0)=1; returns the sectional curvatures K[a][b]=R_abab
    d=lambda a,b,c: g[a][b].l[c] if c<n else Q(0)
    dd=lambda a,b,c,e: g[a][b].q[c][e] if c<n and e<n else Q(0)
    G=[[[ (d(e,b,c)+d(e,c,b)-d(b,c,e))/2 for c in range(N)] for b in range(N)] for e in range(N)]
    def Rm(a,b,c,e): return (dd(a,e,b,c)+dd(b,c,a,e)-dd(a,c,b,e)-dd(b,e,a,c))/2+sum(G[x][b][c]*G[x][a][e]-G[x][b][e]*G[x][a][c] for x in range(N))
    return [[Rm(a,b,a,b) for b in range(N)] for a in range(N)]          # sectional curvature; control below: unit sphere
def ip(x,y): return sum(a*b for a,b in zip(x,y))
def run(p):
    n,m=9-p,p-3; one=lambda i,j: 1 if i==j else 0
    gB=[[None]*n for _ in range(n)]; h=[[None]*m for _ in range(m)]
    for i in range(n):
        for j in range(i,n): gB[i][j]=gB[j][i]=rj(n,one(i,j))
    for i in range(m):
        for j in range(i,m): h[i][j]=h[j][i]=rj(n,one(i,j))
    A=[[rj(n,0) for i in range(n)] for a in range(m)]
    N=n+m; g=[[None]*N for _ in range(N)]; zero=J(Q(0),[Q(0)]*n,[[Q(0)]*n for _ in range(n)])
    for i in range(n):
        for j in range(n):
            s=gB[i][j]
            for a in range(m):
                for b in range(m): s=s+A[a][i]*h[a][b]*A[b][j]
            g[i][j]=s
        for a in range(m):
            s=zero
            for b in range(m): s=s+h[a][b]*A[b][i]
            g[i][n+a]=g[n+a][i]=s
    for a in range(m):
        for b in range(m): g[n+a][n+b]=h[a][b]
    K=curv(g,n,N); trRic=sum(K[i][j] for i in range(n) for j in range(N) if i!=j)
    sB=sum(K2 for r in curv(gB,n,n) for K2 in r) if n>1 else Q(0)
    C2=sum((A[a][j].l[i]-A[a][i].l[j])**2 for a in range(m) for i in range(n) for j in range(i+1,n))
    II=sum(((h[a][b].l[i]/2)**2 for a in range(m) for b in range(m) for i in range(n)),Q(0))
    # log v = (1/2) log det h, second order at h(0)=1
    lv=J(Q(0),[sum((h[a][a].l[i] for a in range(m)),Q(0))/2 for i in range(n)],[[(sum(h[a][a].q[i][j] for a in range(m))-sum(h[a][b].l[i]*h[a][b].l[j] for a in range(m) for b in range(m))+Q(0))/2 for j in range(n)] for i in range(n)])
    GamB=[sum((2*gB[k][i].l[i]-gB[i][i].l[k])/2 for i in range(n)) for k in range(n)]         # g^{ij}Gamma^k_ij
    Lap=lambda f: sum(f.q[i][i] for i in range(n))-ip(GamB,f.l)
    def divB(V,dV): return sum(dV[i][i] for i in range(n))+sum(V[k]*sum(gB[i][i].l[k] for i in range(n))/2 for k in range(n)) - 0
    # V given by its COVARIANT components V_i, dV[i][j]=d_j V_i: div = g^{ij}(d_i V_j) - g^{ij}Gamma^k_ij V_k
    divcov=lambda V,dV: sum(dV[i][i] for i in range(n))-ip(GamB,V)
    a,f=rj(n),rj(n); w=a.sc(4)+f.sc(-2); W=w+lv
    geo=trRic-(sB-C2-II-Lap(lv))                       # O'Neill, traced
    # Einstein trace, left side: tr_perp(Ric - Hess log w); Hess of a basic function on horizontal vectors = Hess_B
    # second fundamental data are included in trRic; check: Sum_i Hess_M w(e_i,e_i) = Lap_B w
    left=trRic-Lap(w)
    L=lambda x: Lap(x)+ip(W.l,x.l)                     # w^{-1} div_M(w grad x) on basic functions
    LamE=rq(); H={k:rq() for k in range(0,min(3,m)+1) if 3-k<=n}
    qs=[q for q in range(0,7) if (q-p)%2==0]; E={(q,k):rq() for q in qs for k in range(0,min(q,m)+1) if q-k<=n}
    # squares: H2[k]=x^2 etc; the vectors C, f=E_{8-p,1} and H_0, E_{6-p,0} are paired by independent numbers cf, he
    H2={k:x*x for k,x in H.items()}; E2={k:x*x for k,x in E.items()}
    th=[rq() for _ in range(n)]; dth=[[rq() for _ in range(n)] for _ in range(n)]; E2[(8-p,0)]=ip(th,th)
    cf,he,t=rq(),rq(),rq(); sE=sum(E2.values()); sH=sum(H2.values())
    r_perp=left-(4*ip(a.l,a.l)+sum((3-k)*x for k,x in H2.items())/2+sum((q-k)*x for (q,k),x in E2.items())/2-Q(n,4)*(t+sE))
    r_4d=4*L(a)-(4*LamE-t+sE); r_dil=4*L(f)-(-2*sH+sum((5-q)*x for (q,k),x in E2.items())-(p-3)*t)
    # (BI) t = C.f + H0.E - e^phi div(e^-phi theta)
    r_bi=t-(cf+he-(divcov(th,dth)-ip(f.l,th)))
    # frame and weight
    sg=(a.sc(10)+f.sc(-5)+lv.sc(4 if WRONG else 3)).sc(Q(1,2*(8-p))); lu2=a.sc(6)+f.sc(Q(-5,2))+lv.sc(Q(3,2))
    e2s=expj(sg.sc(2)); gh=[[e2s*gB[i][j] for j in range(n)] for i in range(n)]; sh=sum(x for r in curv(gh,n,n) for x in r)     # = e^{2 sigma} scal(ghat) for sigma(0)=0
    la=a.sc(4)+f.sc(-1)+lv; T=[th[i]-la.l[i] for i in range(n)]; dT=[[dth[i][j]-la.q[i][j] for j in range(n)] for i in range(n)]
    F=[f.l[i]-m*a.l[i] for i in range(n)]; G=[lv.l[i]-m*a.l[i] for i in range(n)]; r=Q(7-p,8-p)
    II0=II-(Q(1,m)*ip(lv.l,lv.l) if m else 0)
    Dmin=(Q(11,2)-Q(25,4)*r)*ip(F,F)+(Q(3,2)+(Q(1,m) if m else 0)-Q(9,4)*r)*ip(G,G)-(6-Q(15,2)*r)*ip(F,G)
    divK=2*divcov(T,dT)+2*ip(lu2.l,T)
    c=lambda q,k: Q(q+p-2-2*k,4)
    pos=2*LamE+(C2+E2.get((8-p,1),0)-2*cf)+(H2.get(0,0)+E2.get((6-p,0),0)-2*he)+sum((1-Q(k,2))*x for k,x in H2.items() if k>0)
    pos+=sum(c(q,k)*x for (q,k),x in E2.items() if (q,k) not in ((8-p,0),(8-p,1),(6-p,0)))+Q(3,2)*ip(T,T)+Dmin+II0
    res=sh-pos-divK
    comb=r_perp+Q(1,2)*r_4d+Q(1,4)*r_dil-2*r_bi
    bad=[q for (q,k) in E2 if c(q,k)<0]
    return geo,res,comb,bad,(Q(11,2)-Q(25,4)*r),(Q(3,2)+(Q(1,m) if m else 0)-Q(9,4)*r),(6-Q(15,2)*r)
ok=True
# control of the sign: round metric 4 dz^2/(1+|z|^2)^2 rescaled to 1 at 0, i.e. (1-2|z|^2/4*...) has curvature +1: g = (1 - |z|^2/2) delta + O(z^4)
sph=[[J(Q(1 if i==j else 0),[Q(0)]*3,[[Q(-1) if (i==j and k==l) else Q(0) for k in range(3)] for l in range(3)]) for i in range(3)] for j in range(3)]
print("sign test, unit sphere S^3: scalar curvature",sum(x for r in curv(sph,3,3) for x in r),"(must be 6)"); ok&=sum(x for r in curv(sph,3,3) for x in r)==6
for p in (3,4,5,6,7):
    for _ in range(2):
        geo,res,comb,bad,al,be,ga=run(p)
        good=geo==0 and res==comb and comb!=0 and not bad and al>0 and (p==3 or 4*al*be>ga*ga)
        ok&=good
    print("p",p,"submersion formula, residual",geo,"identity residual",res-comb,"size of the terms compared:",float(comb),"form F,G:",al,be,ga,"positive definite (p > 3):",4*al*be>ga*ga, "OK" if good else "FAIL")
if WRONG: print("RESULT identity control: the identity fails, as it must" if not ok else "RESULT identity control FAIL")
else: print("RESULT identity holds exactly for p = 3 to 7" if ok else "RESULT identity FAIL")
sys.exit(0 if ok!=WRONG else 1)
