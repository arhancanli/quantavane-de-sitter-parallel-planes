"""Left-invariant fields on six-dimensional Lie groups, floating point. Forms are vectors with 64 entries.
(1) A family of fields on SL(2,R) x T^3 with parameters (p, c): all Bianchi identities, form equations, scalar equations, mixed components and two traces of the curvature equation hold;
    the trace-free part must fail (control), by p-2 in one direction.
(2) The trace of the Ricci tensor over a distribution, for random metrics with shear; control with the opposite sign of the shear term.
(3) The averaged identity on the invariant nearly Kaehler solution on S^3 x S^3 with negative constant, for three splittings."""
import numpy as np, itertools
N=6
def mulsign(a,b):
    if a&b: return 0
    s=0; x=a>>1
    while x: s+=bin(x&b).count('1'); x>>=1
    return -1 if s&1 else 1
def wedgeM(al):            # matrix of beta -> al ^ beta
    W=np.zeros((64,64))
    for a in np.nonzero(al)[0]:
        for b in range(64):
            s=mulsign(int(a),b)
            if s: W[a|b,b]+=s*al[a]
    return W
def ff(*idx,c=1.0):
    v=np.zeros(64); v[0]=1
    for i in reversed(idx):
        e=np.zeros(64); e[1<<i]=1; v=wedgeM(e)@v
    return c*v
deg=np.array([bin(i).count('1') for i in range(64)])
def dmat(f):               # [e_a,e_b]=f[c,a,b] e_c ; de^c=-1/2 f^c_ab e^a e^b ; derivation
    D=np.zeros((64,64)); de=[]
    for c in range(N):
        v=np.zeros(64)
        for a in range(N):
            for b in range(a+1,N): v+=-f[c,a,b]*ff(a,b)
        de.append(v)
    for b in range(64):
        idx=[i for i in range(N) if b>>i&1]; tot=np.zeros(64)
        for k,i in enumerate(idx):
            tot+=(-1)**k*(wedgeM(ff(*idx[:k]) )@(wedgeM(de[i])@ff(*idx[k+1:])))
        D[:,b]=tot
    return D
def riem(f):               # Levi-Civita, orthonormal frame: G[c,a,b]=<nabla_a e_b,e_c>
    G=np.zeros((N,)*3)
    for a,b,c in itertools.product(range(N),repeat=3): G[c,a,b]=.5*(f[c,a,b]-f[a,b,c]+f[b,c,a])
    # R(a,b)e_d = nab_a nab_b - nab_b nab_a - nab_[a,b]
    R=np.einsum('cae,ebd->cdab',G,G)-np.einsum('cbe,ead->cdab',G,G)-np.einsum('eab,ced->cdab',f,G)
    return G,R
def iota(i):
    e=np.zeros(64); e[1<<i]=1; return wedgeM(e).T

def closed_forms(f,F,H,Lam,t,par):          # residuals of all equations; returns (largest residual, diagonal of the curvature equation)
    D=dmat(f); G,R=riem(f); Ric=np.einsum('cacb->ab',R); p=len(par)+3; perp=[i for i in range(N) if i not in par]
    Ftot=sum(F.values()); HW=wedgeM(H); src=D@Ftot-HW@Ftot; v=ff(*perp); s0=src@v; r=[np.abs(src-s0*v).max(),abs(abs(s0)-abs(t)),np.abs(D@H).max(),np.abs(D@D).max()]
    r.append(np.abs(D.T@Ftot-HW.T@Ftot).max())
    r.append(np.abs(D.T@H+np.array([(wedgeM(np.eye(64)[k])@Ftot)@Ftot if deg[k]==2 else 0 for k in range(64)])).max())
    E2={q:F[q]@F[q] for q in F}; r+=[abs(4*Lam-t+sum(E2.values())),abs(-2*H@H+sum((5-q)*E2[q] for q in E2)-(p-3)*t)]
    T=np.array([[.5*(iota(a)@H)@(iota(b)@H)+.5*sum((iota(a)@F[q])@(iota(b)@F[q]) for q in F)+(a==b)*(t*(.5*(a in par)-.25)-.25*sum(E2.values())) for b in range(N)] for a in range(N)])
    dE=Ric-T; return r,dE
def family(p,c,Lam):
    P=np.sqrt(c*c+2*(p-3)*Lam); W=np.sqrt(c*(4*Lam+P*P-c*P)/(P-c)); al=W*P/c; d2=al*al-W*W-2*(p-3)*Lam; s=(al*al-W*W-2*p*Lam)/al; d=np.sqrt(d2)
    lx,ly=(s+d)/2,(s-d)/2; f=np.zeros((6,)*3); br0(f,0,1,2,al); br0(f,1,2,0,lx); br0(f,2,0,1,ly)
    z=[3,4,5]; k=7-p; best=None
    for sh in (1,-1):
        for sf in (1,-1):
            F={6-p:ff(*z[:6-p],c=P),8-p:ff(*z[:k],2,c=sf*W)}; H=ff(z[k-1],0,1,c=sh*c); par=[2]+z[k:]
            r,dE=closed_forms(f,F,H,Lam,al*W+c*P,par); perp=[0,1]+z[:k]
            r+=[abs(sum(dE[i,i] for i in par)),abs(sum(dE[i,i] for i in perp)),np.abs(dE-np.diag(np.diag(dE))).max()]
            if best is None or max(r)<best[0]: best=(max(r),dE[z[k-1],z[k-1]],lx*ly,np.abs(np.diag(dE)).max())
    return best
def rot(f,Q):
    Qi=np.linalg.inv(Q); return np.einsum('kc,cab,ai,bj->kij',Qi,f,Q,Q)
def br0(f,a,b,k,v): f[k,a,b]+=v; f[k,b,a]-=v
def geo(f,par):
    G,R=riem(f); Ric=np.einsum('cacb->ab',R); perp=[i for i in range(6) if i not in par]
    K=sum(R[i,j,i,j] for i in perp for j in perp if i!=j)
    C2=sum(f[a,i,j]**2 for a in par for i in perp for j in perp)/2
    h=lambda a,i,j:.5*(G[a,i,j]+G[a,j,i])
    S2=sum(h(a,i,j)**2 for a in par for i in perp for j in perp); Th2=sum(sum(h(a,i,i) for i in perp)**2 for a in par)
    II2=sum(G[i,a,b]**2 for i in perp for a in par for b in par); k2=sum(sum(G[i,a,a] for a in par)**2 for i in perp)
    trp=sum(Ric[i,i] for i in perp); trl=sum(Ric[i,i] for i in par)
    return K,C2,S2,Th2,II2,k2,trp,trl

ok=True
for p in (4,5,6):
    for c in (.3,1.,3.):
        r=family(p,c,1.); ok&=r[0]<1e-9 and abs(r[1]-(p-2))<1e-9 and r[2]<0
        print("p",p,"c",c,"largest residual %.0e; trace-free part: %.3f in the direction z, largest %.2f; product of the two brackets %.2f"%(r[0],r[1],r[3],r[2]))
rng=np.random.default_rng(1); f0=np.zeros((6,)*3)
for (a,b,k,v) in [(0,1,2,1),(1,2,0,1),(2,0,1,-1),(3,4,5,1),(4,5,3,1),(5,3,4,1)]: br0(f0,a,b,k,v)
fs=np.zeros((6,)*3)
for (a,b,k) in [(0,1,2),(1,2,0),(2,0,1),(3,4,5),(4,5,3),(5,3,4)]: br0(fs,a,b,k,1.)
for par,name in (([5],"line field"),([3,4,5],"leaves along the diagonal SU(2) in SU(2) x SU(2)")):
    Q=rng.normal(size=(6,6)); 
    if len(par)==3: Q[:3,3:]=Q[3:,3:]
    K,C2,S2,Th2,II2,k2,trp,trl=geo(rot(f0 if len(par)==1 else fs,Q),par); x=trp-(K+1.5*C2-S2+Th2-C2+k2-II2); y=trp-(K+1.5*C2+S2-Th2-C2+k2-II2); ok&=abs(x)<1e-8*(1+S2) and abs(y)>1e-3
    print("random metric,",name,": residual %.0e, control %.1e, |S|^2 %.1f"%(x,y,S2))
m=1.; h=np.sqrt(5.4)*m; Lam=-1.92*m*m
def frame(al,rotation):
    M=np.zeros((6,6)); be=al*np.sqrt(3)/2
    for i in range(3): M[i,i]=al; M[i,i+3]=-al/2; M[i+3,i+3]=be
    O=np.eye(6); O[2,2]=O[5,5]=np.cos(rotation); O[2,5]=np.sin(rotation); O[5,2]=-np.sin(rotation)
    J=np.zeros((6,6))
    for i in range(3): J[i,i+3]=1; J[i+3,i]=-1
    J=O@J@O.T; return rot(fs,np.linalg.inv(O@M)),sum(J[a,b]*ff(a,b) for a in range(6) for b in range(a+1,6))
f,J=frame(1.,0.); n0=(dmat(f)@J)@(dmat(f)@J); al=np.sqrt((h/9/m)**2*n0/(16*m*m/25))
legs=lambda i,par: sum(1 for a in par if i>>a&1)
for ang,par in ((0.,[0,1,2]),(0.,[2]),(.7,[2])):
    f,J=frame(al,ang); D=dmat(f); H=h/9/m*(D@J); F={0:m*ff(),2:h/9*J,4:.3*m*(wedgeM(J)@J),6:h*ff(0,1,2,3,4,5)}; p=len(par)+3
    r,dE=closed_forms(f,F,H,Lam,0.,par); K,C2,S2,Th2,II2,k2,trp,trl=geo(f,par)
    rhs=2*Lam+C2+II2-k2+sum((1-legs(i,par)/2)*H[i]**2 for i in range(64))+sum((q+p-2-2*legs(i,par))/4*F[q][i]**2 for q in F for i in range(64))
    x=K+1.5*C2-S2+Th2-rhs; ok&=max(max(r),np.abs(dE).max(),abs(x))<1e-9
    print("nearly Kaehler, splitting",par,"angle",ang,": all equations %.0e, averaged identity %.0e"%(max(max(r),np.abs(dE).max()),x))
print("RESULT invariant fields: all stated residuals below 1e-8, the controls fail" if ok else "RESULT invariant fields FAIL")
raise SystemExit(0 if ok else 1)
